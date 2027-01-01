"""Closed-loop planning with trained world models, Sec. 7 and the appendix of the paper.

    python planning.py                                              # our published models that predict latents, with and without noise, seeds 1 to 5 (CPU)
    python planning.py --goal 48                                    # the same with a goal at which short gaps are rare
    python planning.py --models hub:image-noise-both-{seed}         # models that generate images (13 minutes for each seed on our GPU)
    python planning.py --models models/mine-{seed}.pt --seeds 1     # your own model, trained with train_latents.py or train_images.py
    python planning.py --models --seeds 1 --starts 8                # only the three references, a quick look

A car that closes in on the car ahead has to reach a gap of 35 m (--goal) and hold it for 10 s. Every 0.5 s, the planner imagines the next 2.5 s for nine
constant accelerations from -2 to 2 m/s^2, and applies the one that ends closest to this gap for the next 0.5 s. The steering comes from the expert, and nobody
changes lanes. The planner sees images only. It reads the gap from the latents as evaluate.py does, or measures it in 8 generated images and takes the mean.

Printed are the share of starts that end in a crash, the mean distance from the goal in the last 5 s, and how often the first action has the opposite
direction of the right one, which the planner with the true simulator chooses at the same start. A model without an effect of the action cannot plan.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")  # many programs at the same time are faster than many threads

import numpy as np  # noqa: E402

from render import render  # noqa: E402
from simulate import ACTION_SCALE, LINES, TICKS, car_ahead, limit_threads, noise_key, number  # noqa: E402
from simulator import POLICY_STEPS_PER_BLOCK, World  # noqa: E402

PUBLISHED = ["hub:latent-expert-one-{seed}", "hub:latent-expert-both-{seed}", "hub:latent-noise-one-{seed}", "hub:latent-noise-both-{seed}"]
PAPER = {35.0: {  # crashes, distance from the goal, wrong first action
    "true simulator": "0.0%, 0.8 m, 0%", "expert": "0.0%, 9.5 m, 75%", "no control": "6.0%, 11.0 m",
    "hub:latent-expert-one-{seed}": "2.0%, 51.4 m, 92%", "hub:latent-expert-both-{seed}": "2.5%, 54.4 m, 94%",
    "hub:latent-noise-one-{seed}": "4.0%, 45.6 m, 86%", "hub:latent-noise-both-{seed}": "47.0%, 19.3 m, 7%",
    "hub:image-expert-one-{seed}": "2.0%, 43.0 m, 94%", "hub:image-expert-frames-{seed}": "3.0%, 2.1 m, 2%", "hub:image-expert-both-{seed}": "2.5%, 1.8 m, 1%",
    "hub:image-noise-one-{seed}": "4.0%, 40.0 m, 81%", "hub:image-noise-frames-{seed}": "0.0%, 1.6 m, 6%", "hub:image-noise-both-{seed}": "0.0%, 1.2 m, 4%",
}, 48.0: {
    "true simulator": "0.0%, 0.7 m, 0%", "expert": "0.0%, 6.7 m, 59%", "no control": "6.0%, 13.9 m",
    "hub:latent-expert-one-{seed}": "29.5%, 24.0 m, 75%", "hub:latent-expert-both-{seed}": "31.0%, 26.4 m, 78%",
    "hub:latent-noise-one-{seed}": "26.5%, 37.7 m, 75%", "hub:latent-noise-both-{seed}": "1.5%, 6.5 m, 7%",
}}
FIRST_DRIVE, STARTS = 910_000, 40  # new drives, and how many of them for each seed
CHOICES = np.arange(-2.0, 2.01, 0.5)  # m/s^2
TARGET, AHEAD, STEPS, SETTLED = 35.0, 5, 20, 10  # m, changed by --goal; steps of 0.5 s that are imagined, driven, and not used for the mean distance
DRAWS, NEAR, FAR = 8, 10.0, 68.0  # generated images per acceleration; a gap that cannot be measured is 0 if the last one was below NEAR (m), and FAR otherwise
FIRST_STEPS, GAPS, CLOSING = range(5, 56), (35.0, 60.0), (1.5, 8.0)  # a start is the first moment with this gap (m) and closing speed (m/s)
SPEED = 4  # column of a state, see render.py


def gap_and_closing(world):
    state = world.env.snapshot()
    ahead, gap = car_ahead(state)
    return (np.nan, np.nan) if ahead is None else (float(gap), float(state[0, SPEED] - state[ahead, SPEED]))


def image(world, seed, drive, step):
    return render(world.env.snapshot().astype(float), LINES, noise_key(seed, drive, step * TICKS))


def stay_in_lane(world):
    world.expert.shadow.enable_lane_change = False
    world.expert.shadow.target_lane_index = world.env.vehicle.lane_index
    for vehicle in world.env.road.vehicles:
        if hasattr(vehicle, "enable_lane_change"):
            vehicle.enable_lane_change = False
            vehicle.target_lane_index = vehicle.lane_index


def start(job):
    """(world, step, last three images, last two actions) at the first moment that fits, or None."""
    seed, drive = job
    world, images, actions = World(number(seed, drive), env_config={"vehicles_density": 1.5}), [], []
    for step in range(max(FIRST_STEPS) + 1):
        images = [*images[-2:], image(world, seed, drive, step)]
        gap, closing = gap_and_closing(world)
        steady = world.expert.shadow.lane_index == world.expert.shadow.target_lane_index
        if step in FIRST_STEPS and GAPS[0] <= gap <= GAPS[1] and CLOSING[0] <= closing <= CLOSING[1] and steady:
            world = world.branch(log_states=False)
            stay_in_lane(world)
            return world, step, np.stack(images), np.stack(actions[-2:])
        actions.append(world.run_block(np.zeros(2))["mean_executed"])
        if world.done:
            return None


def move(world, acceleration=None, steps=1):
    """Hold an acceleration, or that of the expert, and steer like the expert. Returns the mean action of the last step."""
    for _ in range(steps):
        applied = []
        for _ in range(POLICY_STEPS_PER_BLOCK):
            if world.done:
                break
            command = world.expert.act(world.env)
            if acceleration is not None:
                command[0] = acceleration
            command = np.clip(command, -ACTION_SCALE, ACTION_SCALE)
            world.terminated |= bool(world.env.step(command / ACTION_SCALE)[2])
            applied.append(command)
    return np.mean(applied, axis=0) if applied else np.zeros(2)


def best(gaps):
    """The acceleration that ends closest to the target, and the mildest one of several."""
    return float(CHOICES[np.lexsort((np.abs(CHOICES), np.round(np.abs(np.asarray(gaps) - TARGET), 9)))[0]])


def true_simulator(world, images, actions):
    own = world.branch(log_states=False)  # only with the vehicles of the same lane, since the others have no influence without lane changes
    own.env.road.vehicles = [v for v in own.env.road.vehicles if v.lane_index[2] == world.env.vehicle.lane_index[2]]
    own.env.road.invalidate()
    gaps = []
    for acceleration in CHOICES:
        copy = own.branch(log_states=False)
        move(copy, acceleration, AHEAD)
        gaps.append(0.0 if copy.crash_or_offroad() else gap_and_closing(copy)[0])
    return best(gaps)


REFERENCES = {"true simulator": true_simulator, "expert": lambda *_: None, "no control": lambda *_: 0.0}


def steering(world):
    return np.clip(world.branch(log_states=False).expert.act(world.env)[1], -0.15, 0.15)


def latent_planner(name, test, seed):
    from driveeffect import fit_reader, load_test

    from evaluate import load_model, read
    model = load_model(read(name)[0], "cpu")[0]
    known = load_test(seed=seed) if test == "hub" else load_test(test.format(seed=seed))
    latents = np.concatenate([model.encode(part) for part in np.array_split(known["reader_images"], 80)])
    gap = fit_reader(latents, known["reader_gap"], known["reader_drive"])[0]

    def plan(world, images, actions):
        choices = np.array([[[a, steering(world)]] * AHEAD for a in CHOICES], np.float32)
        return best(gap(model.imagine(images, actions.astype(np.float32), choices)[:, -1]))
    return plan


def last_gap(gaps, now):
    """The gap after the last step [...] from the gaps measured in the generated images [..., steps], and the gap in the current image."""
    from driveeffect.images import followed
    gaps = followed(gaps, now)
    last = np.broadcast_to(now, gaps.shape[:-1]).copy()
    for h in range(gaps.shape[-1]):
        last = np.where(np.isfinite(gaps[..., h]), gaps[..., h], last)
    return np.where(np.isfinite(gaps[..., -1]), gaps[..., -1], np.where(last < NEAR, 0.0, FAR))


def image_planner(model):
    """Plans for all starts of a seed at once, which is much faster on a GPU."""
    from driveeffect import measure_gap

    def plan(states):
        images, actions = (np.stack([s[i] for s in states]) for i in (1, 2))
        choices = np.array([[[[a, steer]] * AHEAD for a in CHOICES] for steer in [steering(s[0]) for s in states]], np.float32)
        now, gaps = measure_gap(images[:, -1])[0], []
        for draw in range(DRAWS):
            new = model.generate(images, actions.astype(np.float32), choices, draw)
            gaps.append(measure_gap(new.reshape(-1, 32, 512))[0].reshape(new.shape[:3]))
        return [best(g) for g in last_gap(np.stack(gaps), now[:, None]).mean(0)]
    return plan


def drive_all(begins, plan, seed):
    """plan: [(world, last three images, last two actions)] -> their accelerations"""
    runs, active = [], []
    for number, (world, step, images, actions) in begins:
        world = world.branch(log_states=False)
        runs.append({"seed": seed, "drive": number, "gaps": [gap_and_closing(world)[0]], "accelerations": [], "end": world.crash_or_offroad()})
        active.append((runs[-1], step, [world, images, actions]))
    for k in range(1, STEPS + 1):
        for (run, step, now), acceleration in zip(active, plan([now for *_, now in active])):
            world, images, actions = now
            done = move(world, acceleration)
            run["accelerations"].append(float(done[0]))
            run["end"] = world.crash_or_offroad()
            if run["end"]:
                run["gaps"] += [0.0] * (STEPS + 1 - k)
                continue
            run["gaps"].append(gap_and_closing(world)[0])
            now[1:] = np.concatenate([images[1:], image(world, seed, run["drive"], step + k)[None]]), np.stack([actions[-1], done])
        active = [a for a in active if not a[0]["end"]]
        if not active:
            break
    return runs


def drives(job):
    name, test, seed, goal, begins = job
    globals()["TARGET"] = goal
    planner = REFERENCES[name] if name in REFERENCES else latent_planner(name.format(seed=seed), test, seed)
    return name, drive_all(begins, lambda states: [planner(*s) for s in states], seed)


def summary(runs, right):
    """Means over the seeds: share of crashes, distance from the target in m, share of first actions in the wrong direction."""
    rows = []
    for seed in sorted({r["seed"] for r in runs}):
        mine, best_first = [r for r in runs if r["seed"] == seed], {r["drive"]: r["accelerations"][0] for r in right if r["seed"] == seed}
        gaps = np.array([r["gaps"] for r in mine])[:, SETTLED:]
        first = np.array([(best_first[r["drive"]], r["accelerations"][0]) for r in mine])
        clear = np.abs(first[:, 0]) > 0.4  # the right action is clearly one of the two directions
        rows.append((np.mean([r["end"] == "crash" for r in mine]), np.nanmean(np.abs(gaps - TARGET)), np.mean(first[clear].prod(1) < 0) if clear.any() else np.nan))
    return np.mean(rows, axis=0)


def predicts(name):
    from evaluate import read
    return {"latent": "latents", "image": "images"}[name[4:].split("-")[0]] if name.startswith("hub:") else read(name)[0]["predicts"]


def prepare(models, test, seeds):
    """Downloads every file that is needed, so that a missing one stops the program now and not after all drives."""
    from driveeffect.simulator import data_file
    hub = [f"table1/{m.format(seed=s).removeprefix('hub:')}.safetensors" for m in models for s in seeds if m.startswith("hub:")]
    if test == "hub" and models:
        hub += ["test.npz" if s == 1 else f"table1/test-{s}.npz" for s in seeds]
    for path in [Path(m.format(seed=s)) for m in models if not m.startswith("hub:") for s in seeds] + [Path(test.format(seed=s)) for s in seeds if test != "hub"]:
        if not path.exists():
            raise SystemExit(f"No {path}")
    for name in hub:
        data_file(name)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="*", default=PUBLISHED, help="files of the two trainers or published models, where {seed} stands for the seed")
    p.add_argument("--goal", type=float, default=TARGET, help="gap to hold in m, 35 or 48 in the paper")
    p.add_argument("--test", default="hub", help="test states with the images for the reader, as for evaluate.py: hub or a folder with {seed}")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--starts", type=int, default=STARTS, help="for each seed, so 5 x 40 = 200 in the paper")
    p.add_argument("--workers", type=int, default=max(1, min(60, os.cpu_count() // 2)))
    p.add_argument("--out", type=Path, default=Path("models/planning.json"), help="every gap and acceleration")
    a = p.parse_args()
    prepare(a.models, a.test, a.seeds)
    with ProcessPoolExecutor(a.workers, get_context("spawn"), limit_threads) as pool:
        begins = {}
        for seed in a.seeds:  # the first drives with a moment that fits
            found, first = [], FIRST_DRIVE
            while len(found) < a.starts:
                some = range(first, first + max(a.workers, a.starts))
                found += [(n, b) for n, b in zip(some, pool.map(start, [(seed, n) for n in some])) if b is not None]
                first = some.stop
            begins[seed] = found[:a.starts]
        kinds = {m: predicts(m.format(seed=a.seeds[0])) for m in a.models}
        jobs = [(name, a.test, s, a.goal, begins[s][i::10]) for name in REFERENCES for s in a.seeds for i in range(10)]
        jobs += [(m, a.test, s, a.goal, begins[s]) for m in a.models if kinds[m] == "latents" for s in a.seeds]
        runs = {}
        for name, some in pool.map(drives, [j for j in jobs if j[4]]):
            runs.setdefault(name, []).extend(some)
    globals()["TARGET"] = a.goal
    for name in [m for m in a.models if kinds[m] == "images"]:
        import torch

        from evaluate import load_model, read
        for seed in a.seeds:
            print(f"Planning with {name.format(seed=seed)}", file=sys.stderr, flush=True)
            model = load_model(read(name.format(seed=seed))[0], "cuda" if torch.cuda.is_available() else "cpu")[0]
            runs.setdefault(name, []).extend(drive_all(begins[seed], image_planner(model), seed))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(runs) + "\n")
    print(f"{'planner':36s}{'crashes':>9s}{f'distance from {a.goal:g} m':>21s}{'wrong first action':>21s}   in the paper")
    for name, mine in runs.items():
        crashes, distance, wrong = summary(mine, runs["true simulator"])
        print(f"{name:36s}{crashes:9.1%}{distance:19.1f} m{'–' if name == 'no control' else f'{wrong:.0%}':>21s}   {PAPER.get(a.goal, {}).get(name, '')}")


if __name__ == "__main__":
    main()
