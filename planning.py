"""Closed-loop planning with trained world models, Sec. 7 of the paper (CPU only).

    python planning.py                                              # our published models with and without noise, seeds 1 to 5
    python planning.py --models models/mine-{seed}.pt --seeds 1     # your own model, trained with train_latents.py
    python planning.py --models --seeds 1 --starts 8                # only the three references, a quick look

A car that closes in on the car ahead has to reach a gap of 35 m and hold it for 10 s. Every 0.5 s, the planner imagines the next 2.5 s for nine constant
accelerations from -2 to 2 m/s^2, and applies the one that ends closest to 35 m for the next 0.5 s. The steering comes from the expert, and nobody
changes lanes. The planner sees images only, and reads the gap from the latents as evaluate.py does.

Printed are the share of starts that end in a crash, the mean distance from 35 m in the last 5 s, and how often the first action has the opposite
direction of the right one, which the planner with the true simulator chooses at the same start. A model without an effect of the action cannot plan.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")  # many programs at the same time are faster than many threads

import numpy as np  # noqa: E402

from render import render  # noqa: E402
from simulate import ACTION_SCALE, LINES, TICKS, car_ahead, limit_threads, noise_key, number  # noqa: E402
from simulator import POLICY_STEPS_PER_BLOCK, World  # noqa: E402

PUBLISHED = ["hub:latent-expert-one-{seed}", "hub:latent-expert-both-{seed}", "hub:latent-noise-one-{seed}", "hub:latent-noise-both-{seed}"]
PAPER = {  # crashes, distance from 35 m, wrong first action
    "true simulator": "0.0%, 0.8 m, 0%", "expert": "0.0%, 9.5 m, 75%", "no control": "6.0%, 11.0 m",
    "hub:latent-expert-one-{seed}": "2.0%, 51.4 m, 92%", "hub:latent-expert-both-{seed}": "2.5%, 54.4 m, 94%",
    "hub:latent-noise-one-{seed}": "4.0%, 45.6 m, 86%", "hub:latent-noise-both-{seed}": "47.0%, 19.3 m, 7%",
}
FIRST_DRIVE, STARTS = 910_000, 40  # new drives, and how many of them for each seed
CHOICES = np.arange(-2.0, 2.01, 0.5)  # m/s^2
TARGET, AHEAD, STEPS, SETTLED = 35.0, 5, 20, 10  # m; steps of 0.5 s that are imagined, driven, and not used for the mean distance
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


def model_planner(name, test, seed):
    from driveeffect import fit_reader, load_test

    from evaluate import load_model, read
    model, about = load_model(read(name)[0], "cpu")
    if about["predicts"] != "latents":
        raise SystemExit(f"{name} generates images. This program is for models that predict latents")
    known = load_test(seed=seed) if test == "hub" else load_test(test.format(seed=seed))
    latents = np.concatenate([model.encode(part) for part in np.array_split(known["reader_images"], 80)])
    gap = fit_reader(latents, known["reader_gap"], known["reader_drive"])[0]

    def plan(world, images, actions):
        steering = np.clip(world.branch(log_states=False).expert.act(world.env)[1], -0.15, 0.15)
        choices = np.array([[[a, steering]] * AHEAD for a in CHOICES], np.float32)
        return best(gap(model.imagine(images, actions.astype(np.float32), choices)[:, -1]))
    return plan


def drive(begin, planner, seed, number):
    world, step, images, actions = begin
    world = world.branch(log_states=False)
    gaps, chosen = [gap_and_closing(world)[0]], []
    for k in range(1, STEPS + 1):
        done = move(world, planner(world, images, actions))
        chosen.append(float(done[0]))
        if world.crash_or_offroad():
            gaps += [0.0] * (STEPS + 1 - k)
            break
        gaps.append(gap_and_closing(world)[0])
        images = np.concatenate([images[1:], image(world, seed, number, step + k)[None]])
        actions = np.stack([actions[-1], done])
    return {"seed": seed, "drive": number, "gaps": gaps, "accelerations": chosen, "end": world.crash_or_offroad()}


def drives(job):
    name, test, seed, begins = job
    planner = REFERENCES[name] if name in REFERENCES else model_planner(name.format(seed=seed), test, seed)
    return name, [drive(begin, planner, seed, n) for n, begin in begins]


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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="*", default=PUBLISHED, help="files of train_latents.py or published models, where {seed} stands for the seed")
    p.add_argument("--test", default="hub", help="test states with the images for the reader, as for evaluate.py: hub or a folder with {seed}")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--starts", type=int, default=STARTS, help="for each seed, so 5 x 40 = 200 in the paper")
    p.add_argument("--workers", type=int, default=max(1, min(60, os.cpu_count() // 2)))
    p.add_argument("--out", type=Path, default=Path("models/planning.json"), help="every gap and acceleration")
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers, get_context("spawn"), limit_threads) as pool:
        begins = {}
        for seed in a.seeds:  # the first drives with a moment that fits
            found, first = [], FIRST_DRIVE
            while len(found) < a.starts:
                some = range(first, first + max(a.workers, a.starts))
                found += [(n, b) for n, b in zip(some, pool.map(start, [(seed, n) for n in some])) if b is not None]
                first = some.stop
            begins[seed] = found[:a.starts]
        jobs = [(name, a.test, s, begins[s][i::10]) for name in REFERENCES for s in a.seeds for i in range(10)] + [(m, a.test, s, begins[s]) for m in a.models for s in a.seeds]
        runs = {}
        for name, some in pool.map(drives, [j for j in jobs if j[3]]):
            runs.setdefault(name, []).extend(some)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(runs) + "\n")
    print(f"{'planner':36s}{'crashes':>9s}{'distance from 35 m':>21s}{'wrong first action':>21s}   in the paper")
    for name, mine in runs.items():
        crashes, distance, wrong = summary(mine, runs["true simulator"])
        print(f"{name:36s}{crashes:9.1%}{distance:19.1f} m{'–' if name == 'no control' else f'{wrong:.0%}':>21s}   {PAPER.get(name, '')}")


if __name__ == "__main__":
    main()
