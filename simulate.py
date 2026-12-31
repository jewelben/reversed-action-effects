"""Training drives and test states from our highway simulator (CPU only).

    python simulate.py train --data expert --seed 1 --out data/expert-1    # the expert drives, without noise
    python simulate.py train --data noise --seed 1 --out data/noise-1      # noise on every action of the expert
    python simulate.py train --data burst --seed 1 --out data/burst-1      # one noisy action of 0.5 s from every moment of the expert drives
    python simulate.py test --seed 1 --out data/test-1                     # 300 states with 25 actions each, for evaluate.py

The seeds of the paper are 1 to 8. The same seed always gives the same data. --noise is the standard deviation of the noise on the acceleration
in m/s^2; the noise on the steering is scaled with it. Fig. 2 of the paper uses all four levels.
"""
import argparse
import os
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import drives
from render import AHEAD, render

try:
    from simulator import DitherSpec, POLICY_STEPS_PER_BLOCK, World
    from simulator.episodes import run_burst, run_continuous
    from simulator.world import ACTION_SCALE, SIM_STEPS_PER_BLOCK as TICKS  # simulator steps in 0.5 s
except ModuleNotFoundError as missing:
    raise ModuleNotFoundError(f'{missing.name} is missing. The simulator needs: pip install ".[simulate]"') from None

LEVELS = drives.LEVELS
LINES = (-2.0, 2.0, 6.0, 10.0, 14.0)
FIRST = 3  # the first 1.5 s of a drive are not used as a current moment
TRANSITIONS, DRIVES = 100_000, 5_000  # drives are simulated in order until there are enough transitions

# Test: drives that are not used for training, the numbers of test states and of images for the reader, and the actions
READER_DRIVES, TEST_DRIVES = range(900_000, 900_132), range(900_132, 900_168)
STATES, READER_IMAGES, STEPS, LAST = 300, 5_000, (1, 5, 10), 10
CHANGES = np.array([(0, 0)] + [p for p in product((-1, -0.5, 0, 0.5, 1), (-0.01, -0.005, 0, 0.005, 0.01)) if p != (0, 0)])  # m/s^2 and rad


def number(seed, drive):
    return seed * 1_000_000 + drive


def noise_key(seed, drive, tick, branch=None):
    """Seed of the sensor noise. Images after a changed action have their own."""
    return seed, drive, tick if branch is None else (1 << 32) + branch * 4 * TICKS + tick


# ----------------------------------------------------------------------------------------------------------- training drives

def training_drive(job):
    """Images and transitions of one drive, or None if it ends with a crash in the first 5 s."""
    seed, drive, data, noise = job
    d = (run_burst if data == "burst" else run_continuous)(number(seed, drive), DitherSpec(noise))
    states, last = d["states"].astype(float), (len(d["states"]) - 1) // TICKS
    if '"termination": "crash"' in d["meta"] and last < 10:
        return None
    images = [render(states[b * TICKS], LINES, noise_key(seed, drive, b * TICKS)) for b in range(1, last + 1)]
    before, after, actions = [], [], []
    ran = d["branch_nsteps" if data == "burst" else "block_nsteps"]
    for b in range(FIRST, min(len(ran), last + (data == "burst"))):  # a noisy action from the last image has its own next image
        if ran[b] < POLICY_STEPS_PER_BLOCK:
            continue
        if data == "burst":
            after.append(len(images))
            images.append(render(d["branch_states"][b, TICKS].astype(float), LINES, noise_key(seed, drive, (b + 1) * TICKS, b)))
        else:
            after.append(b)  # the image of block b + 1
        before.append([b - 3, b - 2, b - 1])
        actions.append([d["block_mean"][b - 2], d["block_mean"][b - 1], d["branch_mean" if data == "burst" else "block_mean"][b]])
    return np.stack(images), np.array(before, int).reshape(-1, 3), np.array(after, int), np.array(actions, np.float32).reshape(-1, 3, 2)


def train(a):
    noise = 0.0 if a.data == "expert" else LEVELS[a.noise]
    images, parts, total, rows, report = [], [], 0, 0, 0
    with Pool(a.workers, limit_threads) as pool:
        for i, found in enumerate(pool.imap(training_drive, [(a.seed, i, a.data, noise) for i in range(DRIVES)])):
            if found is None:
                continue
            new, before, after, actions = found
            images.append(new)
            parts.append((before + rows, after + rows, actions, np.full(len(after), i)))
            total, rows = total + len(after), rows + len(new)
            if total >= report:  # after the first drive, then after every 5%
                print(f"{min(total, a.transitions)} of {a.transitions} transitions", flush=True)
                report = total + a.transitions / 20
            if total >= a.transitions:
                break
    before, after, actions, drive = (np.concatenate(p)[:a.transitions] for p in zip(*parts))
    drives.save(a.out, np.concatenate(images), before=before, after=after, actions=actions, drive=drive)
    print(f"{a.out}: {len(after)} transitions from {len(parts)} drives; standard deviation of the acceleration {actions[:, -1, 0].std():.3f} m/s^2")


# --------------------------------------------------------------------------------------------------------------- test states

def car_ahead(state):
    """Row of the next car in the same lane and the gap to it, or (None, NaN)."""
    distance = state[1:, 1] - state[0, 1]
    half = np.cos(state[:, 3]) * state[:, 5] / 2
    gap = np.abs(distance) - half[1:] - half[0]
    ahead = np.flatnonzero((state[1:, 7] == state[0, 7]) & (distance >= 0))
    if not len(ahead):
        return None, np.nan
    first = ahead[np.argmin(gap[ahead])]
    return int(first) + 1, gap[first]


def visible_gap(states, tick):
    """Gap to the car ahead if its rear end is inside the image, otherwise NaN.

    It also has to be inside an image taken from where the car was 0.16 s earlier, since the sensors of the appendix share these states."""
    lead, gap = car_ahead(states[tick])
    if lead is None:
        return np.nan
    x, heading, length = states[tick, lead, [1, 3, 5]]
    return gap if x - length / 2 * np.cos(heading) - states[tick - 8, 0, 1] < AHEAD else np.nan


def expert_drive(job):
    """(moment, gap) for every usable moment of one expert drive, with the images of these moments for the reader."""
    seed, drive, for_reader = job
    d = run_continuous(number(seed, drive), DitherSpec())
    first, last = (1, len(d["block_mean"])) if for_reader else (FIRST, len(d["block_mean"]) - LAST + 1)
    usable = [(b, gap) for b in range(first, last) if np.isfinite(gap := visible_gap(d["states"], b * TICKS))]
    images = [render(d["states"][b * TICKS].astype(float), LINES, noise_key(seed, drive, b * TICKS)) for b, _ in usable] if for_reader else []
    return [(drive, b, gap) for b, gap in usable], images


def after_action(world, action, past, block, seed, drive):
    """Gaps and images 1, 5 and 10 steps after one action, and the actions that were driven. The gap is NaN from the first moment on at which it
    is no longer that to the same car ahead in the same lane, or this car has left the image."""
    copy = world.branch()
    driven, gaps, images = np.zeros((LAST, 2)), np.full(len(STEPS), np.nan), np.zeros((len(STEPS), 32, 512), np.uint8)
    lead, lane, lost = car_ahead(past[-1])[0], past[-1][0, 7], False
    for step in range(1, LAST + 1):
        for _ in range(POLICY_STEPS_PER_BLOCK):
            _, _, terminated, truncated, _ = copy.env.step(action[step - 1] / ACTION_SCALE)
            if terminated or truncated:
                break
        log = copy.env.state_log
        if terminated or len(log) <= step * TICKS:
            break
        driven[step - 1] = action[step - 1]
        lost |= any(s[0, 7] != lane or s[lead, 7] != lane or car_ahead(s)[0] != lead for s in log[-TICKS:])
        now = np.stack([*past[-9:], *log[1:]][-9:]).astype(np.float32)
        gap = visible_gap(now, 8)
        lost |= not np.isfinite(gap)
        if step in STEPS:
            i = STEPS.index(step)
            gaps[i] = np.nan if lost else gap
            images[i] = render(now[8].astype(float), LINES, noise_key(seed, drive, (block + step) * TICKS, block))
        if truncated:
            break
    copy.env.close()
    return driven, gaps, images


def test_state(job):
    """One moment of an expert drive, and what happens after each of the 25 actions."""
    seed, drive, block = job
    world = World(number(seed, drive))
    means = [world.run_block(np.zeros(2))["mean_executed"] for _ in range(block)]
    past = np.stack(world.env.state_log)
    here = world.branch()
    mean = world.run_block(np.zeros(2))["mean_executed"]  # the original action is what the expert does next, on average over 0.5 s
    actions = np.tile(mean, (len(CHANGES), LAST, 1))
    actions[:, :, 0] += CHANGES[:, :1]
    actions[:, 0, 1] += CHANGES[:, 1]  # a change of the steering lasts for one step only
    driven, gaps, later = zip(*(after_action(here, x, past, block, seed, drive) for x in np.clip(actions, -ACTION_SCALE, ACTION_SCALE)))
    images = [render(past[b * TICKS].astype(np.float32).astype(float), LINES, noise_key(seed, drive, b * TICKS)) for b in range(block - 2, block + 1)]
    return dict(images=np.stack(images), past_actions=np.stack(means[-2:]), actions=np.stack(driven), gap=np.stack(gaps), later_images=np.stack(later), drive=drive)


def choose(rows, count, key):
    return np.sort(np.random.default_rng(key).choice(len(rows), count, replace=False))


def test(a):
    with Pool(a.workers, limit_threads) as pool:
        found = pool.map(expert_drive, [(a.seed, d, True) for d in READER_DRIVES] + [(a.seed, d, False) for d in TEST_DRIVES], chunksize=1)
        reader, tested = found[:len(READER_DRIVES)], found[len(READER_DRIVES):]
        moments, images = [m for f, _ in reader for m in f], [x for _, f in reader for x in f]
        take = choose(moments, a.reader_images, [a.seed, 7314, 0])
        out = dict(reader_images=np.stack([images[i] for i in take]), reader_gap=np.array([moments[i][2] for i in take], float),
                   reader_drive=np.array([moments[i][0] for i in take]))
        moments = [m for f, _ in tested for m in f]
        jobs = [(a.seed, *moments[i][:2]) for i in choose(moments, a.states, [a.seed, 1842])]
        print(f"{len(take)} images for the reader; now {len(jobs)} test states", flush=True)
        states = pool.map(test_state, jobs, chunksize=1)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / "test.npz", **{k: np.stack([s[k] for s in states]) for k in states[0]}, **out, steps=np.array(STEPS))
    print(f"{a.out / 'test.npz'}: {len(states)} test states")


def limit_threads():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("train", "test"))
    p.add_argument("--data", choices=("expert", "noise", "burst"), default="expert")
    p.add_argument("--noise", choices=tuple(LEVELS), default="2.14", help="m/s^2, for noise and burst")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--transitions", type=int, default=TRANSITIONS, help="fewer for a quick try")
    p.add_argument("--states", type=int, default=STATES, help="fewer for a quick try")
    p.add_argument("--reader-images", type=int, default=READER_IMAGES, help="fewer for a quick try")
    a = p.parse_args()
    {"train": train, "test": test}[a.command](a)


if __name__ == "__main__":
    main()
