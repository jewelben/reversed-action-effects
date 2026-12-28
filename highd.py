"""Training drives and test states from the highD dataset, with or without noise on the recorded driver (CPU only).

    python highd.py prepare --highd PATH/highd-dataset-v1.0/data              # once: reads the recordings, a few minutes
    python highd.py train --noise 0 --seed 1 --out data/highd-1               # the recorded drivers
    python highd.py train --noise 2.14 --seed 1 --out data/highd-noise-1      # the same with noise on the acceleration
    python highd.py test --seed 1 --out data/highd-test-1                     # 300 states with 5 actions each, for evaluate.py

highD is not part of this repository. Request it at https://levelxdata.com/highd-dataset. Its terms do not allow to pass on the data or modified
versions of them, which includes the files that this program writes. Keep them private.

A step is 0.5 s. The action is the mean recorded acceleration over the step, and the steering is 0. An image shows the vehicles in the lane of the car,
and this lane always as the third one of four. The car with noise is moved in the recording, the other vehicles keep their motion, and the driver
reacts to the difference as the recorded drivers do on average.
"""
import argparse
import json
import os
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import drives
from render import AHEAD, BEHIND, render
from simulate import LEVELS

LINES, CENTER = (0.0, 4.0, 8.0, 12.0, 16.0), 10.0  # lane lines, and the center of the lane that the car is moved to
MARGIN = 20.0  # m; highD drops a vehicle as soon as it touches the end of the recorded section
FRAMES, T, LIMIT = 12.5, 0.5, 5.0  # recorded frames per step, seconds per step, largest acceleration
PAST, TRANSITIONS = 2, 100_000
CHANGES, STEPS = np.array([0, -1, -0.5, 0.5, 1]), (1, 5)  # test: changes of the acceleration in m/s^2, and the steps after which the gap is compared
STATES, READER_IMAGES = 300, 5_000
ORDER = np.random.default_rng(15).permutation(np.arange(1, 61)).tolist()
PARTS = {"train": sorted(ORDER[:40]), "reader": sorted(ORDER[48:56]), "test": sorted(ORDER[56:])}  # 60 recordings
X, Y, SPEED, LENGTH, LANE = 1, 2, 4, 5, 7  # columns of a state, see render.py


# -------------------------------------------------------------------------------------------------------------- recordings

def convert(job):
    """Write one recording as arrays sorted by frame. Every vehicle is turned so that it drives toward +x."""
    import pandas as pd
    source, work, number = job
    t = pd.read_csv(source / f"{number:02d}_tracks.csv", usecols=["frame", "id", "x", "y", "width", "height", "xVelocity", "xAcceleration", "laneId"])
    t = t.merge(pd.read_csv(source / f"{number:02d}_tracksMeta.csv")[["id", "drivingDirection"]], on="id").sort_values(["frame", "id"], kind="stable")
    lines = pd.read_csv(source / f"{number:02d}_recordingMeta.csv").iloc[0]
    sign = np.where(t["drivingDirection"] == 1, -1.0, 1.0)
    rows = np.column_stack([t["id"], sign * (t["x"] + t["width"] / 2), sign * (t["y"] + t["height"] / 2), sign * t["xVelocity"], t["width"], t["height"], t["laneId"],
                            sign * t["xAcceleration"], sign])
    upper, lower = (np.array([float(v) for v in str(lines[k]).split(";")]) for k in ("upperLaneMarkings", "lowerLaneMarkings"))
    np.savez(work / f"{number:02d}.npz", frame=t["frame"].to_numpy(), rows=rows, ends=np.array([t["x"].min(), (t["x"] + t["width"]).max()]), upper=upper, lower=lower)


class Recording:
    """rows: id, x, y, speed, length, width, lane, acceleration, direction (+1 or -1)."""

    def __init__(self, work, number):
        with np.load(work / f"{number:02d}.npz") as d:
            self.frame, self.rows, self.ends, self.upper, self.lower = (d[k] for k in ("frame", "rows", "ends", "upper", "lower"))
        self.start = np.searchsorted(self.frame, np.arange(self.frame.max() + 3))
        self.number = number

    def at(self, frame, vehicle):
        """The vehicles in the lane of this vehicle [vehicles, 8], itself first and moved sideways so that the lane is centered at CENTER."""
        low = int(np.floor(frame))
        a, b = (self.rows[self.start[f]:self.start[f + 1]] for f in (low, low + 1 if frame > low else low))
        _, i, j = np.intersect1d(a[:, 0], b[:, 0], assume_unique=True, return_indices=True)
        x = a[i].copy()
        x[:, 1:4] += (frame - low) * (b[j][:, 1:4] - x[:, 1:4])
        me = x[x[:, 0] == vehicle]
        x = np.concatenate([me, x[(x[:, 0] != vehicle) & (x[:, 8] == me[0, 8]) & (x[:, 6] == me[0, 6])]])
        lines = self.lower if me[0, 8] > 0 else -self.upper[::-1]
        lane = int(np.clip(np.searchsorted(lines, me[0, 2]), 1, len(lines) - 1))
        x[:, 2] += CENTER - (lines[lane - 1] + lines[lane]) / 2
        return np.column_stack([x[:, :3], np.zeros(len(x)), x[:, 3:7]])

    def section(self, vehicle):
        """Both ends of the recorded road section in the driving direction of a vehicle."""
        return self.ends if self.rows[self.rows[:, 0] == vehicle][0, 8] > 0 else -self.ends[::-1]

    def accelerations(self, vehicle, first, steps):
        """Mean recorded acceleration over each step."""
        ends = self.start[first], self.start[first + int(np.ceil(steps * FRAMES)) + 1]
        a = self.rows[ends[0]:ends[1]]
        a = a[a[:, 0] == vehicle, 7]
        area = np.r_[0.0, np.cumsum((a[1:] + a[:-1]) / 2)]
        return np.diff(np.interp(np.arange(steps + 1) * FRAMES, np.arange(len(a)), area)) / FRAMES


@lru_cache(maxsize=1)
def recording(work, number):
    return Recording(work, number)


def usable(job):
    """[recording, vehicle, first frame, steps]: where the whole image lies inside the recorded section, cut at every lane change."""
    work, number = job
    r, out = recording(work, number), []
    order = np.argsort(r.rows[:, 0], kind="stable")
    for rows in np.split(order, np.flatnonzero(np.diff(r.rows[order, 0])) + 1):
        x, frame = r.rows[rows], r.frame[rows]
        low, high = r.ends if x[0, 8] > 0 else -r.ends[::-1]
        inside = np.flatnonzero((x[:, 1] - BEHIND - MARGIN >= low) & (x[:, 1] + AHEAD + MARGIN <= high))
        if not len(inside):
            continue
        first, last = inside[0], inside[-1]
        gapless = last - first == frame[last] - frame[first] == len(inside) - 1
        if not gapless or frame[last] - frame[first] < FRAMES or np.abs(x[first:last + 1, 7]).max() > LIMIT:
            continue
        cuts = [first, *(first + 1 + np.flatnonzero(np.diff(x[first:last + 1, 6]))), last + 1]
        for a, b in zip(cuts, cuts[1:]):
            steps = int((frame[b - 1] - frame[a]) // FRAMES)
            if steps > PAST:
                out.append((number, int(x[0, 0]), int(frame[a]), steps))
    return out


def car_ahead(state):
    """Row of the next car ahead and the gap to it, or (None, NaN) if its rear end is not in the image."""
    distance = state[1:, X] - state[0, X]
    ahead = np.flatnonzero(distance > 0)
    if not len(ahead):
        return None, np.nan
    i = int(ahead[np.argmin(distance[ahead])]) + 1
    if distance[i - 1] - state[i, LENGTH] / 2 > AHEAD:
        return None, np.nan
    return i, distance[i - 1] - (state[i, LENGTH] + state[0, LENGTH]) / 2


def by_recording(rows, **same):
    """One job per recording, in the order of the list: (recording, its rows as (position in the list, vehicle, first frame, steps), other arguments)."""
    jobs = {}
    for i, (number, *rest) in enumerate(np.asarray(rows).tolist()):
        jobs.setdefault(number, []).append((i, *rest))
    return [(number, found, same) for number, found in jobs.items()]


# ------------------------------------------------------------------------------------------------- how recorded drivers react

def observed(job):
    """[action, gap, closing speed, own speed, car ahead visible] of every step."""
    number, rows, same = job
    r, out = recording(same["work"], number), []
    for _, vehicle, first, steps in rows:
        for k, action in enumerate(r.accelerations(vehicle, first, steps)):
            state = r.at(first + k * FRAMES, vehicle)
            lead, gap = car_ahead(state)
            out.append([action, 0, 0, state[0, SPEED], 0] if lead is None else [action, gap, state[0, SPEED] - state[lead, SPEED], state[0, SPEED], 1])
    return out


def reactions(pool, work, rows):
    """Least squares fit of the recorded acceleration, with and without a visible car ahead."""
    x = np.array([r for part in pool.imap(observed, by_recording(rows, work=work)) for r in part])
    seen, one = x[:, 4] > 0, np.ones(len(x))
    gap, closing, speed, _ = np.linalg.lstsq(np.column_stack([x[:, 1:4], one])[seen], x[seen, 0], rcond=None)[0]
    free = np.linalg.lstsq(np.column_stack([x[:, 3], one])[~seen], x[~seen, 0], rcond=None)[0][0]
    return {k: float(v) for k, v in {"gap": gap, "closing": closing, "speed": speed, "free": free}.items()}


def prepare(a, pool):
    a.work.mkdir(parents=True, exist_ok=True)
    pool.map(convert, [(a.highd, a.work, n) for n in range(1, 61)], chunksize=1)
    found = pool.map(usable, [(a.work, n) for n in range(1, 61)], chunksize=1)
    rows = {part: np.array([r for n in numbers for r in found[n - 1]]) for part, numbers in PARTS.items()}
    np.savez(a.work / "vehicles.npz", **rows)
    few = rows["train"][np.random.default_rng([0, 21]).permutation(len(rows["train"]))[:6_000]]
    found = reactions(pool, a.work, few)
    (a.work / "reactions.json").write_text(json.dumps(found) + "\n")
    print({part: f"{len(r)} vehicles" for part, r in rows.items()}, {k: round(v, 4) for k, v in found.items()})


# ----------------------------------------------------------------------------------------------------------- training drives

def moved(state, dx, dv):
    state = state.copy()
    state[0, X] += dx
    state[0, SPEED] += dv
    return state


def possible(recorded, now, section):
    """Whether the car can be here: the image inside the recorded section, moving, and no contact with the vehicles ahead and behind."""
    side = np.sign(recorded[1:, X] - recorded[0, X])
    return (now[0, X] - BEHIND - MARGIN >= section[0] and now[0, X] + AHEAD + MARGIN <= section[1] and now[0, SPEED] > 0
            and not (side * (now[1:, X] - now[0, X]) <= (now[1:, LENGTH] + now[0, LENGTH]) / 2).any())


def replay(states, recorded, section, noise, react):
    """Drive again with noise [steps] on the recorded accelerations: (actions, states), until the first impossible state."""
    dx = dv = 0.0
    actions, out = [], [states[0]]
    for k, a in enumerate(recorded):
        ahead = car_ahead(out[-1])[0] is not None
        extra = noise[k] + (-react["gap"] * dx + (react["closing"] + react["speed"]) * dv if ahead else react["free"] * dv)
        action = min(max(a + extra, -LIMIT), LIMIT) if extra else a
        dx, dv = dx + dv * T + (action - a) * T * T / 2, dv + (action - a) * T
        now = moved(states[k + 1], dx, dv)
        if (dx or dv) and not possible(states[k + 1], now, section):
            break
        actions.append(action)
        out.append(now)
    return np.array(actions), out


def training_drives(job):
    """[(position in the list, images, actions)] of the vehicles of one recording."""
    number, rows, same = job
    r, out = recording(same["work"], number), []
    for item, vehicle, first, steps in rows:
        states = [r.at(first + k * FRAMES, vehicle) for k in range(steps + 1)]
        noise = same["noise"] * np.random.default_rng([same["seed"], item, 21]).normal(size=steps)
        actions, states = replay(states, r.accelerations(vehicle, first, steps), r.section(vehicle), noise, same["react"])
        if len(actions) > PAST:
            out.append((item, np.stack([render(s, LINES, (same["seed"], item, k + 1)) for k, s in enumerate(states)]), actions))
    return out


def train(a, pool):
    with np.load(a.work / "vehicles.npz") as d:
        rows = d["train"]
    rows = rows[np.random.default_rng([a.seed, 15, True]).permutation(len(rows))]
    enough = 1 + np.searchsorted(np.cumsum(rows[:, 3] - PAST), a.transitions)
    if a.noise != "0":  # some drives end early
        enough = int(1.6 * enough)
    same = {"work": a.work, "seed": a.seed, "noise": 0.0 if a.noise == "0" else LEVELS[a.noise], "react": json.loads((a.work / "reactions.json").read_text())}
    found = sorted((f for part in pool.imap_unordered(training_drives, by_recording(rows[:enough], **same)) for f in part), key=lambda f: f[0])
    images, parts, at, total = [], [], 0, 0
    for item, new, actions in found:
        now, both = np.arange(PAST, len(actions)), np.column_stack([actions, np.zeros(len(actions))]).astype(np.float32)
        context = now[:, None] + np.arange(-PAST, 1)
        images.append(new)
        parts.append((at + context, at + now + 1, both[context], np.full(len(now), item)))
        at, total = at + len(new), total + len(now)
        if total >= a.transitions:
            break
    if total < a.transitions:
        raise SystemExit(f"Only {total} transitions")
    before, after, actions, drive = (np.concatenate(p)[:a.transitions] for p in zip(*parts))
    drives.save(a.out, np.concatenate(images), before=before, after=after, actions=actions, drive=drive)
    print(f"{a.out}: {len(after)} transitions from {len(parts)} drives; standard deviation of the acceleration {actions[:, -1, 0].std():.3f} m/s^2")


# --------------------------------------------------------------------------------------------------------------- test states

def reader_images(job):
    number, rows, same = job
    r, out = recording(same["work"], number), []
    for item, vehicle, frame, _ in rows:
        state = r.at(frame, vehicle)
        lead, gap = car_ahead(state)
        if lead is not None:
            out.append((render(state, LINES, (same["seed"], 900_000 + item, 0)), gap, number * 100_000 + vehicle))
    return out


def test_states(job):
    """States with the same car ahead for the next 2.5 s. A change of the acceleration by d moves the car by d t^2 / 2."""
    number, rows, same = job
    r, out = recording(same["work"], number), []
    for item, vehicle, frame, _ in rows:
        states = [r.at(frame + k * FRAMES, vehicle) for k in range(max(STEPS) + 1)]
        lead, _ = car_ahead(states[0])
        if lead is None:
            continue
        who = states[0][lead, 0]

        def follows(state):
            """The same lane, and the next vehicle in it is still the same one, in the image or not."""
            distance = state[1:, X] - state[0, X]
            return state[0, LANE] == states[0][0, LANE] and (distance > 0).any() and state[1:][distance > 0][np.argmin(distance[distance > 0]), 0] == who
        if not all(follows(s) for s in states):
            continue
        gaps, later = np.full((len(CHANGES), len(STEPS)), np.nan), np.zeros((len(CHANGES), len(STEPS), 32, 512), np.uint8)
        for i, d in enumerate(CHANGES):
            for j, step in enumerate(STEPS):
                now = moved(states[step], d * (step * T) ** 2 / 2, d * step * T)
                near, gap = car_ahead(now)
                if near is not None and now[near, 0] == who and gap > 0 and now[0, SPEED] >= 0:
                    gaps[i, j], later[i, j] = gap, render(now, LINES, (same["seed"], 950_000 + item, step))
        if not np.isfinite(gaps[0]).all():
            continue
        recorded, past = r.accelerations(vehicle, frame, max(STEPS)), r.accelerations(vehicle, int(frame - PAST * FRAMES), PAST)
        before = [render(r.at(frame - k * FRAMES, vehicle), LINES, (same["seed"], 950_000 + item, 10 + k)) for k in (2, 1)]
        actions = np.zeros((len(CHANGES), max(STEPS), 2))
        actions[..., 0] = recorded + CHANGES[:, None]
        out.append(dict(images=np.stack([*before, render(states[0], LINES, (same["seed"], 950_000 + item, 0))]), later_images=later, gap=gaps, drive=number * 100_000 + vehicle,
                        past_actions=np.column_stack([past, np.zeros(PAST)]), actions=actions))
    return out


def test(a, pool):
    rng, picked = np.random.default_rng([a.seed, 15, 7]), {}
    with np.load(a.work / "vehicles.npz") as d:
        vehicles = {k: d[k] for k in d.files}
    for part, steps, want in (("reader", 0, 3 * READER_IMAGES), ("test", PAST + max(STEPS), 6 * STATES)):  # more than needed, since not all are usable
        c = vehicles[part][vehicles[part][:, 3] >= steps]
        c = c[rng.choice(len(c), size=want, replace=want > len(c))]
        c[:, 2] += rng.integers(0, ((c[:, 3] - steps) * FRAMES).astype(int) + 1) + int((part == "test") * PAST * FRAMES)
        picked[part] = by_recording(c, work=a.work, seed=a.seed)
    images = [f for part in pool.imap(reader_images, picked["reader"]) for f in part]
    states = [f for part in pool.imap(test_states, picked["test"]) for f in part]
    images = [images[i] for i in rng.permutation(len(images))[:READER_IMAGES]]
    states = [states[i] for i in rng.permutation(len(states))[:STATES]]
    assert len(images) == READER_IMAGES and len(states) == STATES, "Not enough usable moments"
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / "test.npz", **{k: np.stack([s[k] for s in states]) for k in states[0]}, reader_images=np.stack([x for x, _, _ in images]),
                        reader_gap=np.array([g for _, g, _ in images]), reader_drive=np.array([v for _, _, v in images]), steps=np.array(STEPS))
    print(f"{a.out / 'test.npz'}: {len(states)} test states")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("prepare", "train", "test"))
    p.add_argument("--highd", type=Path, help="prepare: the folder with 01_tracks.csv")
    p.add_argument("--work", type=Path, default=Path("data/highd-recordings"), help="folder for the converted recordings")
    p.add_argument("--noise", choices=("0", *LEVELS), default="0", help="m/s^2")
    p.add_argument("--seed", type=int, default=1, help="1 to 5 in the paper")
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=min(40, os.cpu_count()))
    p.add_argument("--transitions", type=int, default=TRANSITIONS, help="fewer for a quick try")
    a = p.parse_args()
    if (a.highd if a.command == "prepare" else a.out) is None:
        p.error("prepare needs --highd, train and test need --out")
    os.umask(0o077)  # the files are only for you
    with Pool(a.workers) as pool:
        {"prepare": prepare, "train": train, "test": test}[a.command](a, pool)


if __name__ == "__main__":
    main()
