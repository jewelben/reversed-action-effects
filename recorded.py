"""The effect of the acceleration that a regression finds in recorded driving: Fig. 3 and the table of regressions in the appendix (CPU only).

    python recorded.py nuscenes --path v1.0-trainval_meta.tgz        # the file "Metadata" of nuScenes, after registration
    python recorded.py highd --path highd-dataset-v1.0/data          # after a request at levelxdata.com
    python recorded.py ngsim --path ngsim.csv                        # "Next Generation Simulation (NGSIM) Vehicle Trajectories" of the U.S. DOT, all as one CSV file
    python recorded.py argoverse2                                    # read from the open bucket of Argoverse 2, about 2 GB
    python recorded.py truckscenes                                   # the same for MAN TruckScenes, only the metadata

No data are part of this repository, and nothing is written. Each dataset has its own terms: Argoverse 2, nuScenes and MAN TruckScenes are CC BY-NC-SA 4.0,
highD is only for non-commercial research and must not be passed on. Please read them first.

A step is 0.5 s. The action is the mean acceleration of the own car over the next step, and the regression explains the change of the gap by it, given what a
single frame or three frames show. For the three datasets with 3D boxes, the car ahead is the nearest vehicle within 1.5 m of the path that the own car then
drives. highD and NGSIM name it. Moments below 3 m/s, with an acceleration above 5 m/s^2, or without the same car ahead in all four frames are left out.
"""
import argparse
import collections
import io
import json
import os
import re
import tarfile
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np  # noqa: E402

FARTHEST = {"highd": 90.0, "ngsim": 60.0, "nuscenes": 60.0, "argoverse2": 60.0, "truckscenes": 120.0}  # largest gap in m
FRONT = {"nuscenes": 3.7, "argoverse2": 3.8, "truckscenes": 5.3}  # m from the origin of the car, its rear axle, to its front
LABELS = {"nuscenes": 0.65, "truckscenes": 0.65}  # labeled every 0.5 s: longest time between two labels of a vehicle. 0.45 s for Argoverse 2, with 10 Hz
STEP, SLOWEST, STRONGEST, BESIDE, JUMP = 0.5, 3.0, 5.0, 1.5, 5.0  # s, m/s, m/s^2, m, and the largest change of a gap in one step in m
SEED = 20261224  # of the intervals in the paper
PAPER = {"highd": "-4.72 [-4.95, -4.52] and 0.75 [0.71, 0.81]", "ngsim": "-1.14 [-1.38, -0.92] and 0.94 [0.87, 1.00]", "nuscenes": "-5.53 [-7.74, -4.09] and 1.16 [0.79, 1.62]",
         "argoverse2": "-4.42 [-5.05, -3.83] and 0.85 [0.71, 1.00]", "truckscenes": "-3.61 [-7.22, -2.04] and 0.20 [0.09, 0.44]"}
ARGOVERSE = "https://argoverse.s3.us-east-1.amazonaws.com/"
TRUCKSCENES = "https://man-truckscenes.s3.eu-central-1.amazonaws.com/release/trainval/man-truckscenes_metadata_v1.2-trainval.zip"
VEHICLES = {"REGULAR_VEHICLE", "LARGE_VEHICLE", "BUS", "BOX_TRUCK", "TRUCK", "VEHICULAR_TRAILER", "TRUCK_CAB", "SCHOOL_BUS", "ARTICULATED_BUS"}


def moments(drive, time, speed, gaps, uneven=False):
    """(gaps [n, 4], acceleration, drive) of the usable steps of one scene. gaps: two steps ago, one step ago, now, and one step later."""
    if len(time) < 4:
        return np.empty((0, 4)), np.empty(0), []
    action = np.diff(speed, append=np.nan) / STEP
    i = np.arange(2, len(time) - 1)
    good = np.isfinite(gaps[i]).all(1) & (np.nan_to_num(speed[i], nan=-1) >= SLOWEST) & (np.abs(np.nan_to_num(action[i], nan=np.inf)) < STRONGEST)
    good &= np.isfinite(action[i - 1]) & np.isfinite(action[i - 2])
    if uneven:  # the time between two labels varies a little
        good &= (np.abs(np.stack([np.diff(time)[i - k] for k in range(3)]) - STEP) < 0.06).all(0)
    return gaps[i[good]], action[i[good]], [drive] * int(good.sum())


# ------------------------------------------------------------------------------------- 3D boxes: nuScenes, Argoverse 2, MAN TruckScenes

def heading(x, y, z, w):
    return np.arctan2(2 * (x * y + z * w), 1 - 2 * (y * y + z * z))


def beside_path(poses, boxes):
    """How far each box is to the side of the path that the car then drives, in m. 99 beyond the end of the path."""
    path, side = poses[:, 1:3], boxes[:, 3].copy()
    for now in np.unique(boxes[:, 0]):
        i, rows = np.argmin(np.abs(poses[:, 0] - now)), np.flatnonzero(boxes[:, 0] == now)
        ahead = path[i:][np.r_[True, np.hypot(*np.diff(path[i:], axis=0).T) > 0.05]]
        if len(ahead) < 4:  # the car stands, or its path ends here
            side[rows] = np.where(np.abs(side[rows]) < 1.2, side[rows], 99)
            continue
        c, s = np.cos(poses[i, 3]), np.sin(poses[i, 3])
        place = path[i] + np.column_stack([c * boxes[rows, 2] - s * side[rows], s * boxes[rows, 2] + c * side[rows]])
        near = np.hypot(*(place[:, None] - ahead[None]).transpose(2, 0, 1)).argmin(1)
        inside = (near > 0) & (near < len(ahead) - 1)
        k = near[inside]
        along, off = ahead[k + 1] - ahead[k - 1], place[inside] - ahead[k]
        side[rows] = 99
        side[rows[inside]] = (along[:, 0] * off[:, 1] - along[:, 1] * off[:, 0]) / np.maximum(np.hypot(*along.T), 1e-6)
    return side


def scene_moments(job):
    """poses [time, x, y, heading] on the map, boxes [time, number, ahead, to the left, length] from the car."""
    data, drive, poses, boxes = job
    poses = poses[np.r_[True, np.diff(poses[:, 0]) > 1e-3]]
    if len(poses) < 30:
        return moments(drive, [], [], [])
    side, t = beside_path(poses, boxes), poses[:, 0]
    at = np.unique(boxes[:, 0]) if data in LABELS else np.arange(t[0], t[-1], STEP)
    driven, speed = np.r_[0, np.cumsum(np.hypot(*np.diff(poses[:, 1:3], axis=0).T))], np.full(len(at), np.nan)
    for i, now in enumerate(at):
        near = np.abs(t - now) <= 0.35 + 1e-6
        if near.sum() >= 5 and now - t[0] > 0.34 and t[-1] - now > 0.34:
            speed[i] = np.polyfit(t[near] - now, driven[near], 2)[1]
    gap, beside = [], []  # of every vehicle at every step
    for number in np.unique(boxes[:, 1]):
        own = np.flatnonzero(boxes[:, 1] == number)
        own = own[np.argsort(boxes[own, 0])]
        if len(own) > 1:
            seen = boxes[own, 0]
            k = np.clip(np.searchsorted(seen, at), 1, len(own) - 1)
            ok = (seen[k] - seen[k - 1] < LABELS.get(data, 0.45)) & (at >= seen[k - 1]) & (at <= seen[k])
            gap.append(np.where(ok, np.interp(at, seen, boxes[own, 2] - FRONT[data] - boxes[own, 4] / 2), np.nan))
            beside.append(np.where(ok, np.interp(at, seen, side[own]), np.nan))
    gaps = np.full((len(at), 4), np.nan)
    if gap:
        gap, beside = np.array(gap), np.array(beside)
        near = np.where((np.abs(beside) < BESIDE) & (gap > 3) & (gap < FARTHEST[data]), gap, np.inf)
        for i in np.flatnonzero(np.isfinite(near).any(0)):
            d = gap[near[:, i].argmin()]
            gaps[i, 2] = d[i]
            for way, steps in ((-1, 2), (1, 1)):
                for j in range(i + way, i + way * (steps + 1), way):
                    if not (0 <= j < len(at) and abs(d[j] - d[j - way]) < JUMP):
                        break
                    gaps[i, 2 + j - i] = d[j]
    return moments(drive, at, speed, gaps, uneven=data in LABELS)


def nuscenes_tables(data, table):
    """Scenes of nuScenes, and of MAN TruckScenes with the same tables. table(name) gives the rows of one table."""
    category = {c["token"]: c["name"] for c in table("category")}
    wanted = {i["token"] for i in table("instance") if re.match(r"vehicle\.(?!.*(cycle|ego))", category[i["category_token"]])}
    drive = {s["token"]: s["log_token"] or s["name"].rsplit("-", 1)[0] for s in table("scene")}
    pose = sorted(table("ego_pose"), key=lambda p: p["timestamp"])
    all_poses = np.array([[p["timestamp"] / 1e6, *p["translation"][:2], heading(*p["rotation"][1:], p["rotation"][0])] for p in pose])
    boxes, number, scenes = collections.defaultdict(list), {}, collections.defaultdict(list)
    for a in table("sample_annotation"):
        if a["instance_token"] in wanted:
            boxes[a["sample_token"]].append((number.setdefault(a["instance_token"], len(number)), *a["translation"][:2], a["size"][1]))
    for s in sorted(table("sample"), key=lambda s: s["timestamp"]):
        scenes[s["scene_token"]].append((s["timestamp"] / 1e6, boxes[s["token"]]))
    for token, samples in scenes.items():
        first, last = np.searchsorted(all_poses[:, 0], [samples[0][0] - 0.05, samples[-1][0] + 0.05])
        poses, found = all_poses[first:last], []
        for now, seen in samples:  # from the map to the car
            x, y = (np.interp(now, poses[:, 0], poses[:, k]) for k in (1, 2))
            angle = poses[np.argmin(np.abs(poses[:, 0] - now)), 3]
            c, s = np.cos(angle), np.sin(angle)
            found += [(now, k, c * (a - x) + s * (b - y), -s * (a - x) + c * (b - y), length) for k, a, b, length in seen]
        yield data, drive[token], poses, np.array(found, float).reshape(-1, 5)


def nuscenes(path):
    with tarfile.open(path) as tar:
        wanted = {"category", "instance", "scene", "sample", "ego_pose", "sample_annotation"}
        files = {Path(m.name).stem: tar.extractfile(m).read() for m in tar if m.name.endswith(".json") and Path(m.name).stem in wanted}
    return nuscenes_tables("nuscenes", lambda name: json.loads(files[name]))


def get(url, **options):
    import requests
    for _ in range(5):
        r = requests.get(url, timeout=90, **options)
        if r.ok:
            return r
    r.raise_for_status()


def truckscenes(path):
    if path is None:
        import requests
        size, part = int(requests.head(TRUCKSCENES, timeout=30).headers["Content-Length"]), 32 << 20
        with ThreadPoolExecutor(12) as pool:
            path = io.BytesIO(b"".join(r.content for r in pool.map(lambda a: get(TRUCKSCENES, headers={"Range": f"bytes={a}-{min(size, a + part) - 1}"}), range(0, size, part))))
    with zipfile.ZipFile(path) as z:
        files = {Path(n).stem: n for n in z.namelist() if n.endswith(".json")}
        yield from nuscenes_tables("truckscenes", lambda name: json.loads(z.read(files[name])))


def argoverse_scene(prefix):
    import pandas as pd
    p, a = (pd.read_feather(io.BytesIO(get(f"{ARGOVERSE}{prefix}{name}.feather").content)) for name in ("city_SE3_egovehicle", "annotations"))
    p, a = p.sort_values("timestamp_ns"), a[a["category"].isin(VEHICLES)]
    start = p["timestamp_ns"].iloc[0]
    poses = np.column_stack([(p["timestamp_ns"] - start) / 1e9, p["tx_m"], p["ty_m"], heading(*(p[k].to_numpy() for k in ("qx", "qy", "qz", "qw")))])
    boxes = np.column_stack([(a["timestamp_ns"] - start) / 1e9, np.unique(a["track_uuid"], return_inverse=True)[1], a[["tx_m", "ty_m", "length_m"]]])
    return "argoverse2", prefix.split("/")[-2], poses, boxes.astype(float).reshape(-1, 5)


def argoverse2(_):
    scenes = []
    for part in ("train", "val"):
        more = {}
        while more is not None:
            text = get(ARGOVERSE, params={"list-type": "2", "prefix": f"datasets/av2/sensor/{part}/", "delimiter": "/", **more}).text
            scenes += re.findall("<CommonPrefixes><Prefix>(.*?)</Prefix>", text)
            token = re.search("<NextContinuationToken>(.*?)</", text)
            more = {"continuation-token": token.group(1)} if token else None
    with ThreadPoolExecutor(16) as pool:
        yield from pool.map(argoverse_scene, scenes)


# --------------------------------------------------------------------------------------- tracks of all vehicles: highD and NGSIM

def highd(path):
    files = sorted(Path(path).glob("*_tracks.csv"))
    if not files:
        raise SystemExit(f"No recordings like 01_tracks.csv in {path}. highD has them in its folder data")
    return files


def highd_tracks(file):
    import pandas as pd
    t = pd.read_csv(file, usecols=["frame", "id", "x", "width", "laneId", "precedingId"])
    t = t.merge(pd.read_csv(file.with_name(file.name.replace("tracks", "tracksMeta")))[["id", "drivingDirection"]], on="id")
    t["s"] = np.where(t["drivingDirection"] == 1, -1.0, 1.0) * (t["x"] + t["width"] / 2)
    return t.rename(columns={"laneId": "lane", "precedingId": "ahead", "width": "length"}).assign(drive=str(int(file.name.split("_")[0])))


def ngsim(path):
    """The six recorded periods of US-101 and I-80, without on-ramps and exits. Lengths are in feet."""
    import pandas as pd
    columns = {"vehicle_id": "id", "frame_id": "frame", "global_time": "ms", "local_y": "y", "v_length": "length", "lane_id": "lane", "preceding": "ahead", "location": "place"}
    more = ["local_x", "v_acc"]  # only to find rows that are given twice
    t = pd.concat([part.rename(columns=str.lower)[[*columns, *more]] for part in pd.read_csv(path, chunksize=2_000_000, low_memory=False)], ignore_index=True).rename(columns=columns)
    t["place"] = t["place"].str.lower()
    parts = []
    for first, place, lanes in ((1, "us-101", 5), (2, "i-80", 6)):  # the order matters for the random draws of the interval
        d = t[(t["place"] == place) & t["lane"].between(1, lanes)].drop_duplicates()
        for period, g in d.groupby((d["ms"] - 100 * d["frame"]) // 60_000):  # a frame is 0.1 s, counted from the start of the period
            g = g.drop_duplicates(["frame", "id"])
            parts.append(g.assign(s=(g["y"] - g["length"] / 2) * 0.3048, length=g["length"] * 0.3048, drive=f"{first} {place} {period}"))
    return parts


def track_moments(job):
    """Moments of every vehicle of one recording, given as a table with frame, id, s (its center along the road), length, lane, ahead (id of the car ahead)."""
    import pandas as pd
    data, tracks = job
    t, fps = (highd_tracks(tracks), 25) if data == "highd" else (tracks, 10)
    t = t.merge(t[["frame", "id", "s", "length"]].rename(columns={"id": "ahead", "s": "s2", "length": "length2"}), on=["frame", "ahead"], how="left").sort_values(["id", "frame"], kind="stable")
    frame, number, s, lane, ahead, s2, length, length2 = (t[k].to_numpy(float) for k in ("frame", "id", "s", "lane", "ahead", "s2", "length", "length2"))
    gap = np.where(ahead == 0, np.nan, s2 - s - (length + length2) / 2)
    half, found = int(0.35 * fps + 1e-6), []
    window = np.arange(-half, half + 1)
    for part in np.split(np.arange(len(t)), np.flatnonzero((np.diff(number) != 0) | (np.diff(frame) != 1)) + 1):
        n = len(part)
        if n < 1.5 * fps:
            continue
        speed = np.full(n, np.nan)
        speed[half:n - half] = np.convolve(s[part], window[::-1], "valid") / (window @ window) * fps
        same = np.cumsum(np.r_[0, (np.diff(lane[part]) != 0) | (np.diff(ahead[part]) != 0)])  # changes with the lane or the car ahead
        at = np.arange(0, n - 1, fps * STEP)
        low = at.astype(int)
        high, w = np.where(at > low, low + 1, low), at - low
        d = np.where(same[low] == same[high], (1 - w) * gap[part][low] + w * gap[part][high], np.nan)
        gaps = np.full((len(at), 4), np.nan)
        for k in range(-2, 2):
            i = np.arange(max(0, -k), len(at) - max(0, k))
            gaps[i, 2 + k] = np.where(same[low[i]] == same[low[i + k]], d[i + k], np.nan)
        gaps[~((d > 3) & (d < FARTHEST[data]))] = np.nan
        found.append(moments(t["drive"].iloc[0], at / fps, (1 - w) * speed[low] + w * speed[high], gaps))
    return tuple(np.concatenate(x) for x in zip(*found))


def main():
    from driveeffect import check_dataset
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", choices=FARTHEST)
    p.add_argument("--path", type=Path, help="needed for highd, ngsim and nuscenes")
    p.add_argument("--workers", type=int, default=min(24, os.cpu_count()))
    a = p.parse_args()
    if a.path is None and a.data not in ("argoverse2", "truckscenes"):
        p.error(f"{a.data} needs --path")
    source = globals()[a.data](a.path)
    with ProcessPoolExecutor(a.workers) as pool:
        found = pool.map(track_moments, [(a.data, part) for part in source]) if a.data in ("highd", "ngsim") else pool.map(scene_moments, source, chunksize=8)
        gaps, acceleration, drive = (np.concatenate(x) for x in zip(*(f for f in found if len(f[1]))))
    print(a.data, check_dataset(gaps, acceleration, drive, seconds=STEP, seed=SEED), f"In the paper: {PAPER[a.data]}", sep="\n")


if __name__ == "__main__":
    main()
