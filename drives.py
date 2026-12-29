"""The training data of all models: one folder with images.npy and transitions.npz.

images   [images, 32, 512] uint8
before   [transitions, 3]    rows of the last three images, 0.5 s apart, oldest first
after    [transitions]       row of the image 0.5 s later
actions  [transitions, 3, 2] acceleration (m/s^2) and steering (rad): the two between the three images, then the current one
drive    [transitions]       number of the drive
"""
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", message="The given NumPy array is not writable")  # the published images are only read

STEPS, BATCH = 20_000, 128
LEVELS = {"0.11": 0.1068791641047344, "0.43": 0.4275166564189376, "0.86": 0.8550333128378752, "2.14": 2.137583282094688}  # noise on the acceleration in m/s^2
INPUTS = {"one": (1, 1), "frames": (3, 1), "both": (3, 3)}  # how many images and how many actions a model receives


def save(folder, images, **transitions):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "transitions.npz", **transitions)
    np.save(folder / "images.npy", images)


def load(source):
    """A folder written by simulate.py or highd.py, or for example hub:expert:1 for our published drives (expert or noise, seed 1, 2 or 3)."""
    if str(source).startswith("hub:"):
        from driveeffect import training_images
        _, name, seed = str(source).split(":")
        d = training_images(name, seed=int(seed))
        now, rows = d["transitions"], d["transitions"][:, None] + np.arange(-2, 1)
        return {"images": np.asarray(d["images"]), "before": rows, "after": now + 1, "actions": d["action"][rows], "drive": d["drive"][now]}
    with np.load(Path(source) / "transitions.npz") as d:
        return {"images": np.load(Path(source) / "images.npy"), **{k: d[k] for k in d.files}}


def batches(size, seed, steps, batch=BATCH):
    """Rows of every training step: each pass over the data has its own order, which depends only on the seed."""
    per_pass = size // batch
    if not per_pass:
        raise ValueError(f"{size} transitions are fewer than one batch of {batch}")
    for step in range(steps):
        if step % per_pass == 0:
            order = np.random.default_rng([seed, step // per_pass]).permutation(size)
        i = step % per_pass
        yield order[i * batch:(i + 1) * batch]
