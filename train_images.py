"""Train a world model that generates images, as in the paper. Needs a GPU with 8 GB, for 10 to 25 minutes.

    python train_images.py --data data/noise-1 --inputs both --out models/image-noise-both-1.pt

A small network generates the next image from one image, three images ("frames"), or three images and the two actions between them ("both"), with flow matching
(Lipman et al. 2022). The network itself is in driveeffect/image_model.py.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import torch
from driveeffect.image_model import ImageModel, scaled

from drives import INPUTS, STEPS, batches, load

RATE, DECAY, WARMUP, AVERAGE = 3e-4, 1e-3, 500, 0.999
SENSOR = 0.12  # standard deviation of the sensor noise in the images, in the scale of the network


def loss_of(model, before, actions, following, draw):
    """Remove noise of a random strength from the next image. Errors count relative to what the sensor noise alone would leave."""
    clean = scaled(following)[:, None]
    t = torch.rand(len(clean), generator=draw, device=clean.device).clamp(1e-4, 1 - 1e-3)
    share = t[:, None, None, None]
    noisy = (1 - share) * torch.randn(clean.shape, generator=draw, device=clean.device) + share * clean
    weight = 1 / SENSOR ** 2 + (share / (1 - share)) ** 2
    return (weight * (model.clean(noisy, t, scaled(before), model.scaled_actions(actions)) - clean) ** 2).mean()


def train(data, inputs, seed, steps, device):
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    d = load(data)
    store = torch.from_numpy(d["images"]).to(device)
    before, after, actions = (torch.from_numpy(d[k]).to(device) for k in ("before", "after", "actions"))
    torch.manual_seed(seed)
    model = ImageModel(*INPUTS[inputs]).to(device, memory_format=torch.channels_last)
    mean = copy.deepcopy(model)  # the average of the weights over the last steps is the result
    optimizer, total, began = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=DECAY), 0.0, time.time()
    if device == "cuda":
        model.compile()
    for step, rows in enumerate(batches(len(after), seed, steps), 1):
        rows = torch.from_numpy(rows).to(device)
        for g in optimizer.param_groups:
            g["lr"] = RATE * min(1.0, step / WARMUP)
        draw = torch.Generator(device).manual_seed(1_000_000 * seed + step)
        loss = loss_of(model, store[before[rows][:, 3 - model.images:]], actions[rows], store[after[rows]], draw)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(mean.parameters()), list(model.parameters()), 1 - min(AVERAGE, (1 + step) / (10 + step)))
        total += loss.detach()
        if step % 500 == 0 or step == steps:
            print(json.dumps({"step": step, "loss": round(float(total) / (step % 500 or 500), 4), "minutes": round((time.time() - began) / 60, 1)}), flush=True)
            total = 0.0
    return {k: v.cpu() for k, v in mean.state_dict().items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder of simulate.py or highd.py, or for example hub:noise:1 for our published drives")
    p.add_argument("--inputs", choices=tuple(INPUTS), default="one", help="one image, three images, or three images and the two actions between them")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=STEPS, help=f"training steps, {STEPS:,} in the paper. table1.py leaves out models with fewer")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    state = train(a.data, a.inputs, a.seed, a.steps, "cuda" if torch.cuda.is_available() else "cpu")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "predicts": "images", "inputs": a.inputs, "seed": a.seed, "data": a.data, "trained_steps": a.steps}, a.out)


if __name__ == "__main__":
    main()
