"""Measure the effect of the acceleration on the gap to the car ahead that a model has learned, divided by the true effect.

    python evaluate.py models/latent-noise-both-1.pt --test data/test-1
    python evaluate.py models/latent-noise-both-*.pt --test data/test-{seed}    # each model with the test states of its seed, then the mean over the seeds
    python evaluate.py hub:latent-noise-both-1 --test hub                       # our published model on the published test states of its seed

1 is correct, 0 means that the action has no effect on average, and a negative value means that the effect is reversed. The measurement comes from
https://github.com/jewelben/DriveEffect. The result of every model is also written to a .json file next to it, or to models/published/ for a
published one. Published models are {latent or image}-{expert or noise}-{one, frames or both}-{seed}, with seeds 1 to 5, and 1 to 8 for latent models with one image.
"""
import argparse
import contextlib
import sys
from pathlib import Path

import torch
from driveeffect import evaluate, evaluate_images, load_test, over_seeds, save
from driveeffect.example import LeWorldModel
from driveeffect.image_model import ImageModel
from driveeffect.simulator import data_file

from drives import INPUTS


def only_current(_, given):
    """Hide the previous actions from a model that was trained without them."""
    actions = given[0].clone()
    actions[:, :-1] = 0
    return (actions,)


def read(name):
    """(weights and what they need, file for the result) of a file of the two trainers or of a published model."""
    if not name.startswith("hub:"):
        return torch.load(name, map_location="cpu", weights_only=True), Path(name).with_suffix(".json")
    from safetensors.torch import load_file
    name = name.removeprefix("hub:")
    kind, data, inputs, seed = name.split("-")
    about = {"predicts": {"latent": "latents", "image": "images"}[kind], "inputs": inputs, "seed": int(seed), "data": data}
    return {"model": load_file(data_file(f"table1/{name}.safetensors")), **about}, Path("models/published") / f"{name}.json"


def load_model(saved, device):
    """The model, and what is known about it."""
    images, actions = INPUTS[saved["inputs"]]
    model = ImageModel(images, actions) if saved["predicts"] == "images" else LeWorldModel(images)
    model.load_state_dict(saved.pop("model"))
    if saved["predicts"] == "latents":
        model.device = device
        if actions < images:
            model.action_encoder.register_forward_pre_hook(only_current)
    model = model.to(device).eval()
    if saved["predicts"] == "images" and device == "cuda":  # three times as fast
        torch.set_float32_matmul_precision("high")
        model = model.to(memory_format=torch.channels_last)
        model.compile()
    return model, saved


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="+", help="files of the two trainers, or for example hub:latent-noise-both-1 for a published model")
    p.add_argument("--test", required=True, help="hub for our published test states, or a folder of simulate.py test or highd.py test, where {seed} stands for the seed of the model")
    p.add_argument("--states", type=int, default=300, help="fewer for a quick look, which table1.py leaves out. On a CPU this saves little for models that predict latents, since the reader always needs 5,000 images")
    p.add_argument("--draws", type=int, default=8, help="generated images per action, for models that generate images")
    a = p.parse_args()
    device, results, kinds = "cuda" if torch.cuda.is_available() else "cpu", [], set()
    for name in a.models:
        saved, out = read(name)
        model, about = load_model(saved, device)
        test = load_test(seed=about["seed"]) if a.test == "hub" else load_test(a.test.format(seed=about["seed"]))
        with contextlib.redirect_stdout(sys.stderr):  # the progress
            print(f"Testing {out.stem}", flush=True)
            same = dict(test=test, states=a.states)
            found = evaluate_images(model.generate, draws=a.draws, batch=20, **same) if about["predicts"] == "images" else evaluate(model, **same)
        out.parent.mkdir(parents=True, exist_ok=True)
        save(found, out, **about, test=a.test)
        results.append(found)
        kinds.add((about["predicts"], about["inputs"]))
        print(out.stem, *(f"  after {steps * 0.5:g} s: {effect}" for steps, effect in found.items()), sep="\n", flush=True)
    if len(results) > 1 and len(kinds) == 1:  # the mean only makes sense for models that differ in the seed
        print("mean over the models", *(f"  after {steps * 0.5:g} s: {effect}" for steps, effect in over_seeds(results).items()), sep="\n")


if __name__ == "__main__":
    main()
