"""Measure the effect of the acceleration on the gap to the car ahead that a model has learned, divided by the true effect.

    python evaluate.py models/noise-both-1.pt --test data/test-1
    python evaluate.py models/noise-both-*.pt --test data/test-{seed}      # each model with the test states of its seed, then the mean over the seeds
    python evaluate.py models/noise-both-1.pt --test hub                   # our published test states, those of seed 1

1 is correct, 0 means that the action has no effect, and a negative value means that the effect is reversed. The measurement comes from
https://github.com/jewelben/driving-action-effect. The result of every model is also written next to it as .json.
"""
import argparse
from pathlib import Path

import torch
from driving_action_effect import evaluate, evaluate_images, over_seeds, save
from driving_action_effect.example import LeWorldModel
from driving_action_effect.image_model import ImageModel

from drives import INPUTS


def only_current(_, given):
    """Hide the previous actions from a model that was trained without them."""
    actions = given[0].clone()
    actions[:, :-1] = 0
    return (actions,)


def load_model(file, device):
    saved = torch.load(file, map_location="cpu", weights_only=True)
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
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--test", required=True, help="folder of simulate.py test or highd.py test, where {seed} stands for the seed of the model, or hub")
    p.add_argument("--states", type=int, default=300, help="fewer for a quick look")
    p.add_argument("--draws", type=int, default=8, help="generated images per action, for models that generate images")
    a = p.parse_args()
    device, results, kinds = "cuda" if torch.cuda.is_available() else "cpu", [], set()
    for file in a.models:
        model, about = load_model(file, device)
        same = dict(data=None if a.test == "hub" else a.test.format(seed=about["seed"]), states=a.states, progress=False)
        found = evaluate_images(model.generate, draws=a.draws, batch=20, **same) if about["predicts"] == "images" else evaluate(model, **same)
        save(found, file.with_suffix(".json"), **about)
        results.append(found)
        kinds.add((about["predicts"], about["inputs"]))
        print(file.stem, *(f"  after {steps * 0.5:g} s: {effect}" for steps, effect in found.items()), sep="\n", flush=True)
    if len(results) > 1 and len(kinds) == 1:  # the mean only makes sense for models that differ in the seed
        print("mean over the models", *(f"  after {steps * 0.5:g} s: {effect}" for steps, effect in over_seeds(results).items()), sep="\n")


if __name__ == "__main__":
    main()
