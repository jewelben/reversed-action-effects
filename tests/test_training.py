"""Both trainers and the evaluation run on a few small random images. No result is checked, since two steps teach a model nothing."""
import functools
import sys

import numpy as np
import pytest
import torch

import drives
import evaluate
import train_images
import train_latents

RNG = np.random.default_rng(0)


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for trainer in (train_latents, train_images):
        monkeypatch.setattr(trainer, "batches", functools.partial(drives.batches, batch=4))


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """Training data with 12 transitions, and 6 test states with 3 actions."""
    folder, image = tmp_path_factory.mktemp("data"), lambda *shape: RNG.integers(0, 256, (*shape, 32, 512), np.uint8)
    before = np.arange(12)[:, None] + np.arange(3)
    drives.save(folder / "train", image(16), before=before, after=before[:, -1] + 1, actions=RNG.normal(0, 1, (12, 3, 2)).astype(np.float32), drive=np.zeros(12, int))
    (folder / "test").mkdir()
    np.savez(folder / "test/test.npz", images=image(6, 3), later_images=image(6, 3, 2), past_actions=RNG.normal(0, 1, (6, 2, 2)), actions=RNG.normal(0, 1, (6, 3, 5, 2)),
             gap=RNG.uniform(20, 60, (6, 3, 2)), drive=np.arange(6), reader_images=image(40), reader_gap=RNG.uniform(20, 60, 40), reader_drive=np.arange(40) // 4, steps=np.array([1, 5]))
    return folder


def run(program, monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", [program.__name__, *map(str, arguments)])
    program.main()


def test_models_that_predict_latents(files, monkeypatch, capsys):
    run(train_latents, monkeypatch, "--data", files / "train", "--steps", 2, "--out", files / "one.pt")
    for inputs in ("frames", "both"):
        run(train_latents, monkeypatch, "--data", files / "train", "--inputs", inputs, "--encoder", files / "one.pt", "--steps", 2, "--out", files / f"{inputs}.pt")
    one, frames, both = (torch.load(files / f"{n}.pt", weights_only=True)["model"] for n in ("one", "frames", "both"))
    for name, weights in one.items():
        same = torch.equal(weights, frames[name]) and torch.equal(weights, both[name])
        assert same or not name.startswith(("encoder.", "projector.")), f"{name} of the encoder must not change"
    assert any(not torch.equal(frames[n], both[n]) for n in both)
    run(evaluate, monkeypatch, files / "one.pt", files / "both.pt", "--test", files / "test", "--states", 6)
    assert capsys.readouterr().out.count("AER") == 4


def test_a_model_without_the_previous_actions_ignores_them(files, monkeypatch):
    run(train_latents, monkeypatch, "--data", files / "train", "--steps", 1, "--out", files / "one.pt")
    run(train_latents, monkeypatch, "--data", files / "train", "--inputs", "frames", "--encoder", files / "one.pt", "--steps", 1, "--out", files / "frames.pt")
    model, _ = evaluate.load_model(evaluate.read(str(files / "frames.pt"))[0], "cpu")
    images, past, actions = RNG.integers(0, 256, (3, 32, 512), np.uint8), RNG.normal(0, 1, (2, 2)), RNG.normal(0, 1, (3, 5, 2))
    np.testing.assert_allclose(model.imagine(images, past, actions), model.imagine(images, past + 1, actions), rtol=1e-6)
    assert np.abs(model.imagine(images, past, actions) - model.imagine(images, past, actions + 1)).max() > 0


def test_models_that_generate_images(files, monkeypatch):
    run(train_images, monkeypatch, "--data", files / "train", "--inputs", "both", "--steps", 2, "--out", files / "image.pt")
    with pytest.raises(ValueError, match="No car ahead was found in the generated images"):  # after two steps, they only contain noise
        run(evaluate, monkeypatch, files / "image.pt", "--test", files / "test", "--states", 2, "--draws", 1)
