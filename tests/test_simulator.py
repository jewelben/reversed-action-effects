"""Simulator, images, training drives and test states."""
from functools import partial

import numpy as np
import pytest

import simulate
from render import render
from simulator import DitherSpec
from simulator.episodes import run_continuous


def test_fast_road_drives_like_highway_env():
    fast, slow = (run_continuous(1, DitherSpec(1.0), env_config={"duration": 5, "fast_road": f})["states"] for f in (True, False))
    np.testing.assert_allclose(fast, slow, rtol=0, atol=1e-4)


def test_image():
    lines = (-2, 2, 6, 10, 14)
    car, ahead = np.array([[0, 100, 4, 0, 25, 5, 2, 1], [1, 130, 4, 0, 25, 5, 2, 1]], float)
    image = render(np.stack([car, ahead]), lines, (1, 2, 3))
    assert image.shape == (32, 512) and image.dtype == np.uint8
    assert np.array_equal(image, render(np.stack([car, ahead]), lines, (1, 2, 3)))
    assert not np.array_equal(image, render(np.stack([car, ahead]), lines, (1, 2, 4)))
    row = image[12]  # through the middle of both cars
    # Each car is 5 m long, so 30 pixels. The car itself is centered at pixel 102.4 and the car ahead 30 m further
    for pixels, center in ((np.flatnonzero(row > 235), 102.4), (150 + np.flatnonzero(row[150:] > 195), 282.4)):
        assert np.array_equal(pixels, np.arange(pixels[0], pixels[-1] + 1))
        assert abs(pixels[0] - (center - 15)) <= 1 and abs(pixels[-1] + 1 - (center + 15)) <= 1


def test_training_drives(monkeypatch):
    for name in ("run_continuous", "run_burst"):
        monkeypatch.setattr(simulate, name, partial(getattr(simulate, name), env_config={"duration": 10}))
    expert, noise, burst = (simulate.training_drive((1, 0, data, s)) for data, s in (("expert", 0.0), ("noise", 0.86), ("burst", 0.86)))
    for images, before, after, actions in (expert, noise, burst):
        assert images.shape[1:] == (32, 512) and actions.shape[1:] == (3, 2)
        assert (np.diff(before) == 1).all() and after.max() < len(images)
    n = len(expert[0])
    assert np.array_equal(burst[0][:n], expert[0]), "a burst must not change the drive itself"
    assert np.array_equal(burst[3][:len(expert[3]), :2], expert[3][:, :2]), "the previous actions of a burst are those of the expert"
    assert (expert[2] == expert[1][:, -1] + 1).all() and (burst[2] >= n - 1).all()
    assert not np.array_equal(noise[0][:10], expert[0][:10])


def test_true_effect(monkeypatch):
    monkeypatch.setattr(simulate, "CHANGES", np.array([(0, 0), (-1, 0), (1, 0)]))
    state = simulate.test_state((1, 900_133, 3))
    assert state["images"].shape == (3, 32, 512) and state["later_images"].shape == (3, 3, 32, 512)
    change = state["gap"][1:] - state["gap"][0]
    # Braking 1 m/s^2 harder for n steps of 0.02 s opens the gap by n (n - 1) / 2 * 0.02^2 m, since the car ahead does not react
    np.testing.assert_allclose(change[:, 0], [0.12, -0.12], atol=1e-3)
    np.testing.assert_allclose(change[:, 1], [3.1, -3.1], atol=1e-3)


@pytest.mark.parametrize("name, value", [("0.11", 0.107), ("0.43", 0.428), ("0.86", 0.855), ("2.14", 2.138)])
def test_noise_levels(name, value):
    draws = np.array([DitherSpec(simulate.LEVELS[name]).draw(np.random.default_rng(k)) for k in range(4000)])
    assert draws[:, 0].std() == pytest.approx(value, rel=0.05)
