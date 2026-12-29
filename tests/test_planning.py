"""The planner on one start: with the true simulator, it brakes for a car that is too close, and reaches the target."""
import numpy as np
import pytest

import planning


@pytest.fixture(scope="module")
def begin():
    for drive in range(planning.FIRST_DRIVE, planning.FIRST_DRIVE + 40):
        found = planning.start((1, drive))
        if found:
            return drive, found
    pytest.fail("No start in 40 drives")


def test_start_is_a_car_that_closes_in(begin):
    world, step, images, actions = begin[1]
    gap, closing = planning.gap_and_closing(world)
    assert 35 <= gap <= 60 and 1.5 <= closing <= 8 and step in planning.FIRST_STEPS
    assert images.shape == (3, 32, 512) and actions.shape == (2, 2) and np.isfinite(actions).all()


def test_the_acceleration_closest_to_the_target_is_chosen():
    assert planning.best(np.linspace(27, 43, 9)) == 0 and planning.best(np.linspace(43, 27, 9)) == 0
    assert planning.best(np.linspace(35, 75, 9)) == -2 and planning.best(np.full(9, 50.0)) == 0  # the mildest one of several


def test_true_simulator_and_no_control(begin, monkeypatch):
    monkeypatch.setattr(planning, "STEPS", 8)
    monkeypatch.setattr(planning, "SETTLED", 6)
    right, none = ([planning.drive(begin[1], planning.REFERENCES[n], 1, begin[0])] for n in ("true simulator", "no control"))
    crashes, distance, wrong = planning.summary(right, right)
    assert crashes == 0 and distance < 3 and not wrong > 0 and none[0]["accelerations"] == [0.0] * 8
    assert distance < planning.summary(none, right)[1]
    assert planning.gap_and_closing(begin[1][0])[0] == right[0]["gaps"][0]  # the start itself is not changed
