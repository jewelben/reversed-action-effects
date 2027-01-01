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
    right, none = (planning.drive_all([begin], lambda states: [planning.REFERENCES[n](*s) for s in states], 1) for n in ("true simulator", "no control"))
    crashes, distance, wrong = planning.summary(right, right)
    assert crashes == 0 and distance < 3 and not wrong > 0 and none[0]["accelerations"] == [0.0] * 8
    assert distance < planning.summary(none, right)[1]
    assert planning.gap_and_closing(begin[1][0])[0] == right[0]["gaps"][0]  # the start itself is not changed


def test_a_larger_goal_is_reached(begin, monkeypatch):
    monkeypatch.setattr(planning, "STEPS", 8)
    monkeypatch.setattr(planning, "SETTLED", 6)
    _, runs = planning.drives(("true simulator", "hub", 1, 48.0, [begin]))
    near = planning.drives(("true simulator", "hub", 1, 35.0, [begin]))[1]
    assert np.mean(runs[0]["gaps"][-2:]) > np.mean(near[0]["gaps"][-2:]) + 5


def test_gaps_that_cannot_be_measured():
    nan = np.nan
    gaps, now = np.array([[40, 38, 36, 34, 32], [12, 10, 8, nan, nan], [50, 55, 60, nan, nan]]), np.array([42.0, 14.0, 48.0])
    for some, current, wanted in zip(gaps, now, (32.0, 0.0, planning.FAR)):  # measured; the cars touch; the car ahead has left the image
        assert planning.last_gap(some[None], current).tolist() == [wanted]


def test_all_starts_of_a_seed_are_planned_together(begin, monkeypatch):
    monkeypatch.setattr(planning, "STEPS", 3)
    seen = []

    def plan(states):
        seen.append(len(states))
        return [0.5, -0.5][: len(states)]
    runs = planning.drive_all([begin, begin], plan, 1)
    assert seen == [2, 2, 2] and [r["accelerations"] for r in runs] == [[0.5] * 3, [-0.5] * 3]
    assert runs[0]["gaps"][-1] < runs[1]["gaps"][-1]
