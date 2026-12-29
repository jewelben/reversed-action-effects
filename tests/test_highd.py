"""The program for highD on a small made-up recording in the same file format. The dataset itself is not needed, and nothing in here comes from it."""
import numpy as np
import pytest

pd = pytest.importorskip("pandas")

import highd  # noqa: E402

FPS, ROAD, SECONDS = 25, 420.0, 16
LENGTH, WIDTH = 4.0, 2.0


def track(number, direction, start, speed, acceleration, y, lane):
    """One vehicle in the columns of highD: x and y are the upper left corner, and x grows to the right for both directions."""
    t = np.arange(SECONDS * FPS) / FPS
    along = start + speed * t + acceleration * t ** 2 / 2
    x = along if direction == 2 else ROAD - along - LENGTH
    d = pd.DataFrame({"frame": np.arange(len(t)) + 1, "id": number, "x": x, "y": y - WIDTH / 2, "width": LENGTH, "height": WIDTH, "laneId": lane})
    sign = 1 if direction == 2 else -1
    d["xVelocity"], d["xAcceleration"] = sign * (speed + acceleration * t), sign * acceleration
    return d[(d["x"] >= 0) & (d["x"] + LENGTH <= ROAD)]


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    """Two cars in each direction. The car behind (1 and 3) starts 40 m behind the other one, drives 2 m/s faster and brakes with 0.2 m/s^2."""
    source, folder = tmp_path_factory.mktemp("source"), tmp_path_factory.mktemp("work")
    cars = [(1, 2, 60, 12, -0.2, 22.0, 5), (2, 2, 104, 10, 0, 22.0, 5), (3, 1, 60, 12, -0.2, 10.0, 2), (4, 1, 104, 10, 0, 10.0, 2)]
    pd.concat([track(*c) for c in cars]).to_csv(source / "01_tracks.csv", index=False)
    pd.DataFrame({"id": [c[0] for c in cars], "drivingDirection": [c[1] for c in cars]}).to_csv(source / "01_tracksMeta.csv", index=False)
    pd.DataFrame({"upperLaneMarkings": ["8.0;12.0;16.0"], "lowerLaneMarkings": ["20.0;24.0;28.0"]}).to_csv(source / "01_recordingMeta.csv", index=False)
    highd.convert((source, folder, 1))
    return folder


def test_both_directions_are_turned_to_drive_forward(work):
    r = highd.recording(work, 1)
    for car, other in ((1, 2), (3, 4)):
        state = r.at(26, car)  # 1 s after the first frame
        assert state[:, highd.X + 3].tolist() == pytest.approx([11.8, 10.0]) and state[:, 0].tolist() == [car, other]
        assert state[0, highd.Y] == highd.CENTER
        assert highd.car_ahead(state)[1] == pytest.approx(40 - 2 + 0.1)
        assert r.accelerations(car, 26, 4) == pytest.approx([-0.2] * 4)


def test_drives_without_noise_are_the_recorded_ones(work):
    rows = [r for r in highd.usable((work, 1)) if r[1] in (1, 3)]
    assert len(rows) == 2
    react = {"gap": 0.0, "closing": 0.0, "speed": 0.0, "free": 0.0}
    job, = highd.by_recording(rows, work=work, seed=1, noise=0.0, react=react)
    for (_, images, actions), row in zip(highd.training_drives(job), rows):
        assert len(images) == len(actions) + 1 == row[3] + 1 and images.shape[1:] == (32, 512) and actions == pytest.approx(-0.2)


def test_noise_moves_the_car_as_its_acceleration_says(work):
    r, (_, car, first, steps) = highd.recording(work, 1), next(r for r in highd.usable((work, 1)) if r[1] == 1)
    states = [r.at(first + k * highd.FRAMES, car) for k in range(4)]
    react = {"gap": 0.0, "closing": 0.0, "speed": 0.0, "free": 0.0}
    actions, new = highd.replay(states, r.accelerations(car, first, 3), r.section(car), np.array([1.0, 0.0, 0.0]), react)
    assert actions == pytest.approx([0.8, -0.2, -0.2])
    assert [n[0, highd.X] - s[0, highd.X] for n, s in zip(new, states)] == pytest.approx([0, 0.125, 0.375, 0.625])  # 1 m/s^2 for 0.5 s, then 0.5 m/s faster


def test_true_effect_of_a_changed_acceleration(work):
    r, (_, car, first, _) = highd.recording(work, 1), next(r for r in highd.usable((work, 1)) if r[1] == 1)
    job, = highd.by_recording([(1, car, first + 25, 0)], work=work, seed=1)
    state, = highd.test_states(job)
    change = state["gap"] - state["gap"][0]
    assert change[:, 0] == pytest.approx(-0.125 * highd.CHANGES) and change[:, 1] == pytest.approx(-3.125 * highd.CHANGES)
    assert state["actions"][:, 0, 0] == pytest.approx(-0.2 + highd.CHANGES) and state["images"].shape == (3, 32, 512)
