"""The readers of recorded driving on small made-up recordings. The datasets are not needed, and nothing in here comes from them."""
import numpy as np
import pytest

import recorded

T = np.arange(0, 12, 0.05)
OWN, OTHER = 15 * T - 0.1 * T ** 2, 40 + 12 * T  # m: the own car closes in with 3 m/s and brakes with 0.2 m/s^2


@pytest.mark.parametrize("data", ["argoverse2", "nuscenes"])
def test_boxes(data):
    """The road turns. The car ahead drives on the same path, and a parked one stands 4 m beside it."""
    turn = lambda s: (400 * np.sin(s / 400), 400 * (1 - np.cos(s / 400)))  # noqa: E731, a circle
    poses = np.column_stack([T, *turn(OWN), OWN / 400])
    boxes = []
    for i in range(0, len(T), 10 if data == "nuscenes" else 2):
        for number, s, beside in ((1, OTHER[i], 0.0), (2, 60.0, 4.0)):
            (x, y), a, me = turn(s), s / 400, OWN[i] / 400
            dx, dy = x - np.sin(a) * beside - poses[i, 1], y + np.cos(a) * beside - poses[i, 2]
            boxes.append((T[i], number, np.cos(me) * dx + np.sin(me) * dy, -np.sin(me) * dx + np.cos(me) * dy, 4.0))
    gaps, acceleration, drive = recorded.scene_moments((data, "a drive", poses, np.array(boxes)))
    assert len(gaps) > 10 and set(drive) == {"a drive"} and acceleration == pytest.approx(-0.2, abs=1e-3)
    known = OTHER - OWN - recorded.FRONT[data] - 2
    assert np.abs(gaps[:, 2] - known[:, None]).min(0) == pytest.approx(0, abs=0.35)  # straight distance instead of that along the circle
    assert np.diff(gaps, 2, axis=1) == pytest.approx(0.2 * 0.5 ** 2, abs=0.02)  # braking opens the gap


def test_tracks(monkeypatch):
    pd = pytest.importorskip("pandas")
    t = np.arange(0, 12, 0.1)
    rows = [pd.DataFrame({"frame": np.arange(len(t)), "id": k, "s": s, "length": 5.0, "lane": 2, "ahead": ahead, "drive": "a drive"})
            for k, s, ahead in ((1, 15 * t - 0.1 * t ** 2, 2), (2, 40 + 12 * t, 0))]
    rows[0].loc[80:, "lane"] = 3  # a lane change after 8 s
    gaps, acceleration, _ = recorded.track_moments(("ngsim", pd.concat(rows)))
    time = t[np.abs(35 - 3 * t + 0.1 * t ** 2 - gaps[:, 2:3]).argmin(1)]  # when the car ahead has this gap
    assert acceleration == pytest.approx(-0.2) and time.min() >= 1 and np.isin(np.round(time * 10) % 5, 0).all()
    assert gaps == pytest.approx(np.stack([35 - 3 * (time + k) + 0.1 * (time + k) ** 2 for k in (-1, -0.5, 0, 0.5)], 1))
    assert not ((time > 7.4) & (time < 9)).any()  # no moment across the lane change


def test_moments_without_the_same_car_are_left_out():
    speed, gaps = np.full(10, 20.0), np.full((10, 4), 30.0)
    gaps[4, 0] = np.nan
    assert len(recorded.moments("a", np.arange(10) / 2, speed, gaps)[1]) == 6
    assert len(recorded.moments("a", np.arange(10) / 2, speed / 10, gaps)[1]) == 0
