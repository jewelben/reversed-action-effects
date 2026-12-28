"""Draws the images of the paper: the road seen from above, one gray image per moment.

An image has 512 x 32 pixels, with 6 pixels per meter along the road and 2 across it. The car itself is the brightest one and always at 20% of the
width, so its own speed cannot be seen in a single image. The sensor noise of an image depends only on its seed.
"""
import numpy as np

WIDTH, HEIGHT, FINE = 512, 32, 4  # every pixel is the mean of 4 x 4 finer ones
PX_PER_M, PY_PER_M = 6.0, 2.0
BEHIND, AHEAD = 0.2 * WIDTH / PX_PER_M, 0.8 * WIDTH / PX_PER_M  # meters of the road in the image
ROAD, LINE, TRAFFIC, EGO = 100, 128, 176, 255
LINE_WIDTH = 0.2
ELECTRONS, READOUT = 1000.0, 2.0  # at full brightness, and the standard deviation of the noise when the sensor is read


def render(state, lines, seed):
    """Image [32, 512] in uint8.

    state  [vehicles, 8]: number, x, y (m), heading (rad), speed, length, width (m), lane. The car itself is the first row
    lines  y of the lane lines in m. The road ends at the outer ones
    seed   three whole numbers for the sensor noise
    """
    x = (np.arange(WIDTH * FINE) + 0.5) / (FINE * PX_PER_M) + (state[0, 1] - BEHIND)
    y = (np.arange(HEIGHT * FINE) + 0.5) / (FINE * PY_PER_M) + ((lines[0] + lines[-1]) / 2 - HEIGHT / (2 * PY_PER_M))
    fine = np.zeros((len(y), len(x)), dtype=np.uint8)
    fine[(y >= lines[0]) & (y <= lines[-1])] = ROAD
    fine[(np.abs(y[:, None] - np.asarray(lines)) <= LINE_WIDTH / 2).any(1) & (y >= lines[0]) & (y <= lines[-1])] = LINE
    for last, car in [*((False, v) for v in state[1:]), (True, state[0])]:
        (cx, cy, heading), (length, width) = car[1:4], car[5:7]
        c, s = np.cos(heading), np.sin(heading)
        reach_x, reach_y = (abs(c) * length + abs(s) * width) / 2, (abs(s) * length + abs(c) * width) / 2
        x0, x1 = np.searchsorted(x, cx - reach_x), np.searchsorted(x, cx + reach_x, side="right")
        y0, y1 = np.searchsorted(y, cy - reach_y), np.searchsorted(y, cy + reach_y, side="right")
        dx, dy = x[x0:x1] - cx, y[y0:y1, None] - cy
        inside = (np.abs(c * dx + s * dy) <= length / 2) & (np.abs(-s * dx + c * dy) <= width / 2)
        fine[y0:y1, x0:x1][inside] = EGO if last else TRAFFIC
    light = fine.reshape(HEIGHT, FINE, WIDTH, FINE).sum((1, 3), dtype=np.uint64) / FINE ** 2
    rng = np.random.default_rng(np.random.SeedSequence([*map(int, seed), 0, 0]))
    electrons = rng.poisson(light * (ELECTRONS / 255)) + rng.normal(0, READOUT, light.shape)
    signal = np.clip(electrons / ELECTRONS, 0, 1)
    gray = np.where(signal <= 0.0031308, 12.92 * signal, 1.055 * signal ** (1 / 2.4) - 0.055)  # sRGB
    return np.floor(255 * gray + 0.5).astype(np.uint8)
