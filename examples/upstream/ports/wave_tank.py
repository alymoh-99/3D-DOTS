"""Shallow-water ripple tank — adapted from ``appleweiping/games103`` (MIT).

Upstream: https://github.com/appleweiping/games103
Copyright (c) 2026 appleweiping — MIT license, full text in
``licenses/games103-LICENSE.txt``.

The upstream repository re-implements the four labs of the GAMES103
physics-based-animation course in NumPy. This port keeps only the
``lab4_shallow_wave`` solver and renders its height field as a 3D surface.
"""

from __future__ import annotations

import numpy as np

NAME = "wave_tank"
TITLE = "Shallow-water ripple tank"
UPSTREAM = "https://github.com/appleweiping/games103"
UPSTREAM_AUTHORS = "appleweiping"
UPSTREAM_LICENSE = "MIT"
LICENSE_FILE = "licenses/games103-LICENSE.txt"
ADAPTED_NOTES = (
    "Reimplements the shallow-water solver from appleweiping/games103 "
    "(lab4_shallow_wave): the 5-point Laplacian with zero-gradient Neumann "
    "walls, the leapfrog update h_new = h + damping*(h - h_old) + alpha*lap(h), "
    "and the CFL-derived dt = 0.6*dx/c/sqrt(2) which makes alpha = 0.18 "
    "invariant at every grid resolution. Dropped: matplotlib/Pillow GIF "
    "rendering, the floating block and its two-way coupling, and the CLI. "
    "Deviations: the height field is rendered directly as a 3D surface "
    "(z = h) instead of a colormapped 2D image, `resolution` scales the grid "
    "density, the initial condition is a deterministic set of drops instead of "
    "an interactive click, and the grid is capped so a 5.4x call stays under "
    "the vertex budget."
)
FRAME_COUNT = 96
FPS = 30.0

TANK_SIZE = 2.0
WAVE_SPEED = 1.0
DAMPING = 0.9995
CFL = 0.6 / np.sqrt(2.0)  # -> alpha = CFL**2 = 0.18
HEIGHT_SCALE = 0.16
DROPS = ((-0.45, -0.3, 0.9), (0.5, 0.15, -0.6), (0.1, 0.55, 0.45))
MAX_GRID = 340

_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _grid_size(resolution: float) -> int:
    scaled = 120.0 * max(0.05, float(resolution)) ** 0.6
    return int(min(MAX_GRID, max(24, round(scaled))))


def _initial_height(n: int, size: float) -> np.ndarray:
    axis = np.linspace(-size / 2, size / 2, n)
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    height = np.zeros((n, n), dtype=np.float64)
    for cx, cy, amplitude in DROPS:
        height += amplitude * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 0.02)
    return height


def _laplacian(height: np.ndarray) -> np.ndarray:
    padded = np.pad(height, 1, mode="edge")
    return (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * height
    )


def _simulate(n: int, frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (heights[frames], xy[n, n, 2]) for one grid size."""

    dx = TANK_SIZE / (n - 1)
    dt = CFL * dx / WAVE_SPEED
    alpha = (WAVE_SPEED * dt / dx) ** 2  # == 0.18 by construction
    steps = max(1, int(round((1.0 / FPS) / dt)))
    height = _initial_height(n, TANK_SIZE)
    previous = height.copy()
    out = np.empty((frames, n, n), dtype=np.float32)
    for frame in range(frames):
        out[frame] = height
        for _ in range(steps):
            lap = _laplacian(height)
            new_height = height + DAMPING * (height - previous) + alpha * lap
            previous = height
            height = new_height
    axis = np.linspace(-TANK_SIZE / 2, TANK_SIZE / 2, n)
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    return out, np.stack((xx, yy), axis=-1)


def _cache_key(resolution: float) -> int:
    return _grid_size(resolution)


def warm(resolution: float = 1.0) -> None:
    n = _cache_key(resolution)
    if n not in _CACHE:
        _CACHE[n] = _simulate(n, FRAME_COUNT)


def model_fn(resolution: float, t: float) -> dict:
    n = _cache_key(resolution)
    if n not in _CACHE:
        _CACHE[n] = _simulate(n, FRAME_COUNT)
    heights, xy = _CACHE[n]
    frame_index = int(round(float(t) * FPS))
    frame_index = max(0, min(FRAME_COUNT - 1, frame_index))
    height = heights[frame_index]

    points = np.empty((n * n, 3), dtype=np.float64)
    points[:, 0] = xy[:, :, 0].reshape(-1)
    points[:, 1] = xy[:, :, 1].reshape(-1)
    points[:, 2] = height.reshape(-1) * HEIGHT_SCALE

    ids = np.arange(n * n, dtype=np.int64).reshape(n, n)
    horizontal = np.stack((ids[:, :-1].reshape(-1), ids[:, 1:].reshape(-1)), axis=1)
    vertical = np.stack((ids[:-1, :].reshape(-1), ids[1:, :].reshape(-1)), axis=1)
    edges = np.concatenate((horizontal, vertical), axis=0).astype(np.int64)

    # Bands by initial height phase give the tank a readable radial structure.
    band = (np.hypot(xy[:, :, 0], xy[:, :, 1]) * 3.2).astype(np.int64)
    part_ids = band.reshape(-1) % 6
    scalars = np.clip(0.5 + height.reshape(-1) * 2.0, 0.0, 1.0)
    return {
        "points": points,
        "edges": edges,
        "part_ids": part_ids,
        "scalars": scalars,
    }
