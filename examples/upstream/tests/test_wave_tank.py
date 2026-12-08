from __future__ import annotations

import time

import numpy as np
import pytest

from ports import wave_tank


def _payload(resolution: float = 1.0, t: float = 0.0) -> dict:
    wave_tank.warm(resolution)
    return wave_tank.model_fn(resolution, t)


def test_geometry_contract() -> None:
    payload = _payload()
    points = payload["points"]
    edges = payload["edges"]
    parts = payload["part_ids"]
    assert points.ndim == 2 and points.shape[1] == 3
    assert np.isfinite(points).all()
    assert edges.ndim == 2 and edges.shape[1] == 2
    assert edges.min() >= 0
    assert edges.max() < len(points)
    assert not np.any(edges[:, 0] == edges[:, 1])
    assert len(np.unique(np.sort(edges, axis=1), axis=0)) == len(edges)
    assert len(parts) == len(points)
    assert parts.min() >= 0


def test_determinism() -> None:
    first = wave_tank.model_fn(1.0, 0.7)
    second = wave_tank.model_fn(1.0, 0.7)
    for key in ("points", "edges", "part_ids"):
        assert np.array_equal(np.asarray(first[key]), np.asarray(second[key]))


def test_ripples_animate_the_surface() -> None:
    start = np.asarray(wave_tank.model_fn(1.0, 0.0)["points"])
    later = np.asarray(wave_tank.model_fn(1.0, 1.2)["points"])
    assert start.shape == later.shape
    assert not np.allclose(start, later)
    # Only the height axis may move: the tank footprint is static.
    assert np.allclose(start[:, :2], later[:, :2])


def test_cfl_makes_alpha_resolution_invariant() -> None:
    # Upstream derives dt from dx so that (c*dt/dx) ** 2 is constant; that is
    # what lets the same solver run at any grid size without re-tuning.
    alpha = (wave_tank.WAVE_SPEED * wave_tank.CFL) ** 2
    assert alpha == pytest.approx(0.18, abs=1e-9)
    assert wave_tank._grid_size(1.0) < wave_tank._grid_size(2.0)


def test_wave_energy_spreads_away_from_the_drops() -> None:
    wave_tank.warm(1.0)
    n = wave_tank._grid_size(1.0)
    heights = wave_tank._CACHE[n][0]
    assert heights.shape[0] == wave_tank.FRAME_COUNT
    early = np.abs(heights[0])
    late = np.abs(heights[-1])
    # A corner is far from every drop: calm at t=0, disturbed later on.
    corner = (slice(0, 6), slice(0, 6))
    assert early[corner].max() < 1e-3
    assert late[corner].max() > early[corner].max()
    assert np.isfinite(heights).all()


def test_heights_stay_bounded() -> None:
    wave_tank.warm(1.0)
    n = wave_tank._grid_size(1.0)
    heights = wave_tank._CACHE[n][0]
    peak = float(np.max(np.abs(heights)))
    initial = max(abs(amplitude) for _x, _y, amplitude in wave_tank.DROPS)
    # A stable leapfrog must not gain energy: the peak cannot amplify.
    assert peak < initial * 1.05


def test_counts_scale_and_respect_caps() -> None:
    small = _payload(1.0)
    large = _payload(2.0)
    assert len(large["points"]) > len(small["points"])
    assert len(large["edges"]) > len(small["edges"])
    extreme = wave_tank.model_fn(5.4, 0.0)
    assert len(extreme["points"]) <= 120_000
    assert len(extreme["edges"]) <= 240_000


def test_warm_calls_are_cheap() -> None:
    wave_tank.warm(1.0)
    samples = []
    for _ in range(5):
        started = time.perf_counter()
        wave_tank.model_fn(1.0, 2.0)
        samples.append(time.perf_counter() - started)
    assert max(samples) < 0.05
    assert min(samples) >= 0.0
