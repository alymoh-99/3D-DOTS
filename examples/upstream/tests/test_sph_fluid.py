"""Tests for the adapted SPH dam-break port (``ports/sph_fluid.py``).

Run from the repository root::

    python -m pytest examples/upstream/tests/test_sph_fluid.py -q

The trajectory is built once for a single low-resolution bucket (0.75) in a
module-scoped fixture and reused; every other check uses the cheap lattice
helpers so the suite stays fast.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from ports import sph_fluid

#: Low resolution bucket used by the fixture (fast to build, still animated).
TEST_RESOLUTION = 0.75


@pytest.fixture(scope="module")
def bucket() -> dict:
    """Build and cache the test-resolution trajectory once per module."""
    sph_fluid.warm(TEST_RESOLUTION)
    return {
        "first": sph_fluid.model_fn(TEST_RESOLUTION, 0.0),
        "middle": sph_fluid.model_fn(TEST_RESOLUTION, 1.0),
        "last": sph_fluid.model_fn(TEST_RESOLUTION, (sph_fluid.FRAME_COUNT - 1) / sph_fluid.FPS),
    }


def test_contract_shapes_and_bounds(bucket: dict) -> None:
    """Arrays are finite, edges are in range, no self-loops, parts match N."""
    state = bucket["first"]
    points = state["points"]
    edges = state["edges"]
    part_ids = state["part_ids"]
    scalars = state["scalars"]

    assert points.ndim == 2 and points.shape[1] == 3
    assert points.dtype == np.float64
    assert np.isfinite(points).all()

    n = points.shape[0]
    assert n == sph_fluid.particle_count(TEST_RESOLUTION)
    assert edges.ndim == 2 and edges.shape[1] == 2
    assert edges.dtype == np.int64
    assert edges.shape[0] > 0
    assert edges.min() >= 0 and edges.max() < n
    assert not np.any(edges[:, 0] == edges[:, 1])

    assert part_ids.shape == (n,)
    assert part_ids.dtype == np.int64
    assert int(part_ids.min()) >= 0
    assert int(part_ids.max()) < sph_fluid.PART_COUNT
    assert scalars.shape == (n,)
    assert np.isfinite(scalars).all()


def test_determinism(bucket: dict) -> None:
    """Identical (resolution, t) requests return identical arrays."""
    reference = bucket["first"]
    again = sph_fluid.model_fn(TEST_RESOLUTION, 0.0)

    assert np.array_equal(reference["points"], again["points"])
    assert np.array_equal(reference["edges"], again["edges"])
    assert np.array_equal(reference["part_ids"], again["part_ids"])
    assert np.array_equal(reference["scalars"], again["scalars"])


def test_animation_changes_geometry(bucket: dict) -> None:
    """Positions evolve between the first frame and one second in."""
    start = bucket["first"]["points"]
    later = bucket["middle"]["points"]

    assert start.shape == later.shape
    assert not np.array_equal(start, later)
    displacement = np.linalg.norm(later - start, axis=1)
    assert displacement.max() > 0.05 * sph_fluid._spacing(TEST_RESOLUTION)


def test_physical_sanity(bucket: dict) -> None:
    """Gravity lowers the mean height and nothing escapes the tank."""
    start = bucket["first"]["points"]
    end = bucket["last"]["points"]

    assert end[:, 1].mean() < start[:, 1].mean()

    tolerance = 2.0 * sph_fluid._spacing(TEST_RESOLUTION)
    assert end[:, 0].min() >= sph_fluid.TANK_MIN[0] - tolerance
    assert end[:, 0].max() <= sph_fluid.TANK_MAX[0] + tolerance
    assert end[:, 1].min() >= sph_fluid.TANK_MIN[1] - tolerance
    assert end[:, 1].max() <= sph_fluid.TANK_MAX[1] + tolerance
    assert end[:, 2].min() >= sph_fluid.TANK_MIN[2] - tolerance
    assert end[:, 2].max() <= sph_fluid.TANK_MAX[2] + tolerance


def test_edge_graph_sanity(bucket: dict) -> None:
    """Edges are unique and shorter than the neighbour cutoff."""
    for state in (bucket["first"], bucket["last"]):
        points = state["points"]
        edges = state["edges"]
        dx = sph_fluid._spacing(TEST_RESOLUTION)

        code = edges[:, 0] * points.shape[0] + edges[:, 1]
        assert np.unique(code).size == code.size, "duplicate edges"

        lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
        cutoff = sph_fluid.EDGE_RADIUS_FACTOR * dx
        assert lengths.max() <= cutoff * (1.0 + 1e-6)


def test_resolution_scaling_and_caps() -> None:
    """Particle/edge counts grow with resolution and stay inside the caps."""
    base = sph_fluid.particle_count(1.0)
    higher = sph_fluid.particle_count(2.0)
    biggest = sph_fluid.particle_count(5.4)

    assert sph_fluid.particle_count(0.5) < base
    assert higher > base
    assert biggest >= higher
    assert 1200 <= base <= 2000
    assert biggest <= sph_fluid.MAX_PARTICLES
    assert sph_fluid.edge_count_estimate(5.4) <= sph_fluid.MAX_EDGES


def test_warm_then_lookup_is_fast(bucket: dict) -> None:
    """After warm(), repeated model_fn lookups are well under 0.1 s."""
    sph_fluid.warm(TEST_RESOLUTION)

    timings = []
    for t in (0.0, 0.5, 1.0, 1.5, 2.0):
        started = time.perf_counter()
        sph_fluid.model_fn(TEST_RESOLUTION, t)
        timings.append(time.perf_counter() - started)

    assert max(timings) < 0.1
