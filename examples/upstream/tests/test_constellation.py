"""Tests for the Walker-constellation / live-ISL upstream port.

Run from the repository root::

    python -m pytest examples/upstream/tests/test_constellation.py -q

The port is imported as ``ports.constellation``; ``conftest.py`` puts
``examples/upstream`` on ``sys.path``.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

import ports.constellation as constellation

RESOLUTIONS = (1.0, 1.35, 2.0, 2.7, 4.0, 5.4)


def _satellite_vertices(resolution: float) -> np.ndarray:
    """Vertex indices of the current satellite positions for ``resolution``."""
    return constellation.scene_plan(resolution)["satellite_indices"]


def _isl_pairs(data: dict[str, np.ndarray], resolution: float) -> set[tuple[int, int]]:
    """ISL edges actually emitted by the model (both endpoints are satellites)."""
    plan = constellation.scene_plan(resolution)
    is_satellite = np.zeros(data["points"].shape[0], dtype=bool)
    is_satellite[plan["satellite_indices"]] = True
    edges = data["edges"]
    mask = is_satellite[edges[:, 0]] & is_satellite[edges[:, 1]]
    return {tuple(sorted(pair)) for pair in edges[mask].tolist()}


# ---------------------------------------------------------------------------
# 1. Module contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("resolution", [1.0, 2.7, 5.4])
def test_contract_shapes_and_geometry(resolution: float) -> None:
    """Arrays have the documented shape/dtype and are structurally sound."""
    plan = constellation.scene_plan(resolution)
    data = constellation.model_fn(resolution, 0.37)

    assert set(data) == {"points", "edges", "part_ids"}

    points = data["points"]
    edges = data["edges"]
    part_ids = data["part_ids"]

    assert points.ndim == 2 and points.shape[1] == 3
    assert points.dtype == np.float64
    assert points.shape[0] == plan["n_points"]
    assert np.isfinite(points).all()

    assert edges.ndim == 2 and edges.shape[1] == 2
    assert edges.dtype == np.int64
    assert edges.shape[0] > 0
    assert edges.min() >= 0
    assert edges.max() < points.shape[0]
    assert (edges[:, 0] != edges[:, 1]).all(), "self loop found"

    # No duplicated undirected edge: the model must not draw the same segment
    # twice (concentric rings use distinct vertices, so this is a real check).
    undirected = np.sort(edges, axis=1)
    assert np.unique(undirected, axis=0).shape[0] == edges.shape[0]

    assert part_ids.shape == (points.shape[0],)
    assert part_ids.dtype == np.int64
    assert part_ids.min() == 0
    assert part_ids.max() == plan["planes"]

    # Satellite vertices: in orbit around the Earth, inside their shell, and
    # assigned to the part of their own orbital plane.
    satellite_indices = plan["satellite_indices"]
    assert satellite_indices.shape == (plan["n_satellites"],)
    radius = np.linalg.norm(points[satellite_indices], axis=1)
    assert np.all(radius > constellation.R_E)
    assert np.all(radius < constellation.R_E + 2000.0)
    expected_parts = np.repeat(
        np.arange(1, plan["planes"] + 1), plan["sats_per_plane"]
    )
    np.testing.assert_array_equal(part_ids[satellite_indices], expected_parts)


# ---------------------------------------------------------------------------
# 2. Determinism
# ---------------------------------------------------------------------------


def test_determinism() -> None:
    """Identical arguments give bit-identical arrays (no hidden randomness)."""
    first = constellation.model_fn(1.35, 0.37)
    second = constellation.model_fn(1.35, 0.37)
    for key in ("points", "edges", "part_ids"):
        np.testing.assert_array_equal(first[key], second[key])


# ---------------------------------------------------------------------------
# 3. Animation moves the geometry
# ---------------------------------------------------------------------------


def test_geometry_changes_with_time() -> None:
    """One unit of scene time really moves the constellation."""
    plan = constellation.scene_plan(1.0)
    start = constellation.model_fn(1.0, 0.0)["points"]
    end = constellation.model_fn(1.0, 1.0)["points"]

    assert not np.array_equal(start, end)

    satellite_indices = plan["satellite_indices"]
    displacement = np.linalg.norm(
        end[satellite_indices] - start[satellite_indices], axis=1
    )
    assert displacement.max() > 100.0, "satellites barely moved"
    assert np.isfinite(displacement).all()


# ---------------------------------------------------------------------------
# 4. Live inter-satellite-link topology
# ---------------------------------------------------------------------------


def test_isl_topology_changes() -> None:
    """The ISL edge set is recomputed each frame and genuinely changes.

    At the 5350 km range the link count itself moves (roughly 176 -> 162
    between the two times checked here) and most of the individual links are
    different: the inclined Walker planes change their mutual distances as the
    satellites travel along their orbits.  This is the property the port exists
    to demonstrate.
    """
    plan = constellation.scene_plan(1.0)
    satellite_indices = plan["satellite_indices"]

    topologies: dict[float, set[tuple[int, int]]] = {}
    for t in (0.0, 0.5):
        data = constellation.model_fn(1.0, t)
        emitted = _isl_pairs(data, 1.0)

        # Independently re-derive the range-limited pairs from the returned
        # positions, using the same squared-distance comparison as the model.
        positions = data["points"][satellite_indices]
        offsets = positions[:, None, :] - positions[None, :, :]
        distance_squared = np.einsum("ijk,ijk->ij", offsets, offsets)
        close = np.triu(distance_squared <= constellation.ISL_MAX_KM**2, k=1)
        i_index, j_index = np.nonzero(close)
        expected = {
            tuple(sorted((int(satellite_indices[i]), int(satellite_indices[j]))))
            for i, j in zip(i_index, j_index)
        }
        assert emitted == expected
        topologies[t] = emitted

    assert len(topologies[0.0]) > 50, "ISL graph is not interesting"
    assert topologies[0.0] != topologies[0.5], "ISL topology is static"
    assert len(topologies[0.0] ^ topologies[0.5]) >= 5


# ---------------------------------------------------------------------------
# 5. Resolution scaling and caps
# ---------------------------------------------------------------------------


def test_resolution_scaling_and_caps() -> None:
    """Counts grow with resolution and stay inside the documented caps."""
    point_counts: list[int] = []
    edge_counts: list[int] = []

    for resolution in RESOLUTIONS:
        data = constellation.model_fn(resolution, 0.37)
        point_counts.append(data["points"].shape[0])
        edge_counts.append(data["edges"].shape[0])

        plan = constellation.scene_plan(resolution)
        assert data["points"].shape[0] == plan["n_points"]

    assert all(
        later > earlier for earlier, later in zip(point_counts, point_counts[1:])
    ), point_counts
    assert all(
        later >= earlier for earlier, later in zip(edge_counts, edge_counts[1:])
    ), edge_counts

    # Plan counts are monotonic as well.
    plans = [constellation.scene_plan(res) for res in RESOLUTIONS]
    for key in ("planes", "sats_per_plane", "ring_samples"):
        values = [plan[key] for plan in plans]
        assert all(later >= earlier for earlier, later in zip(values, values[1:]))

    # Hard caps at the maximum tested resolution.
    max_points = constellation.model_fn(5.4, 0.0)["points"].shape[0]
    max_edges = constellation.model_fn(5.4, 0.0)["edges"].shape[0]
    assert max_points <= 120_000
    assert max_edges <= 240_000


# ---------------------------------------------------------------------------
# 6. J2 secular rates and Kepler solver
# ---------------------------------------------------------------------------


def test_j2_secular_node_regression() -> None:
    """J2 regresses the node of a prograde orbit and is affine in time."""
    a = constellation.R_E + constellation.ALTITUDE_KM
    ecc = 0.0015
    inc = np.radians(53.0)

    raan_dot, argp_dot, mean_anomaly_dot = constellation.j2_rates(a, ecc, inc)
    assert raan_dot < 0.0, "prograde node must regress under J2"
    assert argp_dot > 0.0
    assert mean_anomaly_dot > constellation.mean_motion(a)

    # Compare with the upstream pkepler/Vallado expression.
    n = constellation.mean_motion(a)
    p = a * (1.0 - ecc**2)
    k = 3.0 * n * constellation.R_E**2 * constellation.J2 / (4.0 * p**2)
    assert raan_dot == pytest.approx(-2.0 * k * np.cos(inc), rel=1e-14)
    assert argp_dot == pytest.approx(k * (4.0 - 5.0 * np.sin(inc) ** 2), rel=1e-14)

    # Propagating over one scene span decreases the node.
    raan0 = 0.4
    raan_t0, _, _ = constellation.propagate_j2(a, ecc, inc, raan0, 0.0, 0.0, 0.0)
    raan_t1, _, _ = constellation.propagate_j2(
        a, ecc, inc, raan0, 0.0, 0.0, constellation.TIME_SPAN_S
    )
    assert raan_t1 < raan_t0
    assert raan_t1 == pytest.approx(raan0 + raan_dot * constellation.TIME_SPAN_S)

    # The Newton solver must satisfy Kepler's equation directly.
    mean_anomalies = np.array([-2.0, 0.3, 5.9])
    eccentric_anomalies = constellation.M_to_E(mean_anomalies, ecc)
    np.testing.assert_allclose(
        eccentric_anomalies - ecc * np.sin(eccentric_anomalies),
        mean_anomalies,
        rtol=0.0,
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# 7. Part bookkeeping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("resolution", [1.0, 2.0, 4.0, 5.4])
def test_part_count_and_assignment(resolution: float) -> None:
    """Earth is part 0 and each orbital plane owns exactly one part."""
    plan = constellation.scene_plan(resolution)
    part_ids = constellation.model_fn(resolution, 0.2)["part_ids"]
    present = np.unique(part_ids)

    assert 3 <= present.size <= 20
    np.testing.assert_array_equal(present, np.arange(plan["planes"] + 1))

    vertices_per_plane = plan["sats_per_plane"] * (
        1 + plan["ring_samples"] + constellation.TRAIL_SEGMENTS
    )
    for plane in range(1, plan["planes"] + 1):
        assert np.count_nonzero(part_ids == plane) == vertices_per_plane
    assert np.count_nonzero(part_ids == 0) == plan["base_vertices"]


# ---------------------------------------------------------------------------
# 8. Performance guard
# ---------------------------------------------------------------------------


def test_performance_guard() -> None:
    """Warm frames are far inside the interaction budget."""
    for resolution, limit_seconds in ((1.0, 0.5), (5.4, 0.4)):
        constellation.model_fn(resolution, 0.0)
        constellation.model_fn(resolution, 0.1)
        for _ in range(3):
            start = time.perf_counter()
            constellation.model_fn(resolution, 0.2)
            elapsed = time.perf_counter() - start
            assert elapsed < limit_seconds, (
                f"model_fn({resolution}, ...) took {elapsed * 1000:.1f} ms"
            )
