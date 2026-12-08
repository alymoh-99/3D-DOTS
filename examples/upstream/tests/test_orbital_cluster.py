"""Tests for the orbitSim3D-derived orbital cluster port.

Run from the repository root::

    python -m pytest examples/upstream/tests/test_orbital_cluster.py -q

The module under test is ``examples/upstream/ports/orbital_cluster.py``, a
NumPy-only reduction of arda-guler/orbitSim3D (MIT, Copyright (c) 2021
arda-guler).  Every test here uses only NumPy, the standard library and the port
itself.
"""

from __future__ import annotations

import importlib
import math
import time

import numpy as np
import pytest

from ports import orbital_cluster as oc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sorted_edge_keys(edges: np.ndarray) -> np.ndarray:
    """Canonical (low, high) edge keys so reversed duplicates collapse."""

    return np.sort(np.asarray(edges, dtype=np.int64), axis=1)


def _largest_component(node_count: int, edges: np.ndarray) -> np.ndarray:
    """Indices of the largest connected component of the edge graph."""

    parent = np.arange(node_count, dtype=np.int64)

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = int(parent[node])
        return node

    for left, right in np.asarray(edges, dtype=np.int64):
        left_root = find(int(left))
        right_root = find(int(right))
        if left_root != right_root:
            parent[left_root] = right_root

    labels = np.array([find(index) for index in range(node_count)], dtype=np.int64)
    values, counts = np.unique(labels, return_counts=True)
    return np.flatnonzero(labels == values[int(counts.argmax())])


def _points_for_largest_star_part(model: dict[str, np.ndarray]) -> np.ndarray:
    """Points of the part that owns the most vertices (a Kepler ring here)."""

    part_ids = model["part_ids"]
    values, counts = np.unique(part_ids, return_counts=True)
    dominant = values[int(counts.argmax())]
    return model["points"][part_ids == dominant]


def _extent(points: np.ndarray) -> float:
    return float(np.linalg.norm(points, axis=1).max())


# ---------------------------------------------------------------------------
# 1. Contract: shapes, dtypes, finiteness, index bounds
# ---------------------------------------------------------------------------


def test_contract_shapes_dtypes_and_bounds() -> None:
    model = oc.model_fn(1.0, 0.0)
    points = model["points"]
    edges = model["edges"]
    part_ids = model["part_ids"]
    scalars = model["scalars"]

    assert points.ndim == 2 and points.shape[1] == 3
    assert points.dtype == np.float64
    assert np.isfinite(points).all()

    assert edges.ndim == 2 and edges.shape[1] == 2
    assert edges.dtype == np.int64
    assert edges.min() >= 0
    assert edges.max() < len(points)

    # no self-loops and no duplicated (unordered) edge pairs
    assert not (edges[:, 0] == edges[:, 1]).any()
    keys = _sorted_edge_keys(edges)
    assert len(np.unique(keys, axis=0)) == len(keys)

    assert part_ids.shape == (len(points),)
    assert part_ids.dtype == np.int64
    assert (part_ids >= 0).all()
    assert scalars.shape == (len(points),)
    assert np.isfinite(scalars).all()
    assert (scalars >= 0.0).all() and (scalars <= 1.0).all()

    # the advertised 1x budget
    assert 3000 <= len(points) <= 6000
    assert 3000 <= len(edges) <= 6000

    # contract metadata
    assert oc.NAME == "orbital_cluster"
    assert oc.TITLE == "N-body cluster with Kepler rings"
    assert oc.UPSTREAM == "https://github.com/arda-guler/orbitSim3D"
    assert oc.UPSTREAM_AUTHORS == "arda-guler"
    assert oc.UPSTREAM_LICENSE == "MIT"
    assert oc.LICENSE_FILE == "licenses/orbitsim3d-LICENSE.txt"
    assert oc.FRAME_COUNT == 96
    assert oc.FPS == 30.0
    assert isinstance(oc.FRAME_COUNT, int)
    assert isinstance(oc.FPS, float)

    # odd resolutions must work too
    for resolution in (0.5, 1.35, 2.7):
        odd = oc.model_fn(resolution, 0.37)
        assert np.isfinite(odd["points"]).all()
        assert odd["edges"].max() < len(odd["points"])

    with pytest.raises(ValueError):
        oc.model_fn(0.0, 0.0)
    with pytest.raises(ValueError):
        oc.model_fn(1.0, float("nan"))


# ---------------------------------------------------------------------------
# 2. Determinism (same call, and independent of cache warm-up order)
# ---------------------------------------------------------------------------


def test_output_is_deterministic() -> None:
    first = oc.model_fn(1.35, 0.5)
    second = oc.model_fn(1.35, 0.5)
    for key in ("points", "edges", "part_ids", "scalars"):
        assert np.array_equal(first[key], second[key]), f"{key} is not bit-identical"

    # A cold cache asked for a late time must equal a cache warmed from t=0.
    late = 2.9
    importlib.reload(oc)
    cold_late = oc.model_fn(1.0, late)
    importlib.reload(oc)
    oc.model_fn(1.0, 0.0)
    warm_late = oc.model_fn(1.0, late)
    assert np.array_equal(cold_late["points"], warm_late["points"])
    assert np.array_equal(cold_late["edges"], warm_late["edges"])
    assert np.array_equal(cold_late["part_ids"], warm_late["part_ids"])


# ---------------------------------------------------------------------------
# 3. Animation: geometry moves, and moves smoothly
# ---------------------------------------------------------------------------


def test_animation_moves_geometry_smoothly() -> None:
    at_zero = oc.model_fn(1.0, 0.0)
    at_one = oc.model_fn(1.0, 1.0)

    ring_zero = _points_for_largest_star_part(at_zero)
    ring_one = _points_for_largest_star_part(at_one)
    assert ring_zero.shape == ring_one.shape
    assert not np.allclose(ring_zero, ring_one), "ring geometry did not animate"

    # Consecutive frames have identical topology (trails saturated by t=1) and
    # move by a small fraction of the scene extent -- smooth, not stroboscopic.
    frame_a = oc.model_fn(1.0, 1.0)
    frame_b = oc.model_fn(1.0, 1.0 + 1.0 / oc.FPS)
    assert frame_a["points"].shape == frame_b["points"].shape
    step = np.abs(frame_a["points"] - frame_b["points"]).max()
    scene_extent = _extent(frame_a["points"])
    assert step > 0.0
    assert step < 0.25 * scene_extent, "one frame moved a quarter of the scene"

    # Rings visibly breathe: the orbital plane normal changes over the window.
    def plane_normal(model: dict[str, np.ndarray]) -> np.ndarray:
        ring = _points_for_largest_star_part(model)
        _, _, vh = np.linalg.svd(ring - ring.mean(axis=0), full_matrices=False)
        return vh[2]

    normal_a = plane_normal(oc.model_fn(1.0, 0.0))
    normal_b = plane_normal(oc.model_fn(1.0, 2.0))
    assert abs(float(np.dot(normal_a, normal_b))) < 0.9999


# ---------------------------------------------------------------------------
# 4. Resolution scaling and budget caps
# ---------------------------------------------------------------------------


def test_resolution_scaling_and_budget_caps() -> None:
    def counts(resolution: float) -> tuple[int, int]:
        model = oc.model_fn(resolution, 0.5)
        return len(model["points"]), len(model["edges"])

    n1, m1 = counts(1.0)
    n2, m2 = counts(2.0)
    n4, m4 = counts(4.0)
    assert n2 > n1 and m2 > m1
    assert n4 > n2 and m4 > m2

    # documented 4x band
    assert 12000 <= n4 <= 25000
    assert 12000 <= m4 <= 25000

    n54, m54 = counts(5.4)
    assert n54 <= 120_000
    assert m54 <= 240_000
    assert n54 > n4

    assert oc.ring_sample_count(1.0) == 600
    assert oc.ring_sample_count(4.0) == 2400
    assert oc.ring_sample_count(0.001) == oc.RING_MIN_SAMPLES
    assert oc.ring_sample_count(1e6) == oc.RING_MAX_SAMPLES
    assert oc.spoke_sample_count(1.0) < oc.spoke_sample_count(4.0)


# ---------------------------------------------------------------------------
# 5. A real orbit ring exists: one long, closed polyline chain
# ---------------------------------------------------------------------------


def test_visible_orbit_ring_is_a_long_closed_chain() -> None:
    model = oc.model_fn(1.0, 1.0)
    points = model["points"]
    edges = model["edges"]

    component = _largest_component(len(points), edges)
    assert component.size > 100, "no long polyline chain in the edge graph"

    inside = np.isin(edges[:, 0], component) & np.isin(edges[:, 1], component)
    component_edges = int(inside.sum())
    assert component_edges == component.size, "the ring is not a single closed cycle"

    degrees = np.bincount(edges[inside].ravel(), minlength=len(points))
    assert set(np.unique(degrees[component]).tolist()) == {2}

    # ...and it belongs to exactly one part id with many vertices.
    ring_part = model["part_ids"][component[0]]
    assert np.all(model["part_ids"][component] == ring_part)
    assert int((model["part_ids"] == ring_part).sum()) == component.size

    # Five vessels -> five such rings at different sizes.
    ring_parts = [part for part in np.unique(model["part_ids"])
                  if int((model["part_ids"] == part).sum()) == component.size]
    assert len(ring_parts) == 5


# ---------------------------------------------------------------------------
# 6. Performance: three warm calls stay well under the guard
# ---------------------------------------------------------------------------


def test_performance_after_warmup() -> None:
    sample_times = (0.4, 1.6, 2.8)
    for sample in sample_times:  # warm the frame cache and any lazy imports
        oc.model_fn(1.0, sample)

    elapsed: list[float] = []
    for sample in sample_times:
        start = time.perf_counter()
        oc.model_fn(1.0, sample)
        elapsed.append(time.perf_counter() - start)

    assert max(elapsed) < 0.5, f"model_fn too slow after warm-up: {elapsed}"
    print(f"\norbital_cluster warm frame times (s): {[round(v, 4) for v in elapsed]}")


# ---------------------------------------------------------------------------
# 7. Part ids: distinct, contiguous, non-empty
# ---------------------------------------------------------------------------


def test_part_ids_are_distinct_and_contiguous() -> None:
    model = oc.model_fn(1.0, 1.0)
    part_ids = model["part_ids"]
    parts = np.unique(part_ids)

    assert 4 <= len(parts) <= 20
    assert np.array_equal(parts, np.arange(len(parts)))
    assert len(parts) == oc.PART_COUNT == len(oc.PART_NAMES)
    assert (part_ids >= 0).all()
    assert (part_ids < oc.PART_COUNT).all()

    # every part actually owns vertices in every frame of the window
    for t in (0.0, 1.5, oc.FRAME_COUNT / oc.FPS):
        frame_parts = np.unique(oc.model_fn(1.0, t)["part_ids"])
        assert np.array_equal(frame_parts, np.arange(oc.PART_COUNT))


# ---------------------------------------------------------------------------
# 8. Upstream constants and corrected Kepler geometry
# ---------------------------------------------------------------------------


def test_upstream_constants_and_kepler_geometry() -> None:
    # constants copied verbatim from math_utils.py and solver.py
    assert oc.G == 6.674e-11
    assert oc.VISUAL_SCALING_FACTOR == 3.0e-4
    assert oc.YOSHIDA4_C == (
        0.6756035959798289,
        -0.17560359597982877,
        -0.17560359597982877,
        0.6756035959798289,
    )
    assert oc.YOSHIDA4_D == (
        1.3512071919596578,
        -1.7024143839193153,
        1.3512071919596578,
    )
    assert oc.SIM_DT == 60.0
    assert oc.TIME_SCALE == oc.FPS * oc.SIM_DT
    assert oc.SOFTENING_LENGTH > 0.0
    assert "softening" in oc.ADAPTED_NOTES.lower()

    mu = oc.G * 2.145e30
    semi_major_axis, eccentricity = 1.45e9, 0.52
    periapsis_radius = semi_major_axis * (1.0 - eccentricity)
    periapsis_speed = math.sqrt(mu * (1.0 + eccentricity) / periapsis_radius)

    # 720 samples include nu = 0 and nu = pi exactly.
    ring = oc.kepler_ring(
        np.array([periapsis_radius, 0.0, 0.0]),
        np.array([0.0, periapsis_speed, 0.0]),
        mu,
        count=720,
    )
    radii = np.linalg.norm(ring, axis=1)
    assert np.isclose(radii.max(), semi_major_axis * (1.0 + eccentricity), rtol=1e-9)
    assert np.isclose(radii.min(), semi_major_axis * (1.0 - eccentricity), rtol=1e-9)
    # the upstream e^2 bug would have produced a*(1 + e^2) here
    assert not np.isclose(radii.max(), semi_major_axis * (1.0 + eccentricity**2), rtol=1e-3)
    # a planar state gives a planar ring
    assert np.abs(ring[:, 2]).max() < 1e-9 * semi_major_axis

    # Elements round-trip, with the inclination taken from h_z (not h_y).
    state_position, state_velocity = oc.kepler_state(
        semi_major_axis,
        eccentricity,
        math.radians(40.0),
        math.radians(30.0),
        math.radians(70.0),
        math.radians(15.0),
        mu,
    )
    elements = oc.kepler_elements(state_position, state_velocity, mu)
    assert elements.valid
    assert np.isclose(elements.semi_major_axis, semi_major_axis, rtol=1e-9)
    assert np.isclose(elements.eccentricity, eccentricity, rtol=1e-9)
    assert np.isclose(elements.inclination, math.radians(40.0), rtol=1e-9)
    assert np.isclose(elements.ascending_node, math.radians(30.0), rtol=1e-9)
    assert np.isclose(elements.argument_of_periapsis, math.radians(70.0), rtol=1e-9)
    assert np.isclose(
        elements.apoapsis, semi_major_axis * (1.0 + eccentricity), rtol=1e-9
    )
    assert np.isclose(
        elements.periapsis, semi_major_axis * (1.0 - eccentricity), rtol=1e-9
    )

    # Degenerate input is reported, never raised or returned as NaN.
    degenerate = oc.kepler_elements(np.zeros(3), np.zeros(3), mu)
    assert not degenerate.valid
    assert len(oc.kepler_ring(np.zeros(3), np.zeros(3), mu, count=32)) == 0
