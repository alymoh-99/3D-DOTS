"""Tests for the ``lsystem_grove`` upstream port.

Run from the repository root::

    python -m pytest examples/upstream/tests/test_lsystem_grove.py -q

The module is a NumPy reimplementation of the turtle/rewrite core of
``Hiestaa/3D-Lsystem`` (MIT).  These tests pin the shared geometry contract, the
faithful upstream turtle maths, the shipped grammar rules (including the
Hilbert axis remap), depth scaling/caps, the prefix-growth animation and the
per-frame performance budget.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest

from ports import lsystem_grove as lsg

# Building the grove is the expensive step; the model calls themselves are not.
RESOLUTION = 1.0
UPSTREAM_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def _warm_default_grove() -> None:
    """Precompute the resolution-1.0 grove once for all tests."""

    lsg.warm(RESOLUTION)


def _payload(resolution: float = RESOLUTION, t: float = 3.0) -> dict:
    return lsg.model_fn(resolution, t)


def _as_upstream_rot_x(vector: np.ndarray, angle: float) -> np.ndarray:
    """Upstream ``Turtle.rotX`` formula, expressed on a plain vector."""

    x, y, z = (float(v) for v in vector)
    c, s = math.cos(angle), math.sin(angle)
    return np.array((x, y * c - z * s, y * s + z * c), dtype=np.float64)


def _as_upstream_rot_y(vector: np.ndarray, angle: float) -> np.ndarray:
    """Upstream ``Turtle.rotY`` formula."""

    x, y, z = (float(v) for v in vector)
    c, s = math.cos(angle), math.sin(angle)
    return np.array((x * c + z * s, y, -x * s + z * c), dtype=np.float64)


def _as_upstream_rot_z(vector: np.ndarray, angle: float) -> np.ndarray:
    """Upstream ``Turtle.rotZ`` formula."""

    x, y, z = (float(v) for v in vector)
    c, s = math.cos(angle), math.sin(angle)
    return np.array((x * c - y * s, x * s + y * c, z), dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Geometry contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("t", [0.0, 1.4, 3.0])
def test_geometry_contract(t: float) -> None:
    payload = _payload(t=t)
    points = np.asarray(payload["points"])
    edges = np.asarray(payload["edges"])
    parts = np.asarray(payload["part_ids"])

    assert points.ndim == 2 and points.shape[1] == 3
    assert points.dtype == np.float64
    assert np.isfinite(points).all()

    assert edges.ndim == 2 and edges.shape[1] == 2
    assert np.issubdtype(edges.dtype, np.integer)
    if edges.size:
        assert edges.min() >= 0
        assert edges.max() < len(points)
        assert not np.any(edges[:, 0] == edges[:, 1]), "self-loop edge"
        canonical = np.sort(edges, axis=1)
        assert len(np.unique(canonical, axis=0)) == len(canonical), "duplicate edges"

    assert parts.shape == (len(points),)
    assert np.issubdtype(parts.dtype, np.integer)
    assert parts.min() >= 0 and parts.max() < lsg.PART_COUNT

    assert len(points) <= lsg.MAX_POINTS
    assert len(edges) <= lsg.MAX_EDGES


def test_full_grove_uses_every_declared_part() -> None:
    payload = _payload(t=3.0)
    parts = np.asarray(payload["part_ids"])
    # Two depth classes for each of the three tree plants (0..5) plus the knot.
    assert set(np.unique(parts).tolist()) == set(range(lsg.PART_COUNT))


# ---------------------------------------------------------------------------
# 2. Determinism
# ---------------------------------------------------------------------------


def test_model_is_deterministic() -> None:
    first = lsg.model_fn(RESOLUTION, 1.7)
    second = lsg.model_fn(RESOLUTION, 1.7)
    assert np.array_equal(first["points"], second["points"])
    assert np.array_equal(first["edges"], second["edges"])
    assert np.array_equal(first["part_ids"], second["part_ids"])


# ---------------------------------------------------------------------------
# 3. Growth animation
# ---------------------------------------------------------------------------


def test_plant_grows_over_time() -> None:
    start = _payload(t=0.0)
    middle = _payload(t=1.0)
    end = _payload(t=3.0)

    assert len(start["points"]) < len(middle["points"]) < len(end["points"])
    assert len(start["edges"]) < len(middle["edges"]) < len(end["edges"])

    # The prefix is a real slice of the fully grown grove: at t >= GROWTH_SECONDS
    # every precomputed segment is visible.
    assert len(end["edges"]) == lsg._CACHE[RESOLUTION].total_edges
    assert len(end["points"]) == lsg._CACHE[RESOLUTION].total_points

    # The sway keeps the frame moving (positions change) after growth finishes.
    settled = _payload(t=lsg.GROWTH_SECONDS + 0.2)
    moved = _payload(t=lsg.GROWTH_SECONDS + 0.7)
    assert settled["points"].shape == moved["points"].shape
    assert not np.allclose(settled["points"], moved["points"])


def test_growth_fraction_is_monotone_and_bounded() -> None:
    fractions = [lsg.growth_fraction(t) for t in np.linspace(0.0, 3.5, 25)]
    assert fractions[0] == pytest.approx(lsg.BASE_GROWTH_FRACTION)
    assert fractions[-1] == pytest.approx(1.0)
    assert all(b >= a for a, b in zip(fractions, fractions[1:]))


def test_first_frame_is_a_meaningful_quarter_grown_grove() -> None:
    # The viewer embeds the t=0 frame as base geometry, so it must be dense
    # enough to subdivide and must still scale with resolution.
    counts = []
    for resolution in (1.0, 2.0, 4.0):
        points = len(lsg.model_fn(resolution, 0.0)["points"])
        counts.append(points)
        assert points >= 500, f"t=0 resolution {resolution} has only {points} points"
    assert counts[0] < counts[1] < counts[2]


# ---------------------------------------------------------------------------
# 4. Upstream turtle maths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("angle", [0.3, math.pi / 8.0, math.pi / 2.0, -1.1])
@pytest.mark.parametrize("vector", [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.4, -0.7, 0.5)])
def test_rotation_matrices_match_upstream_formulas(angle: float, vector: tuple[float, float, float]) -> None:
    heading = np.asarray(vector, dtype=np.float64)
    assert np.allclose(lsg.rot_x(angle) @ heading, _as_upstream_rot_x(heading, angle))
    assert np.allclose(lsg.rot_y(angle) @ heading, _as_upstream_rot_y(heading, angle))
    assert np.allclose(lsg.rot_z(angle) @ heading, _as_upstream_rot_z(heading, angle))

    # ``irot*`` is the same formula with the angle negated.
    assert np.allclose(lsg.irot_x(angle) @ heading, _as_upstream_rot_x(heading, -angle))
    assert np.allclose(lsg.irot_y(angle) @ heading, _as_upstream_rot_y(heading, -angle))
    assert np.allclose(lsg.irot_z(angle) @ heading, _as_upstream_rot_z(heading, -angle))


def test_known_quarter_turns() -> None:
    x_axis = np.array((1.0, 0.0, 0.0))
    y_axis = np.array((0.0, 1.0, 0.0))
    z_axis = np.array((0.0, 0.0, 1.0))

    assert np.allclose(lsg.rot_z(math.pi / 2.0) @ x_axis, y_axis)
    assert np.allclose(lsg.rot_x(math.pi / 2.0) @ y_axis, z_axis)
    assert np.allclose(lsg.rot_y(math.pi / 2.0) @ x_axis, -z_axis)
    assert np.allclose(lsg.irot_z(math.pi / 2.0) @ x_axis, -y_axis)
    # Rotations are orthonormal and preserve the heading length.
    for matrix in (lsg.rot_x(0.7), lsg.rot_y(-0.4), lsg.rot_z(2.2)):
        assert np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Tree3 grammar: the exact forward-move count
# ---------------------------------------------------------------------------


def test_tree3_forward_move_count() -> None:
    # Upstream Tree3's replacement string contains TEN ``F`` symbols:
    # "IFF[Y-FF][Y+FF][Y<FF][Y>FF]" -> 2 + 4*2 = 10.  The number of forward
    # moves is therefore 10**depth (10**6 = 1,000,000 at the shipped depth 6),
    # not 5**6 = 15,625 -- five is the number of branch groups, not moves.
    assert lsg.count_forward_moves(lsg.expand_grammar("tree3", 1)) == 10
    assert lsg.forward_move_count("tree3", 6) == 1_000_000
    assert lsg.forward_move_count("tree3", 4) == 10_000

    # The port caps Tree3 geometry at depth 4 so the expanded grove stays
    # inside the shared point cap; the exact uncapped count at that depth is:
    tokens = lsg.expand_grammar("tree3", 4)
    assert lsg.count_forward_moves(tokens) == 10_000
    stats = lsg._stream_stats(tokens)
    assert stats == (10_000, 5_000)  # 5**depth branch chains, plus 10**depth moves


# ---------------------------------------------------------------------------
# 6. Hilbert axis remap
# ---------------------------------------------------------------------------


def test_hilbert_remaps_rotation_axes() -> None:
    # Tree3/Tree5: '^' is a Y rotation, '<' an X rotation.
    assert lsg.TREE_AXIS_MAP["^"][0] == "y"
    assert lsg.TREE_AXIS_MAP["<"][0] == "x"
    # HilbertCurve3D remaps them: '^' is an X rotation, '<' a Y rotation.
    assert lsg.HILBERT_AXIS_MAP["^"][0] == "x"
    assert lsg.HILBERT_AXIS_MAP["<"][0] == "y"

    tree_angle = lsg.GRAMMARS["tree3"].angle
    hilbert_angle = lsg.GRAMMARS["hilbert"].angle
    assert np.allclose(lsg.symbol_rotation_matrix("tree3", "^"), lsg.rot_y(tree_angle))
    assert np.allclose(lsg.symbol_rotation_matrix("hilbert", "^"), lsg.rot_x(hilbert_angle))
    assert np.allclose(lsg.symbol_rotation_matrix("tree3", "<"), lsg.rot_x(tree_angle))
    assert np.allclose(lsg.symbol_rotation_matrix("hilbert", "<"), lsg.rot_y(hilbert_angle))
    # The shared symbols still agree.
    assert np.allclose(lsg.symbol_rotation_matrix("tree3", "+"), lsg.rot_z(tree_angle))
    assert np.allclose(lsg.symbol_rotation_matrix("hilbert", "-"), lsg.irot_z(hilbert_angle))
    # Symbol tables stay grammar-specific: '^' rotates different axes.
    assert not np.allclose(
        lsg.symbol_rotation_matrix("tree3", "^"),
        lsg.symbol_rotation_matrix("hilbert", "^"),
    )


# ---------------------------------------------------------------------------
# 7. Resolution scaling and the hard caps
# ---------------------------------------------------------------------------


def test_resolution_scales_up_and_respects_caps() -> None:
    low = lsg.model_fn(1.0, 3.0)
    high = lsg.model_fn(2.0, 3.0)
    assert len(high["points"]) > len(low["points"])
    assert len(high["edges"]) > len(low["edges"])

    huge = lsg.model_fn(5.4, 3.0)
    assert np.isfinite(huge["points"]).all()
    assert len(huge["points"]) <= lsg.MAX_POINTS
    assert len(huge["edges"]) <= lsg.MAX_EDGES
    # The cap region is reached and stays there rather than exploding.
    assert len(huge["points"]) == len(lsg.model_fn(4.0, 3.0)["points"])

    payload = lsg.model_fn(5.4, 3.0)
    assert payload["edges"].max() < len(payload["points"])
    assert len(payload["part_ids"]) == len(payload["points"])


# ---------------------------------------------------------------------------
# 8. Performance guard
# ---------------------------------------------------------------------------


def test_model_calls_are_fast_after_warm() -> None:
    lsg.warm(RESOLUTION)
    for t in (0.2, 1.1, 2.9):
        started = time.perf_counter()
        payload = lsg.model_fn(RESOLUTION, t)
        elapsed = time.perf_counter() - started
        assert len(payload["points"]) > 0
        assert elapsed < 0.2, f"model_fn took {elapsed * 1000:.1f} ms at t={t}"


# ---------------------------------------------------------------------------
# 9. Module metadata / attribution
# ---------------------------------------------------------------------------


def test_module_metadata_and_license() -> None:
    assert lsg.NAME == "lsystem_grove"
    assert lsg.TITLE == "3D L-system grove"
    assert lsg.UPSTREAM == "https://github.com/Hiestaa/3D-Lsystem"
    assert lsg.UPSTREAM_AUTHORS == "Romain G"
    assert lsg.UPSTREAM_LICENSE == "MIT"
    assert lsg.FRAME_COUNT == 96
    assert lsg.FPS == 30.0
    assert len(lsg.ADAPTED_NOTES) > 200
    for keyword in ("Tree3", "Tree5", "Hilbert"):
        assert keyword in lsg.ADAPTED_NOTES

    license_path = UPSTREAM_DIR / lsg.LICENSE_FILE
    assert license_path.is_file(), f"missing upstream license: {license_path}"
    text = license_path.read_text(encoding="utf-8", errors="replace")
    assert "MIT" in text and "Copyright (c) 2013 Romain G" in text
