"""Physics and contract tests for the reduced Cosserat rod assembly port.

The interesting assertions here are not the geometry shape (the shared
``test_contract.py`` covers that) but the two things that make a discrete
elastic rod trustworthy: an undeformed rod must be force-free, and the explicit
symplectic integrator must stay stable over the whole cached trajectory.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from ports import rod_assembly


@pytest.fixture(scope="module", autouse=True)
def _warm() -> None:
    rod_assembly.warm(4.0)


def test_module_metadata_matches_upstream() -> None:
    assert rod_assembly.NAME == "rod_assembly"
    assert rod_assembly.UPSTREAM == "https://github.com/GazzolaLab/PyElastica"
    assert rod_assembly.UPSTREAM_LICENSE == "MIT"
    assert rod_assembly.LICENSE_FILE == "licenses/pyelastica-LICENSE.txt"
    assert "reduced" in rod_assembly.ADAPTED_NOTES.lower()
    # Upstream Timoshenko shear correction factor, verbatim from
    # PyElastica elastics/rod/factory_function.py.
    assert rod_assembly.TIMOSHENKO_FACTOR == pytest.approx(27.0 / 28.0)


def test_geometry_contract_and_part_layout() -> None:
    payload = rod_assembly.model_fn(1.0, 0.0)
    points = np.asarray(payload["points"])
    edges = np.asarray(payload["edges"])
    parts = np.asarray(payload["part_ids"])
    assert points.ndim == 2 and points.shape[1] == 3
    assert np.isfinite(points).all()
    assert edges.min() >= 0 and edges.max() < len(points)
    assert not np.any(edges[:, 0] == edges[:, 1])
    assert len(parts) == len(points)
    assert parts.min() >= 0
    distinct = np.unique(parts)
    assert 3 <= len(distinct) <= 20
    # One part per rod plus a base part.
    assert len(distinct) >= rod_assembly.ROD_COUNT


def test_determinism() -> None:
    first = rod_assembly.model_fn(1.0, 0.8)
    second = rod_assembly.model_fn(1.0, 0.8)
    assert np.array_equal(first["points"], second["points"])
    assert np.array_equal(first["edges"], second["edges"])
    assert np.array_equal(first["part_ids"], second["part_ids"])


def test_animation_moves_the_arms() -> None:
    start = np.asarray(rod_assembly.model_fn(1.0, 0.0)["points"])
    later = np.asarray(rod_assembly.model_fn(1.0, 1.2)["points"])
    assert start.shape == later.shape
    assert not np.allclose(start, later)


def test_straight_rod_is_force_free() -> None:
    """An undeformed, motionless rod must feel no internal bending force.

    This is the property that catches a wrong strain sign, a transposed
    director convention, or an off-by-one difference kernel.
    """

    position, directors = rod_assembly.straight_rod_state()
    parameters = rod_assembly.rod_parameters()
    forces, torques = rod_assembly._internal_forces(
        position, directors, parameters=parameters
    )
    shear_scale = float(np.abs(parameters.shear_diagonal).max())
    bend_scale = float(np.abs(parameters.bend_diagonal).max())
    assert np.isfinite(forces).all() and np.isfinite(torques).all()
    assert float(np.abs(forces).max()) < 1e-6 * shear_scale
    assert float(np.abs(torques).max()) < 1e-6 * bend_scale


def test_trajectory_is_stable_and_inextensible() -> None:
    """No NaN, and element lengths stay within a sane multiple of rest length."""

    trajectory = rod_assembly._cached_trajectory()
    frames = np.asarray(trajectory["frames"])
    rest = np.asarray(trajectory["rest_lengths"], dtype=float)
    assert np.isfinite(frames).all()
    assert frames.shape[0] == rod_assembly.FRAME_COUNT
    assert frames.shape[1] == rod_assembly.ROD_COUNT
    gaps = np.linalg.norm(np.diff(frames, axis=2), axis=-1)
    ratio = gaps / rest[None, :, None]
    assert np.isfinite(ratio).all()
    assert ratio.max() < 2.0, f"rod stretched to {ratio.max():.2f}x rest length"
    assert ratio.min() > 0.5, f"rod compressed to {ratio.min():.2f}x rest length"
    # The assembly must actually move over the recorded window.
    assert not np.allclose(frames[0], frames[-1])


def test_counts_scale_with_resolution_and_respect_caps() -> None:
    small = rod_assembly.model_fn(1.0, 0.0)
    large = rod_assembly.model_fn(2.0, 0.0)
    larger = rod_assembly.model_fn(4.0, 0.0)
    assert len(large["points"]) > len(small["points"])
    assert len(larger["points"]) > len(large["points"])
    extreme = rod_assembly.model_fn(5.4, 0.0)
    assert len(extreme["points"]) <= 120_000
    assert len(extreme["edges"]) <= 240_000


def test_render_resampling_keeps_the_solved_shape() -> None:
    """Resolution changes the sampling density, not the physics."""

    coarse = np.asarray(rod_assembly.model_fn(1.0, 0.5)["points"])
    dense = np.asarray(rod_assembly.model_fn(2.0, 0.5)["points"])
    assert len(dense) > len(coarse)
    # Both sampled shapes must occupy the same bounding volume (the solver is
    # identical; only the render subsampling differs).
    coarse_span = coarse.max(axis=0) - coarse.min(axis=0)
    dense_span = dense.max(axis=0) - dense.min(axis=0)
    assert np.allclose(coarse_span, dense_span, atol=0.25)


def test_warm_calls_are_cheap() -> None:
    timings = []
    for index in range(5):
        started = time.perf_counter()
        rod_assembly.model_fn(1.0, 0.4 * index)
        timings.append(time.perf_counter() - started)
    assert max(timings) < 0.2, timings
