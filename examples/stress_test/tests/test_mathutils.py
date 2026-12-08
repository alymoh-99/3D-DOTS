from __future__ import annotations

import numpy as np

from stress_sim.mathutils import (
    TAU,
    Bounds,
    catmull_rom,
    cubic_bezier,
    normalize,
    orthogonal,
    orthonormal_basis,
    ring_points,
    rotate_x,
    rotate_y,
    rotate_z,
    smoothstep,
    vec3,
)


def test_rotation_is_orthogonal_and_reversible() -> None:
    point = vec3(1.0, 2.0, 3.0)
    rotated = rotate_x(rotate_x(point, 0.7), -0.7)
    assert np.allclose(rotated, point)
    for rotate in (rotate_x, rotate_y, rotate_z):
        result = rotate(vec3(1.0, 0.0, 0.0), np.pi / 2)
        assert abs(float(np.linalg.norm(result)) - 1.0) < 1e-9


def test_basis_and_ring() -> None:
    forward, side, up = orthonormal_basis(vec3(0.0, 1.0, 0.0))
    assert abs(float(forward @ side)) < 1e-9
    assert abs(float(forward @ up)) < 1e-9
    assert abs(float(side @ up)) < 1e-9
    assert abs(float(np.linalg.norm(orthogonal(vec3(1.0, 1.0, 1.0))))) == 1.0
    ring = ring_points(vec3(0.0, 0.0, 0.0), 2.0, 12, axis=vec3(0.0, 1.0, 0.0))
    assert len(ring) == 12
    for point in ring:
        assert abs(float(np.linalg.norm(point)) - 2.0) < 1e-9


def test_curves_and_scalars() -> None:
    assert cubic_bezier(vec3(0, 0, 0), vec3(0, 1, 0), vec3(1, 1, 0), vec3(1, 0, 0), 0.0).tolist() == [0.0, 0.0, 0.0]
    assert cubic_bezier(vec3(0, 0, 0), vec3(0, 1, 0), vec3(1, 1, 0), vec3(1, 0, 0), 1.0).tolist() == [1.0, 0.0, 0.0]
    assert smoothstep(0.0, 1.0, -1.0) == 0.0
    assert smoothstep(0.0, 1.0, 2.0) == 1.0
    curve = catmull_rom([vec3(0, 0, 0), vec3(1, 0, 0), vec3(2, 1, 0)], 0.5)
    assert curve.shape == (3,)
    assert np.isfinite(curve).all()


def test_bounds() -> None:
    points = np.array([[-1, 0, 2], [3, 4, -2]], dtype=float)
    bounds = Bounds.from_points(points)
    assert bounds.center.tolist() == [1.0, 2.0, 0.0]
    assert bounds.size.tolist() == [4.0, 4.0, 4.0]
    assert bounds.radius > 0
    empty = Bounds.from_points(np.empty((0, 3)))
    assert empty.radius > 0
    assert normalize(vec3(0, 0, 0)).tolist() == [0.0, 0.0, 0.0]
    assert abs(TAU - 2 * np.pi) < 1e-12
