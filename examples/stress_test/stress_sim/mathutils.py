"""Small, dependency-light geometry and motion helpers.

The rest of the stress station composes these primitives.  They intentionally
return NumPy arrays so callers can batch-transform thousands of points without
per-vertex Python arithmetic at the final stage.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np

Vec3: TypeAlias = np.ndarray
Matrix3: TypeAlias = np.ndarray

EPS = 1e-9
TAU = 2.0 * np.pi


def vec3(x: float, y: float, z: float) -> Vec3:
    return np.array([x, y, z], dtype=np.float64)


def as_vec(value: Sequence[float] | Vec3) -> Vec3:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"expected a 3-vector, got shape {arr.shape}")
    return arr


def length(value: Vec3) -> float:
    return float(np.linalg.norm(value))


def normalize(value: Vec3, fallback: Vec3 | None = None) -> Vec3:
    magnitude = float(np.linalg.norm(value))
    if magnitude < EPS:
        if fallback is None:
            return np.zeros(3, dtype=np.float64)
        return np.asarray(fallback, dtype=np.float64).copy()
    return np.asarray(value, dtype=np.float64) / magnitude


def lerp(a: float, b: float, t: float) -> float:
    return float(a) + (float(b) - float(a)) * float(t)


def lerp_vec(a: Vec3, b: Vec3, t: float) -> Vec3:
    return (1.0 - t) * np.asarray(a, dtype=np.float64) + t * np.asarray(b, dtype=np.float64)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def saturate(value: float) -> float:
    return clamp(value, 0.0, 1.0)


def smoothstep(edge0: float, edge1: float, value: float) -> float:
    if abs(edge1 - edge0) < EPS:
        return 0.0
    t = saturate((value - edge0) / (edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)


def ease_in_out(t: float) -> float:
    t = saturate(t)
    return -0.5 * (np.cos(np.pi * t) - 1.0)


def safe_divide(numerator: float, denominator: float, fallback: float = 0.0) -> float:
    return float(numerator) / float(denominator) if abs(denominator) > EPS else fallback


def wrap_angle(angle: float) -> float:
    return (float(angle) + np.pi) % TAU - np.pi


def angle_between(a: Vec3, b: Vec3) -> float:
    na = normalize(a)
    nb = normalize(b)
    return float(np.arccos(np.clip(np.dot(na, nb), -1.0, 1.0)))


def orthogonal(value: Vec3) -> Vec3:
    """Return an arbitrary unit vector perpendicular to *value*."""

    direction = normalize(value, fallback=vec3(0.0, 1.0, 0.0))
    axis = vec3(1.0, 0.0, 0.0)
    if abs(float(np.dot(direction, axis))) > 0.9:
        axis = vec3(0.0, 0.0, 1.0)
    return normalize(np.cross(direction, axis))


def orthonormal_basis(
    direction: Vec3,
    up_hint: Vec3 | None = None,
) -> tuple[Vec3, Vec3, Vec3]:
    """Return ``(forward, side, up)`` for a ring/panel frame."""

    forward = normalize(direction, fallback=vec3(0.0, 1.0, 0.0))
    hint = np.asarray(up_hint if up_hint is not None else vec3(0.0, 1.0, 0.0), dtype=np.float64)
    side = np.cross(forward, hint)
    if float(np.linalg.norm(side)) < 1e-6:
        side = orthogonal(forward)
    side = normalize(side)
    up = normalize(np.cross(side, forward))
    return forward, side, up


def rotation_matrix(axis: Vec3, angle: float) -> Matrix3:
    unit = normalize(axis, fallback=vec3(0.0, 0.0, 1.0))
    c = np.cos(angle)
    s = np.sin(angle)
    x, y, z = unit
    return np.array(
        [
            [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
            [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
            [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
        ],
        dtype=np.float64,
    )


def rotate(value: Vec3, axis: Vec3, angle: float) -> Vec3:
    return rotation_matrix(axis, angle) @ np.asarray(value, dtype=np.float64)


def rotate_x(value: Vec3, angle: float) -> Vec3:
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = value
    return np.array([x, c * y - s * z, s * y + c * z], dtype=np.float64)


def rotate_y(value: Vec3, angle: float) -> Vec3:
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = value
    return np.array([c * x + s * z, y, -s * x + c * z], dtype=np.float64)


def rotate_z(value: Vec3, angle: float) -> Vec3:
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = value
    return np.array([c * x - s * y, s * x + c * y, z], dtype=np.float64)


def polar(radius: float, angle: float, *, y: float = 0.0) -> Vec3:
    return vec3(radius * np.cos(angle), y, radius * np.sin(angle))


def spherical(radius: float, polar_angle: float, azimuth: float) -> Vec3:
    sp = np.sin(polar_angle)
    return vec3(
        radius * sp * np.cos(azimuth),
        radius * np.cos(polar_angle),
        radius * sp * np.sin(azimuth),
    )


def ring_points(
    center: Vec3,
    radius: float,
    count: int,
    *,
    axis: Vec3 = vec3(0.0, 1.0, 0.0),
    phase: float = 0.0,
    radius_scale: float = 1.0,
) -> list[Vec3]:
    if count < 1:
        return []
    forward, side, up = orthonormal_basis(axis)
    del forward
    origin = np.asarray(center, dtype=np.float64)
    return [
        origin
        + radius * radius_scale * (np.cos(phase + TAU * i / count) * side + np.sin(phase + TAU * i / count) * up)
        for i in range(count)
    ]


def cubic_bezier(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: float) -> Vec3:
    u = 1.0 - t
    return (
        u**3 * p0
        + 3.0 * u**2 * t * p1
        + 3.0 * u * t**2 * p2
        + t**3 * p3
    )


def quadratic_bezier(p0: Vec3, p1: Vec3, p2: Vec3, t: float) -> Vec3:
    u = 1.0 - t
    return u**2 * p0 + 2.0 * u * t * p1 + t**2 * p2


def sample_curve(
    curve: Iterable[Vec3],
    count: int,
) -> list[Vec3]:
    points = [np.asarray(point, dtype=np.float64) for point in curve]
    if not points:
        return []
    if len(points) == 1:
        return points * max(1, count)
    output: list[Vec3] = []
    segments = len(points) - 1
    for index in range(count):
        u = index / max(1, count - 1)
        scaled = u * segments
        segment = min(segments - 1, int(np.floor(scaled)))
        local = scaled - segment
        output.append(lerp_vec(points[segment], points[segment + 1], local))
    return output


def catmull_rom(points: Sequence[Vec3], t: float, closed: bool = False) -> Vec3:
    pts = [np.asarray(p, dtype=np.float64) for p in points]
    if len(pts) < 2:
        raise ValueError("Catmull-Rom needs at least two points")
    count = len(pts)
    span = count if closed else count - 1
    scaled = saturate(t) * span
    index = min(span - 1, int(scaled))
    local = scaled - index
    p0 = pts[(index - 1) % count] if closed else pts[max(0, index - 1)]
    p1 = pts[index % count]
    p2 = pts[(index + 1) % count] if closed else pts[min(count - 1, index + 1)]
    p3 = pts[(index + 2) % count] if closed else pts[min(count - 1, index + 2)]
    return 0.5 * (
        2.0 * p1
        + (-p0 + p2) * local
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * local**2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * local**3
    )


def damped_sine(
    t: float,
    *,
    amplitude: float = 1.0,
    frequency: float = 1.0,
    damping: float = 0.0,
    phase: float = 0.0,
) -> float:
    return amplitude * np.exp(-damping * t) * np.sin(TAU * frequency * t + phase)


def modal_wave(
    u: float,
    v: float,
    t: float,
    *,
    modes: Sequence[tuple[int, int, float]] = ((1, 1, 1.0), (2, 1, 0.45), (1, 3, 0.25)),
    speed: float = 1.1,
    damping: float = 0.0,
) -> float:
    """Sum a small set of sine modes over a rectangular patch."""

    total = 0.0
    for mode_u, mode_v, weight in modes:
        phase = TAU * (mode_u * u + mode_v * v) + speed * t
        total += weight * np.sin(phase) * np.exp(-damping * t)
    return total


def circular_phase(t: float, period: float, offset: float = 0.0) -> float:
    if period <= EPS:
        return offset
    return TAU * ((t / period) + offset)


def solar_vector(
    t: float,
    *,
    period: float = 96.0,
    inclination: float = 0.39,
) -> Vec3:
    angle = circular_phase(t, period)
    sun = vec3(np.cos(angle), np.sin(angle) * np.sin(inclination), np.sin(angle) * np.cos(inclination))
    return normalize(sun)


def eclipse_factor(sun: Vec3, *, softness: float = 0.22) -> float:
    del softness
    # A smooth day/night proxy driven by the sun's Y component.
    return float(0.5 + 0.5 * np.tanh(5.0 * sun[1]))


def safe_unit(value: Vec3) -> Vec3:
    return normalize(value, fallback=vec3(0.0, 1.0, 0.0))


@dataclass(frozen=True, slots=True)
class Bounds:
    """Scene bounds used for camera fitting and benchmark reporting."""

    minimum: Vec3
    maximum: Vec3

    @property
    def center(self) -> Vec3:
        return (self.minimum + self.maximum) / 2.0

    @property
    def size(self) -> Vec3:
        return self.maximum - self.minimum

    @property
    def radius(self) -> float:
        return max(float(np.linalg.norm(self.size) / 2.0), EPS)

    @classmethod
    def from_points(cls, points: np.ndarray) -> Bounds:
        if len(points) == 0:
            return cls(vec3(0.0, 0.0, 0.0), vec3(0.0, 0.0, 0.0))
        return cls(points.min(axis=0), points.max(axis=0))
