"""Analytic kinematics and deformation models.

Everything here is a pure function of time.  That is a deliberate property for
the viewer: scrubbing to frame 70 must produce exactly the same geometry as
playing from frame 0 to 70.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .mathutils import (
    TAU,
    Vec3,
    clamp,
    damped_sine,
    modal_wave,
    normalize,
    rotate_x,
    rotate_y,
    rotate_z,
    vec3,
)


@dataclass(frozen=True, slots=True)
class DampedOscillator:
    """A reusable damped oscillator with a phase offset."""

    amplitude: float = 1.0
    frequency: float = 0.25
    damping: float = 0.0
    phase: float = 0.0

    def value(self, t: float) -> float:
        return damped_sine(
            t,
            amplitude=self.amplitude,
            frequency=self.frequency,
            damping=self.damping,
            phase=self.phase,
        )

    def velocity(self, t: float) -> float:
        delta = 1e-4
        return (self.value(t + delta) - self.value(t - delta)) / (2.0 * delta)


@dataclass(frozen=True, slots=True)
class JointLimit:
    minimum: float
    maximum: float

    def clamp(self, value: float) -> float:
        return clamp(value, self.minimum, self.maximum)


@dataclass(frozen=True, slots=True)
class ArmJoint:
    """One revolute joint in the capture arm."""

    name: str
    axis: str
    limit: JointLimit
    amplitude: float
    frequency: float
    phase: float
    offset: float = 0.0

    def angle(self, t: float) -> float:
        raw = self.offset + self.amplitude * np.sin(TAU * self.frequency * t + self.phase)
        return self.limit.clamp(float(raw))

    def angular_velocity(self, t: float, delta: float = 1e-4) -> float:
        return (self.angle(t + delta) - self.angle(t - delta)) / (2.0 * delta)


class ArticulatedArm:
    """Three-link docking arm with forward kinematics.

    The arm lives in a local plane tilted away from the station spine.  Joint
    angles are bounded and vary smoothly, which exercises timeline stepping and
    part-level coloring without breaking edge connectivity.
    """

    def __init__(self, *, root: Vec3 | None = None) -> None:
        self.root = np.asarray(root if root is not None else vec3(0.0, 4.1, 0.0), dtype=np.float64)
        self.lengths = (1.7, 2.05, 1.15)
        self.joints = (
            ArmJoint("shoulder_yaw", "y", JointLimit(-1.2, 1.2), 0.55, 0.028, 0.4, 0.2),
            ArmJoint("elbow_pitch", "x", JointLimit(-1.35, 0.2), 0.75, 0.047, 1.7, -0.7),
            ArmJoint("wrist_pitch", "x", JointLimit(-1.1, 1.1), 0.5, 0.061, 0.8, 0.25),
        )
        self.gripper_spin = DampedOscillator(0.6, 0.09, 0.0, 0.3)

    def angles(self, t: float) -> tuple[float, float, float]:
        return tuple(joint.angle(t) for joint in self.joints)  # type: ignore[return-value]

    def points(self, t: float) -> list[Vec3]:
        """Return root, three joints, and the end effector."""

        shoulder_yaw, elbow_pitch, wrist_pitch = self.angles(t)
        points = [self.root.copy()]
        current = self.root.copy()
        # Link 1: out from the spine, yawed around Y and lifted.
        direction = rotate_y(vec3(0.75, 0.35, 0.55), shoulder_yaw)
        current = current + normalize(direction) * self.lengths[0]
        points.append(current.copy())
        # Link 2: elbow pitch in the station's Y/Z plane.
        direction = rotate_x(vec3(0.8, -0.1, 0.6), elbow_pitch)
        current = current + normalize(direction) * self.lengths[1]
        points.append(current.copy())
        # Link 3: wrist pitch and telescoping end effect.
        direction = rotate_x(vec3(0.55, 0.1, 0.82), wrist_pitch)
        current = current + normalize(direction) * self.lengths[2]
        points.append(current.copy())
        # Small lateral offset for the gripper jaws.
        gripper_offset = rotate_z(vec3(0.11, 0.0, 0.0), self.gripper_spin.value(t))
        points.append(current + gripper_offset)
        return points

    def segment_times(self, t: float) -> dict[str, float]:
        return {joint.name: joint.angle(t) for joint in self.joints}


@dataclass(frozen=True, slots=True)
class MembraneMode:
    """A single rectangular membrane mode."""

    m: int
    n: int
    amplitude: float
    frequency: float
    phase: float = 0.0

    def displacement(self, u: float, v: float, t: float) -> float:
        envelope = np.sin(np.pi * self.m * u) * np.sin(np.pi * self.n * v)
        return self.amplitude * envelope * np.sin(TAU * self.frequency * t + self.phase)


class MembraneSolver:
    """Modal solver for radiators, shield, and solar-panel flutter."""

    def __init__(self, modes: Sequence[MembraneMode] | None = None) -> None:
        self.modes = tuple(
            modes
            if modes is not None
            else (
                MembraneMode(1, 1, 0.055, 0.11, 0.0),
                MembraneMode(2, 1, 0.028, 0.17, 0.7),
                MembraneMode(1, 3, 0.016, 0.23, 1.4),
            )
        )

    def displacement(self, u: float, v: float, t: float) -> float:
        return sum(mode.displacement(u, v, t) for mode in self.modes)

    def normal_offset(self, u: float, v: float, t: float, axis: Vec3) -> Vec3:
        return normalize(axis, fallback=vec3(0.0, 0.0, 1.0)) * self.displacement(u, v, t)

    def energy(self, u: float, v: float, t: float) -> float:
        displacement = self.displacement(u, v, t)
        return float(displacement * displacement)


class ModalRipple:
    """Combined analytic ripple used by the shield and thermal panels."""

    def __init__(self, *, speed: float = 0.9, amplitude: float = 0.04) -> None:
        self.speed = speed
        self.amplitude = amplitude

    def at(self, u: float, v: float, t: float) -> float:
        return self.amplitude * modal_wave(
            u,
            v,
            t,
            modes=((1, 1, 1.0), (2, 1, 0.45), (1, 3, 0.22)),
            speed=self.speed,
            damping=0.0,
        )


class CargoCarousel:
    """Four cargo pods on a rotating rail around the core."""

    def __init__(self, count: int = 4, radius: float = 2.05) -> None:
        self.count = max(1, count)
        self.radius = radius
        self.phase = TAU / self.count

    def angle(self, index: int, t: float) -> float:
        return TAU * (t / 42.0) + index * self.phase

    def position(self, index: int, t: float) -> Vec3:
        angle = self.angle(index, t)
        height = 1.4 + 0.22 * np.sin(angle * 2.0 + t * 0.08)
        return vec3(self.radius * np.cos(angle), height, self.radius * np.sin(angle))

    def velocity(self, index: int, t: float) -> Vec3:
        delta = 1e-3
        return (self.position(index, t + delta) - self.position(index, t - delta)) / (2.0 * delta)


class EnginePulse:
    """Throttle and plume pulse shared by the four engines."""

    def __init__(self, phase_offsets: Sequence[float] = (0.0, 1.2, 2.4, 3.6)) -> None:
        self.phase_offsets = tuple(phase_offsets)

    def throttle(self, t: float) -> float:
        return 0.62 + 0.22 * np.sin(TAU * t / 2.8) + 0.05 * np.sin(TAU * t / 0.37)

    def pulse(self, index: int, t: float) -> float:
        angle = TAU * t / 1.15 + self.phase_offsets[index % len(self.phase_offsets)]
        return 0.5 + 0.5 * np.sin(angle)

    def plume_radius(self, index: int, base: float, u: float, t: float) -> float:
        pulse = self.pulse(index, t)
        return base * (0.55 + 0.42 * u) * (0.85 + 0.25 * pulse)

    def gimbal(self, index: int, t: float) -> tuple[float, float]:
        phase = self.phase_offsets[index % len(self.phase_offsets)]
        return (
            0.055 * np.sin(TAU * t / 3.4 + phase),
            0.045 * np.cos(TAU * t / 2.7 + phase),
        )


class HabitatRotation:
    """Slow habitat-ring rotation plus a small structural breathing term."""

    def __init__(self) -> None:
        self.angular_speed = 0.055
        self.breath = DampedOscillator(0.015, 0.18, 0.0, 0.2)

    def angle(self, t: float) -> float:
        return self.angular_speed * t

    def radius_offset(self, t: float) -> float:
        return self.breath.value(t)

    def window_phase(self, t: float) -> float:
        return 0.5 * np.sin(TAU * t / 18.0)


@dataclass(frozen=True, slots=True)
class ThermalPanel:
    """Thermally driven thermal-panel deflection."""

    oscillation: DampedOscillator
    gain: float = 1.0

    def deflection(self, t: float, temperature: float) -> float:
        return self.gain * self.oscillation.value(t) * (temperature - 273.15) / 80.0


class SpringRig:
    """Weakly coupled structure used to add small high-frequency motion."""

    def __init__(self, count: int = 8, stiffness: float = 1.0, damping: float = 0.08) -> None:
        self.count = max(1, count)
        self.stiffness = stiffness
        self.damping = damping

    def response(self, t: float, mode: int = 0) -> float:
        frequency = 0.12 + 0.013 * mode
        return np.exp(-self.damping * t) * np.sin(TAU * frequency * t + mode * 0.7) / self.stiffness

    def sample(self, t: float) -> np.ndarray:
        return np.asarray([self.response(t, i) for i in range(self.count)], dtype=np.float64)
