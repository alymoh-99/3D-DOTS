"""Orbital attitude, illumination, and solar-array tracking.

The propagator is analytic on purpose: every frame is a pure function of ``t``,
so timeline scrubbing in the 3D DOTS viewer is deterministic and never depends
on simulation history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .mathutils import (
    TAU,
    Vec3,
    circular_phase,
    clamp,
    eclipse_factor,
    normalize,
    solar_vector,
    vec3,
)


@dataclass(frozen=True, slots=True)
class OrbitalState:
    """One sampled state of the station's orbit and attitude."""

    time: float
    phase: float
    sun: Vec3
    yaw: float
    pitch: float
    roll: float
    eclipse: float
    solar_flux: float
    altitude_km: float
    velocity_kms: float
    array_angle: float
    radiator_angle: float

    def station_matrix(self) -> np.ndarray:
        """Return the station attitude as a 3x3 rotation matrix."""

        return rotate_z_matrix(self.roll) @ rotate_x_matrix(self.pitch) @ rotate_y_matrix(self.yaw)

    def to_sun_frame(self, local: Vec3) -> Vec3:
        return self.station_matrix() @ np.asarray(local, dtype=np.float64)

    def array_tracking_error(self) -> float:
        # 1.0 means perfectly normal to the sun; 0.0 edge-on.
        return float(abs(np.cos(self.array_angle)))


def rotate_x_matrix(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rotate_y_matrix(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rotate_z_matrix(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class OrbitParameters:
    """Parameters for the analytic circular orbit model."""

    altitude_km: float = 410.0
    period_seconds: float = 5400.0
    inclination_deg: float = 51.6
    yaw_amplitude: float = 0.12
    pitch_amplitude: float = 0.06
    roll_amplitude: float = 0.04
    array_slew: float = 0.55
    radiator_slew: float = 0.28

    @property
    def inclination(self) -> float:
        return np.deg2rad(self.inclination_deg)

    @property
    def mean_motion(self) -> float:
        return TAU / self.period_seconds


class OrbitalPropagator:
    """Evaluate orbital/attitude fields at arbitrary simulated time."""

    def __init__(self, parameters: OrbitParameters | None = None) -> None:
        self.parameters = parameters or OrbitParameters()

    def sample(self, t: float) -> OrbitalState:
        params = self.parameters
        phase = circular_phase(t, params.period_seconds)
        sun = solar_vector(t, period=params.period_seconds * 1.7, inclination=params.inclination)
        eclipse = eclipse_factor(sun)
        flux = 1361.0 * eclipse
        altitude = params.altitude_km + 3.2 * np.sin(phase * 1.7)
        velocity = np.sqrt(398600.4418 / (6371.0 + altitude))
        yaw = params.yaw_amplitude * np.sin(phase * 0.73 + 0.5)
        pitch = params.pitch_amplitude * np.cos(phase * 1.11)
        roll = params.roll_amplitude * np.sin(phase * 0.41 + 1.7)
        # Arrays slew toward a sun-facing attitude with a small hunting motion.
        sun_azimuth = float(np.arctan2(sun[2], sun[0]))
        array_angle = params.array_slew * np.sin(phase + sun_azimuth) + 0.04 * np.sin(phase * 8.0)
        radiator_angle = params.radiator_slew * np.sin(phase * 0.63 + 0.2)
        return OrbitalState(
            time=float(t),
            phase=phase,
            sun=sun,
            yaw=float(yaw),
            pitch=float(pitch),
            roll=float(roll),
            eclipse=float(eclipse),
            solar_flux=float(flux),
            altitude_km=float(altitude),
            velocity_kms=float(velocity),
            array_angle=float(array_angle),
            radiator_angle=float(radiator_angle),
        )

    def sun_component(self, sun: Vec3, axis: Vec3) -> float:
        unit_axis = normalize(axis, fallback=vec3(1.0, 0.0, 0.0))
        return float(np.dot(normalize(sun), unit_axis))

    def tracking_rotation(self, state: OrbitalState, axis: str = "x") -> float:
        sun = normalize(state.sun)
        if axis == "x":
            return float(np.arctan2(sun[2], sun[1]) * 0.35 + state.array_angle)
        if axis == "y":
            return float(np.arctan2(sun[0], sun[2]) * 0.35 + state.array_angle)
        return float(np.arctan2(sun[1], sun[0]) * 0.2 + state.array_angle)


@dataclass(frozen=True, slots=True)
class SunSensor:
    """A tiny modeled sun sensor used by the array controller."""

    normal: Vec3
    field_of_view: float = 1.2

    def reading(self, state: OrbitalState, transform: np.ndarray | None = None) -> float:
        normal = normalize(self.normal)
        if transform is not None:
            normal = normalize(transform @ normal)
        dot = clamp(float(np.dot(normal, normalize(state.sun))), -1.0, 1.0)
        if abs(dot) > self.field_of_view:
            return 0.0
        return float(max(0.0, dot))


@dataclass(slots=True)
class SolarTracker:
    """A small PI-like controller that produces an animation angle."""

    kp: float = 0.8
    ki: float = 0.05
    limit: float = 0.65
    integral: float = field(default=0.0)

    def update(self, state: OrbitalState, dt: float) -> float:
        sun_angle = float(np.arctan2(state.sun[2], state.sun[0]))
        target = clamp(0.3 * sun_angle, -self.limit, self.limit)
        error = target - state.array_angle
        self.integral = clamp(self.integral + error * max(0.0, dt) * self.ki, -self.limit, self.limit)
        return clamp(state.array_angle + self.kp * error + self.integral, -self.limit, self.limit)
