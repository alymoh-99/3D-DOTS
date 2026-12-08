"""N-body cluster with Kepler rings -- a NumPy-only reduction of orbitSim3D.

Upstream project : arda-guler/orbitSim3D
Upstream URL     : https://github.com/arda-guler/orbitSim3D
Upstream licence : MIT
Copyright        : Copyright (c) 2021 arda-guler
Licence text     : ``licenses/orbitsim3d-LICENSE.txt`` (verbatim copy kept next
                   to this port; see :data:`LICENSE_FILE`).

This module is an *adapted reduction* of the upstream 9,571-line n-body /
Kepler / spacecraft simulator -- it is not a copy of the application.  Only the
physics and the orbit-ring geometry survive: the pairwise Newtonian gravity of
``body_class.py``, the Yoshida 4th-order symplectic integrator of ``solver.py``
(with its exact ``c``/``d`` coefficients) and the Kepler-element extraction and
true-anomaly ring sampling of ``orbit.py``, all re-expressed as vectorised
NumPy.  The OpenGL renderer, the Tkinter UI, the Pillow texture pipeline, the
model loaders and every spacecraft subsystem (manoeuvres, drag, radiation
pressure, relativity, J2, attitude) are dropped.

Geometry produced per frame
---------------------------
* one closed Kepler ring polyline per vessel (the bulk of the point budget),
  re-derived from the vessel's *current* state vectors so the ring breathes and
  precesses while the animation runs;
* four radial spokes per ring from the central body to apoapsis, periapsis,
  ascending node and descending node;
* a small 3-axis cross marker per massive body;
* a short motion trail per vessel (closed-form history) and per body (cached
  integration history) that grows with ``t``;
* two barycentre crosses.

Units and frame
---------------
The simulation is in SI (metres, kilograms, seconds): :data:`G` is the upstream
``math_utils.grav_const`` value, ``6.674e-11`` m^3 kg^-1 s^-2.  The inertial
frame is barycentric -- the initial state is built so that the total momentum
and the centre of mass are exactly zero.  Returned geometry is multiplied by
the upstream ``math_utils.visual_scaling_factor`` (:data:`VISUAL_SCALING_FACTOR`,
``3e-4``) exactly as ``orbit.py`` does for its draw positions, which keeps the
scene in a compact numeric range without changing any relative geometry.

Determinism and caching
-----------------------
Everything is a pure function of ``(resolution, t)``: no RNG, no wall-clock, no
mutable scene state other than the append-only n-body cache.  The three massive
bodies are integrated once from ``t = 0`` with a fixed ``SIM_DT`` and the states
are memoised per animation frame (``round(t * FPS)``); later calls extend the
cache forward and earlier frames are served from it, so the integration path --
and therefore every bit of the output -- is identical no matter in which order
times are requested.

Deviations from upstream (deliberate)
-------------------------------------
1. **Softening.**  Upstream divides by ``r^2`` with no softening, so two
   coincident bodies produce ``inf``.  A small :data:`SOFTENING_LENGTH` is added
   inside the squared distance (Plummer softening) and documented here: it is
   ``1e6`` m against typical separations of ``1e9`` m, i.e. a ~1e-6 relative
   correction that only matters for pathological close approaches.
2. **Bug fixes.**  ``orbit.py`` computes ``apoapsis = a*(1 + e**2)`` and
   ``periapsis = a*(1 - e**2)`` and then overwrites the inclination with
   ``acos(h_y / |h|)``.  This port uses the correct ``a*(1 +/- e)`` (via
   :class:`KeplerElements`) and ``acos(h_z / |h|)``.
3. **Ring sample count.**  Upstream always emits ``int(2*pi*1000*1.1) == 6911``
   points per ring.  Here the count scales with ``resolution`` and is clamped
   to ``[RING_MIN_SAMPLES, RING_MAX_SAMPLES]`` (see :func:`ring_sample_count`).
4. **Moving rings.**  Upstream builds a ring once per projection and caches it;
   this port re-derives the elements from the live state vectors every frame.
   The vessels also carry a documented, deliberately exaggerated secular
   precession (node/apsis drift and an inclination "breathing" term) because the
   physical third-body precession over a 3.2 s animation window is far below one
   arcsecond and would be invisible.
5. **Vessels are test particles.**  They ride closed-form Kepler ellipses around
   the instantaneous primary (as upstream's ``kepler_projection`` does) instead
   of being integrated through the full N-body force field.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "NAME",
    "TITLE",
    "UPSTREAM",
    "UPSTREAM_AUTHORS",
    "UPSTREAM_LICENSE",
    "LICENSE_FILE",
    "ADAPTED_NOTES",
    "FRAME_COUNT",
    "FPS",
    "G",
    "SIM_DT",
    "VISUAL_SCALING_FACTOR",
    "SOFTENING_LENGTH",
    "YOSHIDA4_C",
    "YOSHIDA4_D",
    "PART_COUNT",
    "PART_NAMES",
    "KeplerElements",
    "model_fn",
    "kepler_state",
    "kepler_elements",
    "kepler_ring",
    "ring_sample_count",
    "spoke_sample_count",
]

# ---------------------------------------------------------------------------
# Scene metadata (the port contract consumed by the viewer / test harness)
# ---------------------------------------------------------------------------
NAME = "orbital_cluster"
TITLE = "N-body cluster with Kepler rings"
UPSTREAM = "https://github.com/arda-guler/orbitSim3D"
UPSTREAM_AUTHORS = "arda-guler"
UPSTREAM_LICENSE = "MIT"
LICENSE_FILE = "licenses/orbitsim3d-LICENSE.txt"

ADAPTED_NOTES = """\
Reimplements orbitSim3D's physics and orbit-ring geometry in plain NumPy: the
pairwise Newtonian gravity of body_class.py, the Yoshida4 symplectic step of
solver.py with its exact c/d coefficients, and the Kepler element extraction,
true-anomaly ring sampling and apoapsis/periapsis/ascending/descending-node
spoke construction of orbit.py.  The OpenGL renderer, Tkinter UI, Pillow texture
pipeline, model loaders and all spacecraft subsystems (manoeuvres, drag,
radiation pressure, relativity, J2, attitude) are dropped.  Deviations: a
documented Plummer softening length keeps coincident bodies finite (upstream has
none); the upstream apoapsis/periapsis e^2 bug and the acos(h_y/|h|) inclination
bug are fixed to a*(1 +/- e) and acos(h_z/|h|); ring sample counts scale with
`resolution` and are clamped instead of being fixed at 6911 points; and the
rings are re-derived from the live state vectors each frame, with a deliberately
exaggerated secular node/apsis precession, so the geometry visibly breathes.
"""

FRAME_COUNT = 96
FPS = 30.0

# ---------------------------------------------------------------------------
# Upstream physical / numerical constants
# ---------------------------------------------------------------------------
#: Gravitational constant, ``math_utils.grav_const`` upstream (SI).
G = 6.674e-11

#: ``math_utils.visual_scaling_factor`` upstream; applied to draw positions.
VISUAL_SCALING_FACTOR = 3.0e-4

#: Yoshida 4th-order symplectic coefficients, verbatim from ``solver.py``.
YOSHIDA4_C = (
    0.6756035959798289,
    -0.17560359597982877,
    -0.17560359597982877,
    0.6756035959798289,
)
YOSHIDA4_D = (1.3512071919596578, -1.7024143839193153, 1.3512071919596578)

#: Physical seconds advanced per animation frame (60 s at 30 fps upstream).
SIM_DT = 60.0

#: Physical seconds per unit of animation time ``t``.
TIME_SCALE = FPS * SIM_DT

#: Plummer softening length in metres (documented deviation, see module notes).
SOFTENING_LENGTH = 1.0e6

# ---------------------------------------------------------------------------
# Geometry budget knobs
# ---------------------------------------------------------------------------
RING_BASE_SAMPLES = 600.0
RING_MIN_SAMPLES = 48
RING_MAX_SAMPLES = 8192

SPOKE_BASE_SAMPLES = 24.0
SPOKE_MIN_SAMPLES = 6
SPOKE_MAX_SAMPLES = 96

#: Longest trail, in animation frames.
TRAIL_MAX_POINTS = 28

#: Hard cap on the memoised frame count (bounds memory and worst-case latency).
MAX_CACHED_FRAME = 4096

# ---------------------------------------------------------------------------
# Part identifiers -- one part per body / vessel, plus shared accents
# ---------------------------------------------------------------------------
PART_CORE_MARKER = 0
PART_COMPANION_ALPHA_MARKER = 1
PART_COMPANION_BETA_MARKER = 2
PART_RING_BASE = 3  # rings occupy PART_RING_BASE .. PART_RING_BASE + n_vessels - 1
PART_SPOKES = 8
PART_VESSEL_TRAILS = 9
PART_BODY_TRAILS = 10
PART_BARYCENTRE = 11
PART_COUNT = 12

PART_NAMES = (
    "core marker",
    "companion alpha marker",
    "companion beta marker",
    "ring: inner scout",
    "ring: tidal surveyor",
    "ring: relay drone",
    "ring: free flyer A",
    "ring: free flyer B",
    "radial spokes",
    "vessel trails",
    "body trails",
    "barycentre markers",
)

_TWO_PI = 2.0 * math.pi
_KEPLER_TOL = 1e-13
_KEPLER_MAX_ITER = 48
_EPS = 1e-12

# ---------------------------------------------------------------------------
# Static scene definition
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Body:
    """A massive body integrated through the N-body force field."""

    name: str
    mass: float
    radius: float
    part: int


@dataclass(frozen=True)
class _Vessel:
    """A light test particle riding a closed-form Kepler ellipse.

    Angles are radians, ``semi_major_axis`` is metres.  ``node_rate`` and
    ``apsis_rate`` are radians per unit of animation time and are deliberately
    exaggerated (see the module notes); ``inclination_amplitude``,
    ``inclination_frequency`` and ``inclination_phase`` drive a small periodic
    "breathing" of the orbital plane.
    """

    name: str
    mass: float
    semi_major_axis: float
    eccentricity: float
    inclination: float
    ascending_node: float
    argument_of_periapsis: float
    mean_anomaly: float
    node_rate: float
    apsis_rate: float
    inclination_amplitude: float
    inclination_frequency: float
    inclination_phase: float
    part: int


_CORE = _Body("Kepler Core", 2.145e30, 2.5e7, PART_CORE_MARKER)
_COMPANION_ALPHA = _Body("Companion Alpha", 8.0e29, 1.1e7, PART_COMPANION_ALPHA_MARKER)
_COMPANION_BETA = _Body("Companion Beta", 3.2e29, 6.0e6, PART_COMPANION_BETA_MARKER)
_BODIES = (_CORE, _COMPANION_ALPHA, _COMPANION_BETA)
_BODY_MASSES = np.array([body.mass for body in _BODIES], dtype=np.float64)

#: Orbital elements of the two companions, as relative hierarchies.
#: (semi-major axis, eccentricity, inclination, ascending node, argp, M0)
_ALPHA_ORBIT = (6.0e9, 0.08, math.radians(22.0), math.radians(35.0), math.radians(80.0), 1.70)
_BETA_ORBIT = (1.3e10, 0.24, math.radians(41.0), math.radians(205.0), math.radians(300.0), 4.60)

_VESSELS = (
    _Vessel(
        name="Inner Scout",
        mass=1.2e4,
        semi_major_axis=1.45e9,
        eccentricity=0.30,
        inclination=math.radians(17.0),
        ascending_node=math.radians(22.0),
        argument_of_periapsis=math.radians(65.0),
        mean_anomaly=0.40,
        node_rate=0.22,
        apsis_rate=0.06,
        inclination_amplitude=0.09,
        inclination_frequency=0.85,
        inclination_phase=0.30,
        part=PART_RING_BASE + 0,
    ),
    _Vessel(
        name="Tidal Surveyor",
        mass=8.0e3,
        semi_major_axis=1.95e9,
        eccentricity=0.52,
        inclination=math.radians(34.0),
        ascending_node=math.radians(96.0),
        argument_of_periapsis=math.radians(205.0),
        mean_anomaly=2.30,
        node_rate=-0.13,
        apsis_rate=0.10,
        inclination_amplitude=0.13,
        inclination_frequency=1.15,
        inclination_phase=1.90,
        part=PART_RING_BASE + 1,
    ),
    _Vessel(
        name="Relay Drone",
        mass=2.4e4,
        semi_major_axis=2.55e9,
        eccentricity=0.18,
        inclination=math.radians(63.0),
        ascending_node=math.radians(171.0),
        argument_of_periapsis=math.radians(318.0),
        mean_anomaly=4.10,
        node_rate=0.17,
        apsis_rate=-0.08,
        inclination_amplitude=0.07,
        inclination_frequency=0.62,
        inclination_phase=3.40,
        part=PART_RING_BASE + 2,
    ),
    _Vessel(
        name="Free Flyer A",
        mass=6.0e3,
        semi_major_axis=3.35e9,
        eccentricity=0.66,
        inclination=math.radians(29.0),
        ascending_node=math.radians(248.0),
        argument_of_periapsis=math.radians(128.0),
        mean_anomaly=1.05,
        node_rate=-0.09,
        apsis_rate=0.05,
        inclination_amplitude=0.11,
        inclination_frequency=1.45,
        inclination_phase=5.10,
        part=PART_RING_BASE + 3,
    ),
    _Vessel(
        name="Free Flyer B",
        mass=1.5e4,
        semi_major_axis=4.25e9,
        eccentricity=0.42,
        inclination=math.radians(81.0),
        ascending_node=math.radians(317.0),
        argument_of_periapsis=math.radians(12.0),
        mean_anomaly=5.55,
        node_rate=0.26,
        apsis_rate=-0.12,
        inclination_amplitude=0.05,
        inclination_frequency=0.95,
        inclination_phase=2.60,
        part=PART_RING_BASE + 4,
    ),
)

#: Standard gravitational parameter used for the vessel ellipses.  Upstream's
#: ``kepler_projection`` uses ``body.get_mass() * grav_const`` -- the central
#: body alone -- so the companions are deliberately not added here.
MU_PRIMARY = G * _CORE.mass

_RING_PARTS = tuple(vessel.part for vessel in _VESSELS)

# Marker geometry: crosses are 4 % of the innermost semi-major axis so that they
# read as small accents next to the rings instead of competing with them.
_MARKER_ARM = 0.04 * _VESSELS[0].semi_major_axis
_BARYCENTRE_ARM = 0.07 * _VESSELS[0].semi_major_axis


# ---------------------------------------------------------------------------
# Kepler primitives (``orbit.py`` maths, corrected)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KeplerElements:
    """Osculating Kepler elements of a relative state vector.

    Attributes are in SI units and radians.  ``apoapsis``/``periapsis`` are the
    correct ``a * (1 + e)`` / ``a * (1 - e)`` radii (upstream's ``e**2`` bug is
    fixed) and are reported relative to the focus, i.e. they do not subtract the
    central body radius.  For an unbound state ``semi_major_axis`` is ``inf`` and
    ``apoapsis`` is ``inf``; ``semi_latus_rectum`` stays finite.
    """

    semi_major_axis: float
    eccentricity: float
    inclination: float
    ascending_node: float
    argument_of_periapsis: float
    semi_latus_rectum: float
    apoapsis: float
    periapsis: float
    angular_momentum: np.ndarray
    eccentricity_vector: np.ndarray
    node_vector: np.ndarray
    valid: bool = True


def _invalid_elements() -> KeplerElements:
    zero = np.zeros(3, dtype=np.float64)
    return KeplerElements(
        semi_major_axis=0.0,
        eccentricity=0.0,
        inclination=0.0,
        ascending_node=0.0,
        argument_of_periapsis=0.0,
        semi_latus_rectum=0.0,
        apoapsis=0.0,
        periapsis=0.0,
        angular_momentum=zero,
        eccentricity_vector=zero.copy(),
        node_vector=zero.copy(),
        valid=False,
    )


def kepler_elements(
    position: Any,
    velocity: Any,
    mu: float,
) -> KeplerElements:
    """Extract Kepler elements from a position/velocity pair.

    This is the element half of upstream ``orbit.py``:

    ``h = r x v``, ``e_vec = v x h / mu - r / |r|``, ``i = acos(h_z / |h|)``,
    ``n = z x h``, ``raan = atan2(n_y, n_x)`` and the signed peri-apsis angle
    about ``h``.  The inclination uses ``h_z`` (upstream overwrites it with
    ``acos(h_y / |h|)``) and the apsides use ``a * (1 -+ e)`` (upstream uses
    ``a * (1 -+ e**2)``).

    Args:
        position: Relative position vector, shape ``(3,)``, metres.
        velocity: Relative velocity vector, shape ``(3,)``, m/s.
        mu: Standard gravitational parameter of the central body, m^3/s^2.

    Returns:
        :class:`KeplerElements`; ``valid`` is ``False`` for degenerate input
        (zero radius, zero angular momentum or a non-positive ``mu``).
    """

    r_vec = np.asarray(position, dtype=np.float64).reshape(3)
    v_vec = np.asarray(velocity, dtype=np.float64).reshape(3)
    r = float(np.linalg.norm(r_vec))
    v = float(np.linalg.norm(v_vec))

    if not np.isfinite(r + v) or r <= 0.0 or mu <= 0.0:
        return _invalid_elements()

    h_vec = np.cross(r_vec, v_vec)
    h = float(np.linalg.norm(h_vec))
    if h <= 0.0:
        return _invalid_elements()

    p = h * h / mu
    e_vec = np.cross(v_vec, h_vec) / mu - r_vec / r
    e = float(np.linalg.norm(e_vec))

    inclination = float(np.arccos(np.clip(h_vec[2] / h, -1.0, 1.0)))

    node_vec = np.cross(np.array([0.0, 0.0, 1.0]), h_vec)
    node = float(np.linalg.norm(node_vec))
    if node > _EPS * h:
        ascending_node = math.atan2(node_vec[1], node_vec[0]) % _TWO_PI
    else:  # equatorial orbit: the node line is undefined, pin it to zero
        ascending_node = 0.0
        node_vec = np.zeros(3, dtype=np.float64)

    if node > _EPS * h and e > _EPS:
        n_hat = node_vec / node
        e_hat = e_vec / e
        h_hat = h_vec / h
        argument_of_periapsis = math.atan2(
            float(np.dot(np.cross(n_hat, e_hat), h_hat)),
            float(np.dot(n_hat, e_hat)),
        ) % _TWO_PI
    elif e > _EPS:  # equatorial: the peri-apsis angle is a longitude
        argument_of_periapsis = math.atan2(e_vec[1], e_vec[0]) % _TWO_PI
    else:  # circular: periapsis is undefined, pin it to zero
        argument_of_periapsis = 0.0

    specific_energy = 0.5 * v * v - mu / r
    if specific_energy < 0.0:
        semi_major_axis = -mu / (2.0 * specific_energy)
        apoapsis = semi_major_axis * (1.0 + e)
        periapsis = semi_major_axis * (1.0 - e)
    else:  # unbound or parabolic
        semi_major_axis = math.inf
        apoapsis = math.inf
        periapsis = p / (1.0 + e) if e < 1.0 else 0.0

    return KeplerElements(
        semi_major_axis=float(semi_major_axis),
        eccentricity=e,
        inclination=inclination,
        ascending_node=ascending_node,
        argument_of_periapsis=argument_of_periapsis,
        semi_latus_rectum=p,
        apoapsis=float(apoapsis),
        periapsis=float(periapsis),
        angular_momentum=h_vec,
        eccentricity_vector=e_vec,
        node_vector=node_vec,
        valid=True,
    )


def _rotation_z(angle: np.ndarray) -> np.ndarray:
    """Batched rotation about ``z``, shape ``(k, 3, 3)``."""

    angle = np.atleast_1d(np.asarray(angle, dtype=np.float64))
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    out = np.zeros((angle.size, 3, 3), dtype=np.float64)
    out[:, 0, 0] = cos_a
    out[:, 0, 1] = -sin_a
    out[:, 1, 0] = sin_a
    out[:, 1, 1] = cos_a
    out[:, 2, 2] = 1.0
    return out


def _rotation_x(angle: np.ndarray) -> np.ndarray:
    """Batched rotation about ``x``, shape ``(k, 3, 3)``."""

    angle = np.atleast_1d(np.asarray(angle, dtype=np.float64))
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    out = np.zeros((angle.size, 3, 3), dtype=np.float64)
    out[:, 0, 0] = 1.0
    out[:, 1, 1] = cos_a
    out[:, 1, 2] = -sin_a
    out[:, 2, 1] = sin_a
    out[:, 2, 2] = cos_a
    return out


def _solve_kepler(mean_anomaly: np.ndarray, eccentricity: np.ndarray) -> np.ndarray:
    """Solve ``E - e sin(E) = M`` by vectorised Newton iteration.

    Deterministic by construction: a fixed starting guess and a convergence test
    on the Newton step, so identical inputs always take the identical path.
    """

    eccentric_anomaly = mean_anomaly + eccentricity * np.sin(mean_anomaly)
    for _ in range(_KEPLER_MAX_ITER):
        residual = eccentric_anomaly - eccentricity * np.sin(eccentric_anomaly) - mean_anomaly
        slope = 1.0 - eccentricity * np.cos(eccentric_anomaly)
        slope = np.where(np.abs(slope) < _EPS, _EPS, slope)
        step = residual / slope
        eccentric_anomaly = eccentric_anomaly - step
        if float(np.max(np.abs(step))) <= _KEPLER_TOL:
            break
    return eccentric_anomaly


def _kepler_state_rows(
    semi_major_axis: Any,
    eccentricity: Any,
    inclination: Any,
    ascending_node: Any,
    argument_of_periapsis: Any,
    mean_anomaly: Any,
    mu: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised Kepler propagation from elements to state vectors."""

    arrays = np.broadcast_arrays(
        *[
            np.atleast_1d(np.asarray(value, dtype=np.float64))
            for value in (
                semi_major_axis,
                eccentricity,
                inclination,
                ascending_node,
                argument_of_periapsis,
                mean_anomaly,
            )
        ]
    )
    a, ecc, inc, raan, argp, mean_anomaly = arrays

    eccentric_anomaly = _solve_kepler(mean_anomaly, ecc)
    cos_e = np.cos(eccentric_anomaly)
    sin_e = np.sin(eccentric_anomaly)
    sqrt_one_minus_e2 = np.sqrt(np.maximum(1.0 - ecc * ecc, 0.0))
    radius = a * (1.0 - ecc * cos_e)

    perifocal_x = a * (cos_e - ecc)
    perifocal_y = a * sqrt_one_minus_e2 * sin_e
    speed_scale = np.sqrt(mu * a) / radius
    perifocal_vx = -speed_scale * sin_e
    perifocal_vy = speed_scale * sqrt_one_minus_e2 * cos_e

    rotation = _rotation_z(raan) @ _rotation_x(inc) @ _rotation_z(argp)
    zeros = np.zeros_like(perifocal_x)
    perifocal = np.stack([perifocal_x, perifocal_y, zeros], axis=1)
    perifocal_velocity = np.stack([perifocal_vx, perifocal_vy, zeros], axis=1)

    position = np.einsum("kij,kj->ki", rotation, perifocal)
    velocity = np.einsum("kij,kj->ki", rotation, perifocal_velocity)
    return position, velocity


def kepler_state(
    semi_major_axis: Any,
    eccentricity: Any,
    inclination: Any,
    ascending_node: Any,
    argument_of_periapsis: Any,
    mean_anomaly: Any,
    mu: float,
) -> tuple[Any, Any]:
    """Propagate Keplerian elements to position/velocity vectors.

    Args:
        semi_major_axis: Metres (scalar or array).
        eccentricity: Dimensionless, ``0 <= e < 1`` for bound orbits.
        inclination: Radians.
        ascending_node: Radians (right ascension of the ascending node).
        argument_of_periapsis: Radians.
        mean_anomaly: Radians at the epoch.
        mu: Standard gravitational parameter, m^3/s^2.

    Returns:
        ``(position, velocity)``: shape ``(3,)`` each for scalar input, or
        ``(k, 3)`` each for array input.  The perifocal basis is rotated by
        ``Rz(raan) @ Rx(inc) @ Rz(argp)``, the same convention as the ring
        sampling in :func:`kepler_ring`.
    """

    scalar_input = np.ndim(semi_major_axis) == 0 and np.ndim(mean_anomaly) == 0
    position, velocity = _kepler_state_rows(
        semi_major_axis,
        eccentricity,
        inclination,
        ascending_node,
        argument_of_periapsis,
        mean_anomaly,
        mu,
    )
    if scalar_input:
        return position[0], velocity[0]
    return position, velocity


def _ring_points_at(elements: KeplerElements, true_anomaly: Any) -> np.ndarray:
    """Sample ``orbit.py``'s ring parametrisation at given true anomalies.

    ``r(nu) = p / (1 + e cos nu)`` mapped through
    ``x = r (cos W cos u - sin W sin u cos i)``,
    ``y = r (sin W cos u + cos W sin u cos i)``, ``z = r sin u sin i``
    with ``u = argp + nu`` -- i.e. ``Rz(raan) Rx(inc) Rz(argp)`` acting on the
    perifocal radius.  This is the identical curve to
    ``Rz(raan) Rx(inc) Rz(argp) . (r cos nu, r sin nu, 0)``.
    """

    true_anomaly = np.asarray(true_anomaly, dtype=np.float64)
    eccentricity = elements.eccentricity
    denominator = np.maximum(1.0 + eccentricity * np.cos(true_anomaly), _EPS)
    radius = elements.semi_latus_rectum / denominator

    argument_of_latitude = elements.argument_of_periapsis + true_anomaly
    cos_u = np.cos(argument_of_latitude)
    sin_u = np.sin(argument_of_latitude)
    cos_node = math.cos(elements.ascending_node)
    sin_node = math.sin(elements.ascending_node)
    cos_inc = math.cos(elements.inclination)
    sin_inc = math.sin(elements.inclination)

    x = radius * (cos_node * cos_u - sin_node * sin_u * cos_inc)
    y = radius * (sin_node * cos_u + cos_node * sin_u * cos_inc)
    z = radius * (sin_u * sin_inc)
    return np.stack([x, y, z], axis=-1)


def kepler_ring(
    position: Any,
    velocity: Any,
    mu: float,
    count: int = 720,
) -> np.ndarray:
    """Build one closed Kepler ring polyline from live state vectors.

    Args:
        position: Relative position, shape ``(3,)``, metres.
        velocity: Relative velocity, shape ``(3,)``, m/s.
        mu: Standard gravitational parameter, m^3/s^2.
        count: Number of samples around the ellipse; the polyline is closed by
            the viewer, so ``count`` points give ``count`` edges.

    Returns:
        ``(count, 3)`` float64 points at true anomalies
        ``nu_k = 2*pi*k/count``, or an empty ``(0, 3)`` array for degenerate
        input.
    """

    count = int(count)
    elements = kepler_elements(position, velocity, mu)
    if not elements.valid or count < 3:
        return np.zeros((0, 3), dtype=np.float64)
    return _ring_points_at(elements, np.linspace(0.0, _TWO_PI, count, endpoint=False))


def ring_sample_count(resolution: float) -> int:
    """Samples per Kepler ring for a given ``resolution`` multiplier.

    Upstream uses a fixed ``int(2 * pi * 1000 * 1.1) == 6911`` points per ring;
    here the count tracks ``resolution`` (600 samples at ``1.0``) and is clamped
    to ``[RING_MIN_SAMPLES, RING_MAX_SAMPLES]`` so the point budget stays linear
    and bounded.
    """

    scaled = RING_BASE_SAMPLES * float(resolution)
    return int(min(max(int(round(scaled)), RING_MIN_SAMPLES), RING_MAX_SAMPLES))


def spoke_sample_count(resolution: float) -> int:
    """Samples per radial spoke; grows sub-linearly (``sqrt``) with resolution."""

    scaled = SPOKE_BASE_SAMPLES * math.sqrt(float(resolution))
    return int(min(max(int(round(scaled)), SPOKE_MIN_SAMPLES), SPOKE_MAX_SAMPLES))


# ---------------------------------------------------------------------------
# N-body integration (``solver.py: Yoshida4``)
# ---------------------------------------------------------------------------


def _gravitational_acceleration(positions: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Pairwise Newtonian acceleration with Plummer softening.

    ``a_i = sum_{j != i} G m_j (r_j - r_i) / (|r_j - r_i|^2 + eps^2)^(3/2)``

    The softening length is the documented deviation from upstream, which has no
    softening and therefore returns ``inf`` for coincident bodies.
    """

    delta = positions[None, :, :] - positions[:, None, :]
    distance_sq = np.einsum("ijk,ijk->ij", delta, delta) + SOFTENING_LENGTH**2
    inverse_cube = distance_sq**-1.5
    np.fill_diagonal(inverse_cube, 0.0)  # no self-gravity
    weights = masses[None, :] * inverse_cube
    return G * np.einsum("ij,ijk->ik", weights, delta)


def _yoshida4_step(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """One Yoshida 4th-order symplectic step, staged exactly as upstream.

    ``p += c_i dt v; a = accel(p); v += d_i dt a`` for the first three stages,
    then a final ``p += c_4 dt v`` with no trailing velocity kick.
    """

    position = positions
    velocity = velocities
    for stage in range(3):
        position = position + YOSHIDA4_C[stage] * dt * velocity
        acceleration = _gravitational_acceleration(position, masses)
        velocity = velocity + YOSHIDA4_D[stage] * dt * acceleration
    position = position + YOSHIDA4_C[3] * dt * velocity
    return position, velocity


def _initial_body_state() -> tuple[np.ndarray, np.ndarray]:
    """Barycentric initial state of the massive bodies.

    A hierarchical construction: the two companions are placed on Keplerian
    relative orbits around their respective parents, then the whole system is
    shifted so that the centre of mass sits at the origin and the total momentum
    is exactly zero.  That keeps the camera target static and avoids a drifting
    scene while every body still moves.
    """

    core_mass = _CORE.mass
    alpha_mass = _COMPANION_ALPHA.mass
    beta_mass = _COMPANION_BETA.mass
    inner_mass = core_mass + alpha_mass
    total_mass = inner_mass + beta_mass

    alpha_relative_position, alpha_relative_velocity = _kepler_state_rows(
        *_ALPHA_ORBIT, mu=G * inner_mass
    )
    beta_relative_position, beta_relative_velocity = _kepler_state_rows(
        *_BETA_ORBIT, mu=G * total_mass
    )

    # Beta is measured from the inner-pair barycentre; the inner-pair barycentre
    # recoils so the total momentum vanishes.
    inner_barycentre_position = -(beta_mass / total_mass) * beta_relative_position[0]
    inner_barycentre_velocity = -(beta_mass / total_mass) * beta_relative_velocity[0]

    core_position = (
        inner_barycentre_position
        - (alpha_mass / inner_mass) * alpha_relative_position[0]
    )
    alpha_position = (
        inner_barycentre_position
        + (core_mass / inner_mass) * alpha_relative_position[0]
    )
    beta_position = inner_barycentre_position + beta_relative_position[0]

    core_velocity = (
        inner_barycentre_velocity
        - (alpha_mass / inner_mass) * alpha_relative_velocity[0]
    )
    alpha_velocity = (
        inner_barycentre_velocity
        + (core_mass / inner_mass) * alpha_relative_velocity[0]
    )
    beta_velocity = inner_barycentre_velocity + beta_relative_velocity[0]

    positions = np.stack([core_position, alpha_position, beta_position])
    velocities = np.stack([core_velocity, alpha_velocity, beta_velocity])
    return positions, velocities


_INITIAL_POSITIONS, _INITIAL_VELOCITIES = _initial_body_state()

# Append-only frame cache: ``_STATE_CACHE[k]`` is the state after ``k`` steps.
_STATE_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {
    0: (_INITIAL_POSITIONS, _INITIAL_VELOCITIES)
}
_LAST_CACHED_FRAME = 0
_CACHE_LOCK = threading.Lock()


def _body_state(frame: int) -> tuple[np.ndarray, np.ndarray]:
    """Massive-body state at ``frame``, integrating forward from the cache tail.

    The cache is extended in place, one fixed ``SIM_DT`` step at a time, so the
    integration path never depends on the order in which times are requested and
    repeated queries cost a dictionary lookup.
    """

    global _LAST_CACHED_FRAME
    frame = int(min(max(int(frame), 0), MAX_CACHED_FRAME))
    with _CACHE_LOCK:
        while _LAST_CACHED_FRAME < frame:
            position, velocity = _STATE_CACHE[_LAST_CACHED_FRAME]
            position, velocity = _yoshida4_step(position, velocity, _BODY_MASSES, SIM_DT)
            _LAST_CACHED_FRAME += 1
            _STATE_CACHE[_LAST_CACHED_FRAME] = (position, velocity)
        return _STATE_CACHE[frame]


def _body_position_history(frame: int, count: int) -> np.ndarray:
    """Positions of the massive bodies over the last ``count`` frames.

    Returns an ``(available, n_bodies, 3)`` array ordered oldest to newest.  The
    history is read straight out of the append-only cache, so this is cheap and
    deterministic.
    """

    _body_state(frame)  # make sure the cache is warm
    first = max(0, int(frame) - int(count) + 1)
    frames = range(first, int(frame) + 1)
    return np.stack([_STATE_CACHE[index][0] for index in frames])


def _frame_index(t: float) -> int:
    """Animation frame index for a time in seconds; clamped to the cache window."""

    return int(min(max(int(round(t * FPS)), 0), MAX_CACHED_FRAME))


# ---------------------------------------------------------------------------
# Vessel kinematics
# ---------------------------------------------------------------------------


def _vessel_states(
    vessel: _Vessel,
    times: np.ndarray,
    primary_position: np.ndarray,
    primary_velocity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form vessel state at one or more animation times.

    The mean anomaly advances at the physical mean motion scaled by
    :data:`TIME_SCALE`, so the phase is physically correct for 60 s per frame;
    the node/apsis rates and the inclination "breathing" term are the documented
    visual amplification of third-body precession.
    """

    times = np.atleast_1d(np.asarray(times, dtype=np.float64))
    mean_motion = math.sqrt(MU_PRIMARY / vessel.semi_major_axis**3) * TIME_SCALE

    inclination = vessel.inclination + vessel.inclination_amplitude * np.sin(
        vessel.inclination_frequency * times + vessel.inclination_phase
    )
    ascending_node = vessel.ascending_node + vessel.node_rate * times
    argument_of_periapsis = vessel.argument_of_periapsis + vessel.apsis_rate * times
    mean_anomaly = vessel.mean_anomaly + mean_motion * times

    relative_position, relative_velocity = _kepler_state_rows(
        vessel.semi_major_axis,
        vessel.eccentricity,
        inclination,
        ascending_node,
        argument_of_periapsis,
        mean_anomaly,
        MU_PRIMARY,
    )
    return (
        primary_position[None, :] + relative_position,
        primary_velocity[None, :] + relative_velocity,
    )


# ---------------------------------------------------------------------------
# Mesh assembly helpers
# ---------------------------------------------------------------------------


class _MeshBuilder:
    """Accumulates point/edge/part chunks with automatic index offsets."""

    def __init__(self) -> None:
        self._points: list[np.ndarray] = []
        self._edges: list[np.ndarray] = []
        self._parts: list[np.ndarray] = []
        self._offset = 0

    def add(self, points: np.ndarray, edges: np.ndarray | None, part_id: int) -> None:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        count = len(points)
        if count == 0:
            return
        self._points.append(points)
        if edges is not None and len(edges):
            local = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
            self._edges.append(local + self._offset)
        self._parts.append(np.full(count, int(part_id), dtype=np.int64))
        self._offset += count

    def finish(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._points:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 2), dtype=np.int64),
                np.zeros(0, dtype=np.int64),
            )
        points = np.concatenate(self._points, axis=0)
        edges = (
            np.concatenate(self._edges, axis=0)
            if self._edges
            else np.zeros((0, 2), dtype=np.int64)
        )
        parts = np.concatenate(self._parts, axis=0)
        return points, edges, parts


def _closed_polyline_edges(count: int) -> np.ndarray:
    """Edges of a closed polyline through ``count`` points."""

    if count < 2:
        return np.zeros((0, 2), dtype=np.int64)
    index = np.arange(count, dtype=np.int64)
    return np.stack([index, (index + 1) % count], axis=1)


def _path_edges(count: int) -> np.ndarray:
    """Edges of an open polyline through ``count`` points."""

    if count < 2:
        return np.zeros((0, 2), dtype=np.int64)
    index = np.arange(count - 1, dtype=np.int64)
    return np.stack([index, index + 1], axis=1)


def _cross_marker(center: np.ndarray, arm: float) -> tuple[np.ndarray, np.ndarray]:
    """Seven-point, six-edge 3-axis cross marker around ``center``."""

    offsets = arm * np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    points = center[None, :] + offsets
    edges = np.array(
        [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6]],
        dtype=np.int64,
    )
    return points, edges


# ---------------------------------------------------------------------------
# The model callback
# ---------------------------------------------------------------------------


def _validate_positive(value: Any, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a positive finite float, got {value!r}")
    return result


def _validate_finite(value: Any, name: str) -> float:
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def model_fn(resolution: float, t: float) -> dict[str, np.ndarray]:
    """Build the orbital-cluster scene at animation time ``t``.

    The scene is fully deterministic: for fixed ``(resolution, t)`` every array is
    bit-identical, and the animation is a pure function of ``t`` (no accumulating
    state, no RNG).

    Args:
        resolution: Positive point-budget multiplier (``1.0``, ``1.35``, ``2.0``,
            ``2.7``, ``4.0``, ``5.4``, ...).  It scales the Kepler ring and spoke
            sample counts; everything else (markers, trails) is resolution
            independent.
        t: Animation time in seconds, sampled as ``frame / FPS``.  Massive bodies
            advance ``SIM_DT`` physical seconds per frame; vessels are evaluated
            in closed form.

    Returns:
        Mapping with:

        * ``points`` -- ``(N, 3)`` float64, view-space (SI scaled by
          :data:`VISUAL_SCALING_FACTOR`).
        * ``edges`` -- ``(M, 2)`` int64, indices into ``points``; no self loops
          and no repeated (unordered) pairs.
        * ``part_ids`` -- ``(N,)`` int64 in ``range(PART_COUNT)``; rings, spokes,
          trails, body markers and barycentre markers live in distinct parts.
        * ``scalars`` -- ``(N,)`` float64 in ``[0, 1]``: normalised distance from
          the primary, usable as a per-vertex intensity channel.
    """

    resolution = _validate_positive(resolution, "resolution")
    t = _validate_finite(t, "t")

    ring_count = ring_sample_count(resolution)
    spoke_count = spoke_sample_count(resolution)

    frame = _frame_index(t)
    body_position, body_velocity = _body_state(frame)
    primary_position = body_position[0]
    primary_velocity = body_velocity[0]

    trail_points = int(min(TRAIL_MAX_POINTS, 2 + frame))
    body_trail_points = int(min(TRAIL_MAX_POINTS, 1 + frame))

    builder = _MeshBuilder()

    # One closed Kepler ring and four radial spokes per vessel.
    for vessel in _VESSELS:
        current_position, current_velocity = _vessel_states(
            vessel, np.array([t]), primary_position, primary_velocity
        )
        elements = kepler_elements(
            current_position[0] - primary_position,
            current_velocity[0] - primary_velocity,
            MU_PRIMARY,
        )
        if not elements.valid:
            continue

        ring = _ring_points_at(
            elements, np.linspace(0.0, _TWO_PI, ring_count, endpoint=False)
        ) + primary_position[None, :]
        builder.add(ring, _closed_polyline_edges(ring_count), vessel.part)

        # Spokes run to periapsis (nu = 0), apoapsis (nu = pi), the ascending
        # node (u = 0  -> nu = -argp) and the descending node (u = pi).
        spoke_anomalies = (
            0.0,
            math.pi,
            -elements.argument_of_periapsis,
            math.pi - elements.argument_of_periapsis,
        )
        for anomaly in spoke_anomalies:
            tip = (
                _ring_points_at(elements, np.array([anomaly]))[0] + primary_position
            )
            fraction = np.linspace(0.0, 1.0, spoke_count)[:, None]
            spoke = (
                primary_position[None, :]
                + fraction * (tip - primary_position)[None, :]
            )
            builder.add(spoke, _path_edges(spoke_count), PART_SPOKES)

    # 3-axis cross markers for the massive bodies.
    for body, position in zip(_BODIES, body_position):
        marker, marker_edges = _cross_marker(position, _MARKER_ARM)
        builder.add(marker, marker_edges, body.part)

    # Vessel motion trails: closed-form history, newest sample first.
    trail_times = t - np.arange(trail_points, dtype=np.float64) / FPS
    for vessel in _VESSELS:
        history, _ = _vessel_states(
            vessel, trail_times, primary_position, primary_velocity
        )
        builder.add(history, _path_edges(trail_points), PART_VESSEL_TRAILS)

    # Massive-body trails come from the integration cache (oldest sample first).
    body_history = _body_position_history(frame, body_trail_points)
    for index in range(body_history.shape[1]):
        trail = body_history[:, index, :]
        builder.add(trail, _path_edges(trail.shape[0]), PART_BODY_TRAILS)

    # Barycentre crosses: the system barycentre (fixed at the origin) and the
    # moving core/alpha pair barycentre.
    origin = np.zeros(3, dtype=np.float64)
    pair_barycentre = (
        _CORE.mass * body_position[0] + _COMPANION_ALPHA.mass * body_position[1]
    ) / (_CORE.mass + _COMPANION_ALPHA.mass)
    crosses = (
        (origin, _BARYCENTRE_ARM),
        (pair_barycentre, 0.5 * _BARYCENTRE_ARM),
    )
    for centre, arm in crosses:
        marker, marker_edges = _cross_marker(centre, arm)
        builder.add(marker, marker_edges, PART_BARYCENTRE)

    points, edges, part_ids = builder.finish()
    points = points * VISUAL_SCALING_FACTOR

    primary_view = primary_position * VISUAL_SCALING_FACTOR
    radial = np.linalg.norm(points - primary_view[None, :], axis=1)
    largest = float(radial.max()) if radial.size else 0.0
    scalars = radial / largest if largest > 0.0 else np.zeros_like(radial)
    np.clip(scalars, 0.0, 1.0, out=scalars)

    return {
        "points": points,
        "edges": edges,
        "part_ids": part_ids,
        "scalars": scalars,
    }
