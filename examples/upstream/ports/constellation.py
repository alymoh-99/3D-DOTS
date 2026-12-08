"""Walker-Delta constellation with live inter-satellite links.

Adapted reduction of `satellogic/orbit-predictor
<https://github.com/satellogic/orbit-predictor>`_ (MIT, Copyright (c)
2017-2020 Satellogic SA).  The verbatim upstream license is saved next to this
port as :data:`LICENSE_FILE`.

This module is *not* a wrapper around upstream: it re-implements its pure-NumPy
astrodynamics so that a viewer can draw a large, deterministic scene without
``sgp4``, ``requests``, TLE downloading, Numba, or any network access.

What this port produces
-----------------------
A geocentric, kilometre-scale scene made only of vertices and edges:

* a latitude/longitude wireframe Earth (part ``0``) that turns with GMST,
* a Walker-Delta shell of ``P`` orbital planes x ``S`` satellites, one vertex
  part per plane (parts ``1 .. P``) so the plane structure reads at a glance,
* one closed orbit ring per satellite (same plane part), a short trail per
  satellite, and radial spokes to the first satellite of each plane,
* **live inter-satellite links (ISLs)**: every satellite pair closer than
  :data:`ISL_MAX_KM` is joined by an edge, recomputed from the ``(N, N, 3)``
  distance tensor *every frame*.  The link topology therefore changes as the
  constellation drifts, which is the point of the port.

Upstream maths that was kept (formulas and names are cited in the function
docstrings)
-------------------------------------------------------------------------
* ``angles.M_to_E`` / ``angles.E_to_ta``: Newton solution of Kepler's equation
  and the eccentric -> true anomaly conversion.
* ``keplerian.coe2rv``: classical orbital elements -> ECI position/velocity.
* ``predictors.numerical.pkepler``: the J2 secular rates of Vallado's
  Algorithm 64 -- the propagation is affine in time, so any ``t`` can be
  evaluated in closed form with no accumulated integration error.
* ``coordinate_systems.eci_to_ecef`` / ``ecef_to_eci`` and
  ``geodetic_to_ecef`` / ``ecef_to_llh``: the Earth rotation and geodetic
  placement used for the graticule and the ground-station pins.
* Upstream's Walker-plane construction (``sun_sync_plane_constellation`` and
  ``repeating_ground_track_sma`` are its constellation helpers): the
  right-ascension and mean-anomaly phasing implemented in
  :func:`walker_delta`.

Deliberate reductions and deviations
------------------------------------
* ``sgp4`` propagation, TLE fetching/parsing, ``requests``, caching and all
  datetime/ground-track machinery are dropped.  The constellation is a fixed,
  static Walker-Delta shell instead of a TLE catalogue.
* The upstream code builds tuples and loops over satellites; here every
  satellite is an element of a ``(P*S,)`` array and all geometry is
  vectorised.
* J2 is the only perturbation, kept secular exactly as upstream's ``pkepler``.
* The WGS-84 ellipsoid is used for ground-station placement; the ECEF->geodetic
  inversion is the usual Bowring approximation (documented as such) rather than
  an iterative solution.
* A GMST linear model (``OMEGA_E * t`` from an arbitrary epoch) replaces
  ``sgp4.propagation.gstime`` so the scene needs no Julian-date plumbing.
* Satellites carry tiny per-slot altitude offsets (real constellations keep
  such slots to avoid coincident ground tracks).  They make the eight rings of
  one plane very slightly distinct and add a slow within-plane drift on top of
  the ISL churn, which already comes from the inclined orbital motion itself.
* The scene time ``t`` is normalised: one unit is :data:`TIME_SPAN_S` seconds,
  which is about one orbit at the chosen altitude.  The maths remains exact for
  any real ``t``.

All units are kilometres, seconds and radians unless a name says otherwise.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Attribution / contract metadata
# ---------------------------------------------------------------------------

NAME = "constellation"
TITLE = "Walker constellation with live inter-satellite links"
UPSTREAM = "https://github.com/satellogic/orbit-predictor"
UPSTREAM_AUTHORS = "Satellogic SA"
UPSTREAM_LICENSE = "MIT"
LICENSE_FILE = "licenses/orbit-predictor-LICENSE.txt"
ADAPTED_NOTES = """\
Reimplemented (pure NumPy, vectorised) from satellogic/orbit-predictor:
Kepler's equation solver (angles.M_to_E), eccentric->true anomaly conversion
(angles.E_to_ta, atan2 form), classical elements -> ECI position/velocity
(keplerian.coe2rv), J2 secular rates from Vallado Algorithm 64
(predictors/numerical.pkepler), ECI<->ECEF rotation with GMST
(coordinate_systems.eci_to_ecef / ecef_to_eci), WGS-84 geodetic <-> ECEF
placement (coordinate_systems.geodetic_to_ecef / ecef_to_llh), and the Walker
plane phasing that upstream's constellation helpers use.

Dropped: sgp4 / SGP4 propagation, TLE download and parsing, requests and all
network I/O, Numba, datetime and Julian-date plumbing, visibility/ground-track
prediction, eclipse geometry.

Deviations: a fixed static Walker-Delta shell replaces the TLE catalogue; GMST
is a linear model from an arbitrary epoch; the ECEF->geodetic inversion is the
Bowring approximation rather than an iterative solve; per-slot altitude offsets
keep the rings of one plane from being exactly coincident; the propagation
itself remains the upstream closed-form affine-in-time J2 model.
"""

FRAME_COUNT = 96
FPS = 30.0

# ---------------------------------------------------------------------------
# Physical constants (upstream orbit_predictor/constants.py, WGS-84)
# ---------------------------------------------------------------------------

MU = 398600.5  # km^3 / s^2, standard gravitational parameter
R_E = 6378.137  # km, WGS-84 equatorial radius
J2 = 0.00108262998905  # dimensionless, WGS-84 second zonal harmonic
OMEGA_E = 7.292115e-5  # rad / s, Earth rotation rate

FLATTENING = 1.0 / 298.257223563  # WGS-84 flattening
R_P = R_E * (1.0 - FLATTENING)  # km, polar radius (~6356.752 km)

# ---------------------------------------------------------------------------
# Scene design constants
# ---------------------------------------------------------------------------

ALTITUDE_KM = 550.0  # mean constellation altitude
INCLINATION = math.radians(53.0)  # Walker-Delta inclination
WALKER_PHASING = 1  # F in the Walker-Delta notation
ECCENTRICITY = 0.0015  # small but non-zero: rings are gently elliptical
SLOT_ALTITUDE_STEP_KM = 2.0  # altitude offset between slots of one plane
TIME_SPAN_S = 5400.0  # wall-clock seconds represented by t = 1.0
TRAIL_SEGMENTS = 4  # trailing samples drawn behind every satellite
TRAIL_STEP_S = TIME_SPAN_S * 0.012  # temporal spacing of trail samples
ISL_MAX_KM = 5350.0  # max range of an inter-satellite link
GROUND_STATION_TICK_KM = 180.0  # height of the ground-station marker tick

GROUND_STATIONS: tuple[tuple[str, float, float], ...] = (
    ("Cairo", 30.04, 31.24),
    ("Sydney", -33.87, 151.21),
    ("Tokyo", 35.68, 139.69),
    ("Rio de Janeiro", -22.91, -43.17),
    ("Nairobi", -1.29, 36.82),
    ("Denver", 39.74, -104.99),
)

# Graticule density at resolution 1.0 (scaled by sqrt(resolution)).
_BASE_MERIDIANS = 16
_BASE_PARALLELS = 9
_BASE_LAT_SEGMENTS = 48
_BASE_LON_SEGMENTS = 96
_BASE_PLANES = 6
_BASE_SATS_PER_PLANE = 8
_BASE_RING_SAMPLES = 48
_MAX_RESOLUTION = 6.0  # cap the sqrt scaling to keep the O(N^2) ISL test small

# ---------------------------------------------------------------------------
# Angles and Kepler's equation (upstream angles.py)
# ---------------------------------------------------------------------------


def M_to_E(M: Any, ecc: Any, rel_tol: float = 1e-15, max_iter: int = 80) -> np.ndarray:
    """Eccentric anomaly from mean anomaly by Newton iteration.

    This is upstream :func:`orbit_predictor.angles.M_to_E` (Vallado 2007,
    p. 73): start at ``E = M`` and iterate

    .. math:: E_{n+1} = E_n + \\frac{M - E_n + e\\sin E_n}{1 - e\\cos E_n}

    until the relative correction is below ``rel_tol`` (default ``1e-15``) or
    the correction is exactly zero.

    Parameters
    ----------
    M : array_like
        Mean anomaly (rad).  Arrays are fully supported and broadcast with
        ``ecc``.
    ecc : array_like
        Eccentricity, ``0 <= ecc < 1``.
    rel_tol : float, optional
        Relative convergence tolerance applied to the Newton correction,
        ``|dE| <= rel_tol * max(1, |E|)``.  The ``max`` makes the criterion
        well defined near ``E = 0``.
    max_iter : int, optional
        Safety limit on the iteration count.

    Returns
    -------
    numpy.ndarray
        Eccentric anomaly (rad), same broadcast shape as the inputs.

    Notes
    -----
    Newton iteration is performed on the mean anomaly reduced to
    ``[-pi, pi)``.  This is a numerical refinement over upstream (which starts
    from the un-reduced ``M``) and keeps full precision after many orbital
    revolutions.  The final eccentric anomaly is then placed on the same
    ``2*pi`` branch as the input, so ``E - e sin E = M`` holds directly and the
    result matches upstream's branch choice.
    """
    mean_anomaly = np.asarray(M, dtype=np.float64)
    e = np.asarray(ecc, dtype=np.float64)

    if np.any(~np.isfinite(mean_anomaly)) or np.any(~np.isfinite(e)):
        raise ValueError("mean anomaly and eccentricity must be finite")
    if np.any((e < 0.0) | (e >= 1.0)):
        raise ValueError("eccentricity must satisfy 0 <= ecc < 1")

    M_red = np.remainder(mean_anomaly + math.pi, 2.0 * math.pi) - math.pi
    E = M_red.copy()
    for _ in range(max_iter):
        sin_E = np.sin(E)
        cos_E = np.cos(E)
        # f = E - e sin E - M,  f' = 1 - e cos E; upstream writes this as
        # E_new = E + (M - E + e sin E) / (1 - e cos E).
        dE = (E - e * sin_E - M_red) / (1.0 - e * cos_E)
        E = E - dE
        if np.all(np.abs(dE) <= rel_tol * np.maximum(1.0, np.abs(E))):
            break
    # Put the solution on the same 2*pi branch as the input, like upstream
    # (which starts from E = M), so that E - e sin E = M directly.
    turns = np.round((mean_anomaly - M_red) / (2.0 * math.pi))
    return E + 2.0 * math.pi * turns


def nu_from_E(E: Any, ecc: Any) -> np.ndarray:
    """True anomaly from eccentric anomaly (upstream ``angles.E_to_ta``).

    Uses the quadrant-safe ``atan2`` form

    .. math:: \\nu = 2\\operatorname{atan2}\\left(
        \\sqrt{1+e}\\sin\\frac{E}{2},
        \\sqrt{1-e}\\cos\\frac{E}{2}\\right),

    which is equivalent to upstream's ``2 atan(sqrt((1+e)/(1-e)) tan(E/2))``
    but avoids the ``tan(E/2)`` singularity at ``E = pi``.

    Parameters
    ----------
    E : array_like
        Eccentric anomaly (rad).
    ecc : array_like
        Eccentricity, ``0 <= ecc < 1``.

    Returns
    -------
    numpy.ndarray
        True anomaly (rad) in ``(-pi, pi]``.
    """
    eccentric_anomaly = np.asarray(E, dtype=np.float64)
    e = np.asarray(ecc, dtype=np.float64)
    return 2.0 * np.arctan2(
        np.sqrt(1.0 + e) * np.sin(0.5 * eccentric_anomaly),
        np.sqrt(1.0 - e) * np.cos(0.5 * eccentric_anomaly),
    )


def M_to_nu(M: Any, ecc: Any, rel_tol: float = 1e-15) -> np.ndarray:
    """True anomaly from mean anomaly (upstream ``angles.M_to_ta``).

    Parameters
    ----------
    M : array_like
        Mean anomaly (rad).
    ecc : array_like
        Eccentricity, ``0 <= ecc < 1``.
    rel_tol : float, optional
        Relative tolerance forwarded to :func:`M_to_E`.

    Returns
    -------
    numpy.ndarray
        True anomaly (rad).
    """
    return nu_from_E(M_to_E(M, ecc, rel_tol=rel_tol), ecc)


# ---------------------------------------------------------------------------
# Classical elements <-> ECI (upstream keplerian.py)
# ---------------------------------------------------------------------------


def _coe_position(a: Any, ecc: Any, inc: Any, raan: Any, argp: Any, ta: Any) -> np.ndarray:
    """ECI position (km) from classical orbital elements; internal helper.

    Implements the explicit form of upstream ``keplerian.coe2rv``:

    .. math::

        p &= a(1-e^2), \\qquad r = p / (1 + e\\cos\\nu), \\qquad u = \\omega+\\nu \\\\
        x &= r(\\cos\\Omega\\cos u - \\sin\\Omega\\sin u\\cos i) \\\\
        y &= r(\\sin\\Omega\\cos u + \\cos\\Omega\\sin u\\cos i) \\\\
        z &= r\\sin u\\sin i

    All inputs broadcast; the return shape is ``broadcast_shape + (3,)``.
    """
    a_arr = np.asarray(a, dtype=np.float64)
    e = np.asarray(ecc, dtype=np.float64)
    inc_arr = np.asarray(inc, dtype=np.float64)
    raan_arr = np.asarray(raan, dtype=np.float64)
    argp_arr = np.asarray(argp, dtype=np.float64)
    ta_arr = np.asarray(ta, dtype=np.float64)

    p = a_arr * (1.0 - e * e)
    r = p / (1.0 + e * np.cos(ta_arr))
    u = argp_arr + ta_arr

    cos_u = np.cos(u)
    sin_u = np.sin(u)
    cos_raan = np.cos(raan_arr)
    sin_raan = np.sin(raan_arr)
    cos_inc = np.cos(inc_arr)
    sin_inc = np.sin(inc_arr)

    x = r * (cos_raan * cos_u - sin_raan * sin_u * cos_inc)
    y = r * (sin_raan * cos_u + cos_raan * sin_u * cos_inc)
    z = r * sin_u * sin_inc
    return np.stack((x, y, z), axis=-1)


def coe2rv(
    a: Any,
    ecc: Any,
    inc: Any,
    raan: Any,
    argp: Any,
    ta: Any,
    mu: float = MU,
) -> tuple[np.ndarray, np.ndarray]:
    """Classical orbital elements to ECI position and velocity.

    Vectorised reimplementation of upstream ``keplerian.coe2rv``.  Upstream
    rotates the perifocal state through three axes; this module evaluates the
    resulting closed-form expressions directly (same numbers, no temporary
    3x3 matrices).

    Parameters
    ----------
    a : array_like
        Semi-major axis (km).
    ecc : array_like
        Eccentricity, ``0 <= ecc < 1``.
    inc : array_like
        Inclination (rad).
    raan : array_like
        Right ascension of the ascending node (rad).
    argp : array_like
        Argument of perigee (rad).
    ta : array_like
        True anomaly (rad).
    mu : float, optional
        Gravitational parameter (km^3 / s^2); defaults to :data:`MU`.

    Returns
    -------
    position : numpy.ndarray
        ECI position (km), shape ``broadcast_shape + (3,)``.
    velocity : numpy.ndarray
        ECI velocity (km / s), same shape as ``position``.
    """
    a_arr = np.asarray(a, dtype=np.float64)
    e = np.asarray(ecc, dtype=np.float64)
    ta_arr = np.asarray(ta, dtype=np.float64)
    argp_arr = np.asarray(argp, dtype=np.float64)
    raan_arr = np.asarray(raan, dtype=np.float64)
    inc_arr = np.asarray(inc, dtype=np.float64)

    position = _coe_position(a_arr, e, inc_arr, raan_arr, argp_arr, ta_arr)

    # Perifocal velocity, then the same R3(raan) R1(inc) R3(argp) rotation.
    p = a_arr * (1.0 - e * e)
    v_scale = np.sqrt(mu / p)
    sin_ta = np.sin(ta_arr)
    cos_ta = np.cos(ta_arr)
    vx_pqw = -sin_ta * v_scale
    vy_pqw = (e + cos_ta) * v_scale

    cos_w = np.cos(argp_arr)
    sin_w = np.sin(argp_arr)
    cos_raan = np.cos(raan_arr)
    sin_raan = np.sin(raan_arr)
    cos_inc = np.cos(inc_arr)
    sin_inc = np.sin(inc_arr)

    # Components of R3(argp) applied to the perifocal velocity, i.e. the
    # velocity expressed in the orbital-plane (PQW rotated) frame.
    vx_w = cos_w * vx_pqw - sin_w * vy_pqw
    vy_w = sin_w * vx_pqw + cos_w * vy_pqw

    vx = cos_raan * vx_w - sin_raan * cos_inc * vy_w
    vy = sin_raan * vx_w + cos_raan * cos_inc * vy_w
    vz = sin_inc * vy_w

    velocity = np.stack((vx, vy, vz), axis=-1)
    return position, velocity


# ---------------------------------------------------------------------------
# J2 secular propagation (upstream predictors/numerical.py::pkepler)
# ---------------------------------------------------------------------------


def mean_motion(a: Any) -> np.ndarray:
    """Keplerian mean motion ``n = sqrt(MU / a^3)`` in rad / s."""
    return np.sqrt(MU / np.asarray(a, dtype=np.float64) ** 3)


def j2_rates(a: Any, ecc: Any, inc: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Secular J2 rates of the node, perigee and mean anomaly.

    Exactly the rates used by upstream ``predictors.numerical.pkepler``
    (Vallado, Algorithm 64) with
    ``n = sqrt(MU/a^3)``, ``p = a(1-e^2)`` and
    ``k = 3 n R_E^2 J2 / (4 p^2)``:

    .. math::

        \\dot\\Omega &= -2k\\cos i \\\\
        \\dot\\omega &= k(4 - 5\\sin^2 i) \\\\
        \\dot M &= n + k(2 - 3\\sin^2 i)\\sqrt{1-e^2}

    Parameters
    ----------
    a : array_like
        Semi-major axis (km).
    ecc : array_like
        Eccentricity.
    inc : array_like
        Inclination (rad).

    Returns
    -------
    raan_dot, argp_dot, mean_anomaly_dot : tuple of numpy.ndarray
        Secular rates in rad / s.  For a prograde orbit
        (``cos(inc) > 0``) ``raan_dot`` is negative, i.e. the node regresses.
    """
    a_arr = np.asarray(a, dtype=np.float64)
    e = np.asarray(ecc, dtype=np.float64)
    inc_arr = np.asarray(inc, dtype=np.float64)

    n = np.sqrt(MU / a_arr**3)
    p = a_arr * (1.0 - e * e)
    k = 3.0 * n * R_E**2 * J2 / (4.0 * p**2)

    sin_inc = np.sin(inc_arr)
    cos_inc = np.cos(inc_arr)

    raan_dot = -2.0 * k * cos_inc
    argp_dot = k * (4.0 - 5.0 * sin_inc**2)
    mean_anomaly_dot = n + k * (2.0 - 3.0 * sin_inc**2) * np.sqrt(1.0 - e * e)
    return raan_dot, argp_dot, mean_anomaly_dot


def propagate_j2(
    a: Any,
    ecc: Any,
    inc: Any,
    raan: Any,
    argp: Any,
    mean_anomaly: Any,
    t: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate the J2-secular elements by ``t`` seconds.

    The upstream ``pkepler`` rates are constants for a given orbit, so the
    updated elements are affine in ``t``: no integration and no accumulated
    error.  This is the single source of time dependence in the scene.

    Parameters
    ----------
    a, ecc, inc : array_like
        Semi-major axis (km), eccentricity and inclination (rad).
    raan, argp, mean_anomaly : array_like
        Osculating angles at ``t = 0`` (rad).
    t : array_like
        Elapsed time (s); may be negative.

    Returns
    -------
    raan, argp, mean_anomaly : tuple of numpy.ndarray
        Elements at time ``t`` (rad).
    """
    raan_dot, argp_dot, mean_anomaly_dot = j2_rates(a, ecc, inc)
    t_arr = np.asarray(t, dtype=np.float64)
    return (
        np.asarray(raan, dtype=np.float64) + raan_dot * t_arr,
        np.asarray(argp, dtype=np.float64) + argp_dot * t_arr,
        np.asarray(mean_anomaly, dtype=np.float64) + mean_anomaly_dot * t_arr,
    )


# ---------------------------------------------------------------------------
# Earth rotation, geodetic placement (upstream coordinate_systems.py)
# ---------------------------------------------------------------------------


def gmst(t: Any, gmst0: float = 0.0) -> np.ndarray:
    """Greenwich mean sidereal time (rad) from a linear Earth-rotation model.

    Upstream obtains GMST from ``sgp4.propagation.gstime``; this port has no
    Julian dates, so it uses the same physical rate from an arbitrary epoch:

    .. math:: \\theta(t) = \\theta_0 + \\Omega_E t

    Parameters
    ----------
    t : array_like
        Seconds since the arbitrary epoch.
    gmst0 : float, optional
        Sidereal angle at ``t = 0`` (rad).

    Returns
    -------
    numpy.ndarray
        GMST wrapped to ``[0, 2*pi)``.
    """
    return np.remainder(gmst0 + OMEGA_E * np.asarray(t, dtype=np.float64), 2.0 * math.pi)


def _rotate_theta(points: Any, theta: Any) -> np.ndarray:
    """Attach a trailing axis to ``theta`` so it broadcasts against ``(..., 3)``."""
    points_arr = np.asarray(points, dtype=np.float64)
    theta_arr = np.asarray(theta, dtype=np.float64)
    for _ in range(points_arr.ndim - 1):
        theta_arr = theta_arr[..., None]
    return theta_arr


def eci_to_ecef(points: Any, gmst_angle: Any) -> np.ndarray:
    """Rotate ECI coordinates into ECEF (upstream ``eci_to_ecef``).

    Upstream applies the passive rotation

    .. math::

        X_{ecef} &= X_{eci}\\cos\\theta + Y_{eci}\\sin\\theta \\\\
        Y_{ecef} &= -X_{eci}\\sin\\theta + Y_{eci}\\cos\\theta \\\\
        Z_{ecef} &= Z_{eci}

    Parameters
    ----------
    points : array_like
        ECI coordinates, shape ``(..., 3)``.
    gmst_angle : array_like
        GMST (rad); a scalar or an array whose shape matches the leading
        dimensions of ``points``.

    Returns
    -------
    numpy.ndarray
        ECEF coordinates, same shape as ``points``.
    """
    points_arr = np.asarray(points, dtype=np.float64)
    cos_t = np.cos(_rotate_theta(points_arr, gmst_angle))
    sin_t = np.sin(_rotate_theta(points_arr, gmst_angle))
    x = points_arr[..., 0] * cos_t + points_arr[..., 1] * sin_t
    y = -points_arr[..., 0] * sin_t + points_arr[..., 1] * cos_t
    z = points_arr[..., 2]
    return np.stack((x, y, z), axis=-1)


def ecef_to_eci(points: Any, gmst_angle: Any) -> np.ndarray:
    """Rotate ECEF coordinates into ECI (inverse of :func:`eci_to_ecef`).

    .. math::

        X_{eci} &= X_{ecef}\\cos\\theta - Y_{ecef}\\sin\\theta \\\\
        Y_{eci} &= X_{ecef}\\sin\\theta + Y_{ecef}\\cos\\theta \\\\
        Z_{eci} &= Z_{ecef}

    Parameters
    ----------
    points : array_like
        ECEF coordinates, shape ``(..., 3)``.
    gmst_angle : array_like
        GMST (rad).

    Returns
    -------
    numpy.ndarray
        ECI coordinates, same shape as ``points``.
    """
    points_arr = np.asarray(points, dtype=np.float64)
    cos_t = np.cos(_rotate_theta(points_arr, gmst_angle))
    sin_t = np.sin(_rotate_theta(points_arr, gmst_angle))
    x = points_arr[..., 0] * cos_t - points_arr[..., 1] * sin_t
    y = points_arr[..., 0] * sin_t + points_arr[..., 1] * cos_t
    z = points_arr[..., 2]
    return np.stack((x, y, z), axis=-1)


def geodetic_to_ecef(lat_deg: Any, lon_deg: Any, height_km: Any = 0.0) -> np.ndarray:
    """WGS-84 geodetic coordinates to ECEF (upstream ``geodetic_to_ecef``).

    Uses the standard ellipsoid normal

    .. math::

        N(\\phi) = \\frac{a}{\\sqrt{1 - e^2\\sin^2\\phi}},
        \\qquad e^2 = 1 - b^2/a^2

    with ``a = R_E`` and ``b = R_P``.

    Parameters
    ----------
    lat_deg : array_like
        Geodetic latitude (degrees).
    lon_deg : array_like
        Longitude (degrees).
    height_km : array_like, optional
        Height above the ellipsoid (km).

    Returns
    -------
    numpy.ndarray
        ECEF coordinates in km, shape ``broadcast_shape + (3,)``.
    """
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    height = np.asarray(height_km, dtype=np.float64)

    e2 = 1.0 - (R_P / R_E) ** 2
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    normal = R_E / np.sqrt(1.0 - e2 * sin_lat**2)

    x = (normal + height) * cos_lat * np.cos(lon)
    y = (normal + height) * cos_lat * np.sin(lon)
    z = (normal * (1.0 - e2) + height) * sin_lat
    return np.stack((x, y, z), axis=-1)


def ecef_to_geodetic(points: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ECEF to WGS-84 geodetic latitude, longitude and height.

    Bowring's closed-form inversion, as used by upstream
    ``coordinate_systems.ecef_to_llh``; it is an approximation (sub-metre for
    Earth-surface points) and is documented as such.

    Parameters
    ----------
    points : array_like
        ECEF coordinates (km), shape ``(..., 3)``.

    Returns
    -------
    lat_deg, lon_deg, height_km : tuple of numpy.ndarray
        Geodetic latitude and longitude in degrees and ellipsoidal height in
        km, with the leading shape of ``points``.
    """
    points_arr = np.asarray(points, dtype=np.float64)
    x = points_arr[..., 0]
    y = points_arr[..., 1]
    z = points_arr[..., 2]

    a = R_E
    b = R_P
    e2 = 1.0 - (b / a) ** 2
    ep2 = (a / b) ** 2 - 1.0

    p = np.hypot(x, y)
    theta = np.arctan2(z * a, p * b)
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)

    lat = np.arctan2(
        z + ep2 * b * sin_theta**3,
        p - e2 * a * cos_theta**3,
    )
    lon = np.arctan2(y, x)
    sin_lat = np.sin(lat)
    normal = a / np.sqrt(1.0 - e2 * sin_lat**2)
    # p / cos(lat) - N is singular at the poles; the following equivalent form
    # is well behaved for every point (h = p cos(lat) + z sin(lat) - N...).
    height = p * np.cos(lat) + z * sin_lat - normal * (1.0 - e2 * sin_lat**2)

    return np.degrees(lat), np.degrees(lon), height


# ---------------------------------------------------------------------------
# Walker-Delta generation
# ---------------------------------------------------------------------------


def walker_delta(
    planes: int,
    sats_per_plane: int,
    phasing: int = 1,
    *,
    inc: float = INCLINATION,
    a: float = R_E + ALTITUDE_KM,
    ecc: float = 0.0,
    raan0: float = 0.0,
    argp0: float = 0.0,
    mean_anomaly0: float = 0.0,
) -> dict[str, np.ndarray]:
    """Deterministic Walker-Delta element set.

    Implements the standard Walker-Delta phasing also used by upstream's
    constellation helpers::

        raan[p] = raan0 + 2*pi*p / planes
        M[p, s] = M0 + 2*pi*s / sats_per_plane
                       + 2*pi*phasing*p / (planes*sats_per_plane)

    Parameters
    ----------
    planes : int
        Number of orbital planes ``P``.
    sats_per_plane : int
        Number of satellites per plane ``S``.
    phasing : int, optional
        Inter-plane phasing factor ``F``.
    inc : float, optional
        Inclination (rad), shared by every satellite.
    a : float, optional
        Semi-major axis (km).
    ecc : float, optional
        Eccentricity, shared by every satellite.
    raan0, argp0, mean_anomaly0 : float, optional
        Global phase offsets (rad).

    Returns
    -------
    dict of numpy.ndarray
        Flat length ``P*S`` arrays ``"a"``, ``"ecc"``, ``"inc"``, ``"raan"``,
        ``"argp"``, ``"mean_anomaly"``, ``"plane"`` and ``"slot"``, ordered
        plane-major (plane 0 slot 0 first).
    """
    planes = int(planes)
    sats_per_plane = int(sats_per_plane)
    if planes < 1 or sats_per_plane < 1:
        raise ValueError("planes and sats_per_plane must be positive")

    plane_index = np.repeat(np.arange(planes, dtype=np.int64), sats_per_plane)
    slot_index = np.tile(np.arange(sats_per_plane, dtype=np.int64), planes)

    raan = raan0 + 2.0 * math.pi * plane_index / planes
    mean_anomaly = (
        mean_anomaly0
        + 2.0 * math.pi * slot_index / sats_per_plane
        + 2.0 * math.pi * phasing * plane_index / (planes * sats_per_plane)
    )

    count = planes * sats_per_plane
    return {
        "a": np.full(count, float(a), dtype=np.float64),
        "ecc": np.full(count, float(ecc), dtype=np.float64),
        "inc": np.full(count, float(inc), dtype=np.float64),
        "raan": raan.astype(np.float64),
        "argp": np.full(count, float(argp0), dtype=np.float64),
        "mean_anomaly": mean_anomaly.astype(np.float64),
        "plane": plane_index,
        "slot": slot_index,
    }


# ---------------------------------------------------------------------------
# Scene planning and Earth wireframe
# ---------------------------------------------------------------------------


def scene_plan(resolution: float) -> dict[str, Any]:
    """Integer layout for a given resolution.

    Counts scale as ``sqrt(resolution)`` so the default 1.0 shell is
    ``6 x 8`` satellites with 48 ring samples, while 4.0 is ``12 x 16`` with
    96 ring samples -- the same proportions as the reference design.  Scaling
    is capped at ``resolution = 6`` so the O(N^2) ISL test never sees more than
    a few hundred satellites.

    Parameters
    ----------
    resolution : float
        Positive resolution scale; the viewer's nominal range is ~1.0-5.4.

    Returns
    -------
    dict
        Plain-Python integers plus a flat ``satellite_indices`` array of the
        vertex indices that correspond to the current satellite positions.
        Those indices are useful for tests and for downstream highlighting.
    """
    try:
        resolution = float(resolution)
    except (TypeError, ValueError) as exc:
        raise ValueError("resolution must be a finite positive number") from exc
    if not math.isfinite(resolution) or resolution <= 0.0:
        raise ValueError("resolution must be a finite positive number")

    scale = math.sqrt(min(resolution, _MAX_RESOLUTION))

    planes = max(1, int(round(_BASE_PLANES * scale)))
    sats_per_plane = max(1, int(round(_BASE_SATS_PER_PLANE * scale)))
    ring_samples = max(6, int(round(_BASE_RING_SAMPLES * scale)))

    meridians = max(3, int(round(_BASE_MERIDIANS * scale)))
    parallels = max(2, int(round(_BASE_PARALLELS * scale)))
    lat_segments = max(4, int(round(_BASE_LAT_SEGMENTS * scale)))
    lon_segments = max(8, int(round(_BASE_LON_SEGMENTS * scale)))

    n_ground = len(GROUND_STATIONS)
    earth_points = meridians * (lat_segments + 1) + parallels * lon_segments
    earth_edges = meridians * lat_segments + parallels * lon_segments

    base_vertices = earth_points + 1 + 2 * n_ground  # graticule + centre + pins
    n_satellites = planes * sats_per_plane
    plane_stride = sats_per_plane * (1 + ring_samples + TRAIL_SEGMENTS)
    n_points = base_vertices + planes * plane_stride

    satellite_indices = (
        base_vertices
        + np.arange(planes, dtype=np.int64)[:, None] * plane_stride
        + np.arange(sats_per_plane, dtype=np.int64)[None, :]
    ).reshape(-1)

    n_base_edges = (
        earth_edges
        + n_ground  # one tick per station
        + planes  # one spoke per plane
        + n_satellites * ring_samples  # closed ring polylines
        + n_satellites * TRAIL_SEGMENTS  # trail chains
    )

    return {
        "resolution": resolution,
        "planes": planes,
        "sats_per_plane": sats_per_plane,
        "ring_samples": ring_samples,
        "meridians": meridians,
        "parallels": parallels,
        "lat_segments": lat_segments,
        "lon_segments": lon_segments,
        "n_ground_stations": n_ground,
        "earth_points": earth_points,
        "earth_edges": earth_edges,
        "base_vertices": base_vertices,
        "n_satellites": n_satellites,
        "plane_stride": plane_stride,
        "n_points": n_points,
        "n_base_edges": n_base_edges,
        "satellite_indices": satellite_indices,
    }


def _graticule_geometry(plan: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Wireframe Earth in ECEF (km) and its segment edges.

    The graticule is a set of meridians sampled from pole to pole and a set of
    parallels sampled around the full circle.  Each polyline segment becomes one
    edge.  Points are ordered meridians first, then parallels.
    """
    n_mer = int(plan["meridians"])
    n_par = int(plan["parallels"])
    lat_segments = int(plan["lat_segments"])
    lon_segments = int(plan["lon_segments"])

    # Meridians: fixed longitude, latitude from -pi/2 to +pi/2.
    meridian_lat = np.linspace(-0.5 * math.pi, 0.5 * math.pi, lat_segments + 1)
    meridian_lon = np.linspace(-math.pi, math.pi, n_mer, endpoint=False)
    cos_lat_m = np.cos(meridian_lat)[None, :]
    sin_lat_m = np.sin(meridian_lat)[None, :]
    cos_lon_m = np.cos(meridian_lon)[:, None]
    sin_lon_m = np.sin(meridian_lon)[:, None]

    x_m = R_E * cos_lat_m * cos_lon_m
    y_m = R_E * cos_lat_m * sin_lon_m
    z_m = np.broadcast_to(R_E * sin_lat_m, (n_mer, lat_segments + 1))

    # Parallels: fixed latitude, longitude around the full circle.
    parallel_lat = np.linspace(math.radians(-75.0), math.radians(75.0), n_par)
    parallel_lon = np.linspace(-math.pi, math.pi, lon_segments, endpoint=False)
    cos_lat_p = np.cos(parallel_lat)[:, None]
    sin_lat_p = np.sin(parallel_lat)[:, None]
    cos_lon_p = np.cos(parallel_lon)[None, :]
    sin_lon_p = np.sin(parallel_lon)[None, :]

    x_p = R_E * cos_lat_p * cos_lon_p
    y_p = R_E * cos_lat_p * sin_lon_p
    z_p = np.broadcast_to(R_E * sin_lat_p, (n_par, lon_segments))

    meridian_points = np.stack(
        (x_m.reshape(-1), y_m.reshape(-1), z_m.reshape(-1)), axis=-1
    )
    parallel_points = np.stack(
        (x_p.reshape(-1), y_p.reshape(-1), z_p.reshape(-1)), axis=-1
    )
    points = np.concatenate((meridian_points, parallel_points), axis=0)

    meridian_index = np.arange(n_mer * (lat_segments + 1), dtype=np.int64).reshape(
        n_mer, lat_segments + 1
    )
    meridian_edges = np.stack(
        (meridian_index[:, :-1].reshape(-1), meridian_index[:, 1:].reshape(-1)),
        axis=1,
    )

    parallel_offset = n_mer * (lat_segments + 1)
    parallel_index = (
        parallel_offset
        + np.arange(n_par * lon_segments, dtype=np.int64).reshape(n_par, lon_segments)
    )
    parallel_edges = np.stack(
        (parallel_index.reshape(-1), np.roll(parallel_index, -1, axis=1).reshape(-1)),
        axis=1,
    )

    edges = np.concatenate((meridian_edges, parallel_edges), axis=0)
    return points, edges


# Ground-station pins, planned once at import time (resolution independent).
_GROUND_ECEF_BASE = geodetic_to_ecef(
    np.array([station[1] for station in GROUND_STATIONS]),
    np.array([station[2] for station in GROUND_STATIONS]),
    0.0,
)
_GROUND_ECEF_TOP = geodetic_to_ecef(
    np.array([station[1] for station in GROUND_STATIONS]),
    np.array([station[2] for station in GROUND_STATIONS]),
    GROUND_STATION_TICK_KM,
)


# ---------------------------------------------------------------------------
# The scene
# ---------------------------------------------------------------------------


def model_fn(resolution: float, t: float) -> dict[str, np.ndarray]:
    """Build the constellation scene at time ``t``.

    Parameters
    ----------
    resolution : float
        Positive resolution scale; counts grow with ``sqrt(resolution)``.
    t : float
        Normalised scene time.  ``t = 1.0`` advances the propagation by
        :data:`TIME_SPAN_S` seconds (one orbit); any real value is valid,
        because every element is closed-form in ``t``.

    Returns
    -------
    dict
        ``{"points": (N, 3) float64, "edges": (M, 2) int64,
        "part_ids": (N,) int64}``.  Part ``0`` is the Earth wireframe and the
        ground-station pins; part ``1 + p`` is orbital plane ``p`` (satellite
        vertices, its orbit rings and its trails).

    Notes
    -----
    The ISL test is deliberately O(N^2) only over *satellite* vertices
    (at most a few hundred); ring samples never enter that test.  Every array
    is concatenated in a fixed order, so repeated calls with the same arguments
    are bit-for-bit identical.
    """
    try:
        t = float(t)
    except (TypeError, ValueError) as exc:
        raise ValueError("t must be a finite number") from exc
    if not math.isfinite(t):
        raise ValueError("t must be a finite number")

    plan = scene_plan(resolution)
    planes = int(plan["planes"])
    sats_per_plane = int(plan["sats_per_plane"])
    ring_samples = int(plan["ring_samples"])
    n_satellites = int(plan["n_satellites"])
    plane_stride = int(plan["plane_stride"])
    base_vertices = int(plan["base_vertices"])

    t_seconds = t * TIME_SPAN_S
    theta = gmst(t_seconds)

    # ---- Earth wireframe, centre and ground-station pins (part 0) ----------
    graticule_ecef, graticule_edges = _graticule_geometry(plan)
    graticule_eci = ecef_to_eci(graticule_ecef, theta)

    centre = np.zeros((1, 3), dtype=np.float64)
    station_ecef = np.stack((_GROUND_ECEF_BASE, _GROUND_ECEF_TOP), axis=1).reshape(
        -1, 3
    )  # base0, top0, base1, top1, ...
    station_eci = ecef_to_eci(station_ecef, theta)

    earth_vertices = np.concatenate((graticule_eci, centre, station_eci), axis=0)

    n_ground = int(plan["n_ground_stations"])
    station_base_index = np.int64(int(plan["earth_points"]) + 1)
    station_edges = np.stack(
        (
            station_base_index + 2 * np.arange(n_ground, dtype=np.int64),
            station_base_index + 2 * np.arange(n_ground, dtype=np.int64) + 1,
        ),
        axis=1,
    )

    # ---- Walker-Delta elements with plane/slot altitude offsets -----------
    walker = walker_delta(
        planes,
        sats_per_plane,
        WALKER_PHASING,
        inc=INCLINATION,
        a=R_E + ALTITUDE_KM,
        ecc=ECCENTRICITY,
        raan0=0.0,
        argp0=0.0,
        mean_anomaly0=0.0,
    )
    slot_index = walker["slot"].astype(np.float64)
    a = (
        walker["a"]
        + (slot_index - 0.5 * (sats_per_plane - 1)) * SLOT_ALTITUDE_STEP_KM
    )
    ecc = walker["ecc"]
    inc = walker["inc"]
    raan0 = walker["raan"]
    argp0 = walker["argp"]
    mean_anomaly0 = walker["mean_anomaly"]

    raan, argp, mean_anomaly = propagate_j2(
        a, ecc, inc, raan0, argp0, mean_anomaly0, t_seconds
    )

    # ---- Current satellite positions --------------------------------------
    nu = M_to_nu(mean_anomaly, ecc)
    satellite_positions = _coe_position(a, ecc, inc, raan, argp, nu)
    satellite_vertices = plan["satellite_indices"]

    # ---- One closed orbit ring per satellite ------------------------------
    ring_nu = np.linspace(0.0, 2.0 * math.pi, ring_samples, endpoint=False)
    ring_positions = _coe_position(
        a[:, None],
        ecc[:, None],
        inc[:, None],
        raan[:, None],
        argp[:, None],
        ring_nu[None, :],
    )  # (n_satellites, ring_samples, 3)

    # ---- Trails: positions a little earlier in time -----------------------
    trail_positions = np.empty(
        (n_satellites, TRAIL_SEGMENTS, 3), dtype=np.float64
    )
    for j in range(TRAIL_SEGMENTS):
        lag = TRAIL_SEGMENTS - j  # j = 0 is oldest, j = TR-1 is newest
        past_raan, past_argp, past_mean_anomaly = propagate_j2(
            a, ecc, inc, raan0, argp0, mean_anomaly0, t_seconds - lag * TRAIL_STEP_S
        )
        past_nu = M_to_nu(past_mean_anomaly, ecc)
        trail_positions[:, j, :] = _coe_position(
            a, ecc, inc, past_raan, past_argp, past_nu
        )

    # ---- Assemble the per-plane vertex blocks -----------------------------
    sat_positions_by_plane = satellite_positions.reshape(planes, sats_per_plane, 3)
    ring_positions_by_plane = ring_positions.reshape(
        planes, sats_per_plane, ring_samples, 3
    )
    trail_positions_by_plane = trail_positions.reshape(
        planes, sats_per_plane, TRAIL_SEGMENTS, 3
    )

    plane_blocks = [
        np.concatenate(
            (
                sat_positions_by_plane[p],
                ring_positions_by_plane[p].reshape(sats_per_plane * ring_samples, 3),
                trail_positions_by_plane[p].reshape(sats_per_plane * TRAIL_SEGMENTS, 3),
            ),
            axis=0,
        )
        for p in range(planes)
    ]
    constellation_vertices = np.concatenate(plane_blocks, axis=0)

    n_constellation_vertices = planes * plane_stride
    points = np.concatenate((earth_vertices, constellation_vertices), axis=0)
    part_ids = np.concatenate(
        (
            np.zeros(earth_vertices.shape[0], dtype=np.int64),
            np.repeat(
                np.arange(1, planes + 1, dtype=np.int64),
                sats_per_plane * (1 + ring_samples + TRAIL_SEGMENTS),
            ),
        )
    )
    if points.shape[0] != base_vertices + n_constellation_vertices:
        raise RuntimeError("internal layout mismatch")

    # ---- Earth, station and spoke edges -----------------------------------
    satellite_by_plane = satellite_vertices.reshape(planes, sats_per_plane)
    centre_index = np.int64(int(plan["earth_points"]))
    spoke_edges = np.stack(
        (
            np.full(planes, centre_index, dtype=np.int64),
            satellite_by_plane[:, 0].astype(np.int64),
        ),
        axis=1,
    )

    # ---- Ring edges: one closed polyline per satellite --------------------
    plane_offsets = np.arange(planes, dtype=np.int64)[:, None, None] * plane_stride
    slot_offsets = np.arange(sats_per_plane, dtype=np.int64)[None, :, None] * ring_samples
    ring_base = base_vertices + plane_offsets + sats_per_plane + slot_offsets
    ring_index = ring_base + np.arange(ring_samples, dtype=np.int64)[None, None, :]
    ring_next = ring_base + np.roll(
        np.arange(ring_samples, dtype=np.int64), -1
    )[None, None, :]
    ring_edges = np.stack(
        (ring_index.reshape(-1), ring_next.reshape(-1)),
        axis=1,
    )

    # ---- Trail edges: satellite -> newest sample, then oldest -> newest ---
    trail_base = (
        base_vertices
        + plane_offsets
        + sats_per_plane
        + sats_per_plane * ring_samples
        + np.arange(sats_per_plane, dtype=np.int64)[None, :, None] * TRAIL_SEGMENTS
    )  # (planes, sats, 1)
    trail_index = trail_base + np.arange(TRAIL_SEGMENTS, dtype=np.int64)[None, None, :]
    trail_to_satellite = np.stack(
        (
            satellite_by_plane.reshape(-1).astype(np.int64),
            trail_index[:, :, TRAIL_SEGMENTS - 1].reshape(-1),
        ),
        axis=1,
    )
    trail_chain = np.stack(
        (
            trail_index[:, :, :-1].reshape(-1),
            trail_index[:, :, 1:].reshape(-1),
        ),
        axis=1,
    )
    trail_edges = np.concatenate((trail_to_satellite, trail_chain), axis=0)

    # ---- Live inter-satellite links (the O(N^2) part, satellites only) ----
    offsets = satellite_positions[:, None, :] - satellite_positions[None, :, :]
    distance_squared = np.einsum("ijk,ijk->ij", offsets, offsets)
    close = np.triu(distance_squared <= ISL_MAX_KM**2, k=1)
    i_index, j_index = np.nonzero(close)
    isl_edges = np.stack(
        (
            satellite_by_plane.reshape(-1)[i_index].astype(np.int64),
            satellite_by_plane.reshape(-1)[j_index].astype(np.int64),
        ),
        axis=1,
    )

    edges = np.concatenate(
        (
            graticule_edges.astype(np.int64),
            station_edges,
            spoke_edges,
            ring_edges,
            trail_edges,
            isl_edges,
        ),
        axis=0,
    )

    return {
        "points": np.ascontiguousarray(points, dtype=np.float64),
        "edges": np.ascontiguousarray(edges, dtype=np.int64),
        "part_ids": np.ascontiguousarray(part_ids, dtype=np.int64),
    }


__all__ = [
    "ADAPTED_NOTES",
    "ALTITUDE_KM",
    "FPS",
    "FRAME_COUNT",
    "GROUND_STATIONS",
    "INCLINATION",
    "ISL_MAX_KM",
    "J2",
    "LICENSE_FILE",
    "MU",
    "NAME",
    "OMEGA_E",
    "R_E",
    "TITLE",
    "TIME_SPAN_S",
    "UPSTREAM",
    "UPSTREAM_AUTHORS",
    "UPSTREAM_LICENSE",
    "WALKER_PHASING",
    "coe2rv",
    "ecef_to_eci",
    "ecef_to_geodetic",
    "eci_to_ecef",
    "geodetic_to_ecef",
    "gmst",
    "j2_rates",
    "M_to_E",
    "M_to_nu",
    "mean_motion",
    "model_fn",
    "nu_from_E",
    "propagate_j2",
    "scene_plan",
    "walker_delta",
]
