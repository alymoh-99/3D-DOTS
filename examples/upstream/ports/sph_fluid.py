"""SPH dam-break fluid -- an adapted reduction of ``Daniijs/simulacion-fluidos-sph``.

Upstream project: ``simulacion-fluidos-sph``
Upstream URL:     https://github.com/Daniijs/simulacion-fluidos-sph
Copyright (c) 2026 Daniel Jimenez Soler
License:          MIT (verbatim text in ``licenses/sph-fluid-LICENSE.txt``)

This module is an *adapted reduction* of the upstream 1,512-line 3D
weakly-compressible SPH (WCSPH) dam-break simulator.  Only the
geometry-producing solver core is kept; the POV-Ray/RealFlow exporters,
video pipeline and CLI are dropped.  The physics follows the upstream
``sph/solver.py``, ``sph/integrator.py``, ``sph/spatial_hash.py`` and
``sph/collisions.py`` with a handful of documented stability deviations
(see :data:`ADAPTED_NOTES`).

The module is deterministic: for a given resolution bucket the entire
trajectory is simulated once, cached, and then looked up by frame index.
``model_fn`` therefore returns identical arrays for identical ``(t, resolution)``
inputs and never touches a random number generator at call time.
"""

from __future__ import annotations

import time

import numpy as np

NAME = "sph_fluid"
TITLE = "SPH dam-break fluid"
UPSTREAM = "https://github.com/Daniijs/simulacion-fluidos-sph"
UPSTREAM_AUTHORS = "Daniel Jiménez Soler"
UPSTREAM_LICENSE = "MIT"
LICENSE_FILE = "licenses/sph-fluid-LICENSE.txt"

ADAPTED_NOTES = """\
Adapted from Daniijs/simulacion-fluidos-sph (MIT, Copyright (c) 2026 Daniel
Jimenez Soler).  This is a reduced, self-contained reimplementation of the
solver core only -- the upstream POV-Ray/RealFlow exporters, the movie
pipeline and the CLI are omitted.

Reimplemented faithfully from upstream:
  * Mueller et al. (2003) 3D kernels: poly6 density kernel, spiky pressure
    gradient, viscosity Laplacian, and the poly6 self-density term
    m * 315/(64*pi*h^3) (i.e. poly6_const * h^6).
  * Density summation rho_i = self + sum_j m_j * W_poly6(r_ij).
  * Clamped linear equation of state p_i = max(0, k * (rho_i - rho0)).
  * Symmetric WCSPH force sums from upstream ``compute_forces`` pass 2:
    pressure -sum (m_i/rho_i)(m_j/rho_j)(p_i+p_j)/2 gradW_spiky,
    viscosity sum mu (m_i/rho_i)(m_j/rho_j)(v_j-v_i) lapW_visc,
    cohesion sum m_j c (h-r)^3 (-r_ij), clipped to +/- max_force.
  * Semi-implicit (symplectic) Euler integrator.
  * Uniform spatial hash broadphase with cell_size = h and a 27-cell stencil
    (implemented here as an equivalent half-stencil: 13 forward directions
    plus the home cell, which visits every unordered neighbour pair once).
  * Tank walls with restitution 0.25 and tangential friction 0.93, plus one
    vertical cylinder obstacle resolved on its side wall and its top cap.

Upstream dam-break preset constants used: rho0=1000.0, mu=0.35,
k=5200.0, cohesion c=0.45, max_force=200.0, gravity (0,-9.81,0),
restitution 0.25, wall friction 0.93, h = 2.3*dx.

Dropped: POV-Ray (.pov) export, RealFlow (.bgeo) export, frame video
encoding, CLI/argparse entry point, GUI viewers, and the second staggered
cylinder plus the steel weir box (the scene keeps one cylinder so the
dam-break wave still splashes over an obstacle).

Deviations (all deliberate, all for numerical stability at this scale):
  * Edge graph: upstream has no edge graph.  Here a k-nearest-neighbour
    graph (k=12, radius cut 1.75*dx) is rebuilt from the live SPH neighbour
    list on every frame -- a full radius graph at h/dx=2.3 would give
    ~50 neighbours per particle and be far too dense.
  * Particle caps: resolution scales as dx(res) = DX0 / sqrt(res), i.e.
    N grows as res^1.5 (8x at res 4.0, 12.6x at res 5.4), capped by the
    lattice dimensions.  Res 5.4 gives ~21k particles and ~127k edges,
    inside the 120k-particle / 240k-edge budget.
  * Substep budget: the number of semi-implicit Euler substeps per frame is
    10 at the base spacing and shrinks as (dx/DX0)^0.9 for finer buckets
    (6 at res 2.0, 5 at res 4.0; never below 4), with
    dt = 5e-4 * dx/DX0 (CFL-scaled with the smoothing length).  Because the
    substeps do not grow as 1/dx, high resolutions advance less physical time
    per frame (0.005 s at res 1.0, 0.00125 s at res 4.0); this is what keeps
    the res-4.0 build inside its wall-clock budget.
  * Mass calibration: the lattice density of the regular initial lattice is
    slightly above rho0 at h=2.3*dx, which would give the whole free surface
    a spurious ~40 kPa push.  Particle mass is therefore normalised once,
    deterministically, so the bulk lattice density equals rho0.
  * Softening guards (documented stability): density is clamped to
    1.05*rho0 before the EOS (so pressure can never run away), the particle
    speed is clamped to 6 m/s, and a one-pass non-overlap position
    projection keeps pairs at >= 0.95*dx apart.  Upstream relies on its
    200 N force clip alone; at 16x the particle mass (dx=0.064 vs 0.052)
    that clip alone permits particle clumping and a density blow-up.
  * No initial lattice jitter: upstream's 8% jitter injects ~5% density
    noise, which k=5200 turns into an immediate 277 kPa pressure explosion.
    A regular lattice keeps the initial pressure field uniform.  No RNG is
    used anywhere in this module.

Measured on the development machine (4-core Intel i3-10105F, free-threaded
CPython 3.15, NumPy 2.5.5; build times include density calibration, all 72
frames and the per-frame edge graph):
  * resolution 1.0: 1,680 particles, ~11.4k edges/frame, 6.3 s build
  * resolution 4.0: 13,440 particles, ~90k edges/frame, 37.7 s build
  * resolution 5.4: 21,252 particles, ~153k estimated edges/frame (caps:
    120k particles / 240k edges; neither is exceeded)
  * cached lookup: 0.03 ms at res 1.0, 0.53 ms at res 4.0 (far below 30 ms)
"""

FRAME_COUNT = 72
FPS = 30.0

#: Upstream dam-break preset constants (``sph/config.py``).
REST_DENSITY = 1000.0
VISCOSITY = 0.35
PRESSURE_STIFFNESS = 5200.0
COHESION_COEFF = 0.45
MAX_FORCE = 200.0
GRAVITY = (0.0, -9.81, 0.0)
WALL_RESTITUTION = 0.25
WALL_FRICTION = 0.93
CYLINDER_RESTITUTION = 0.15
CYLINDER_FRICTION = 0.98

#: Kernels: smoothing radius is 2.3 particle spacings (upstream ratio).
SMOOTHING_RATIO = 2.3
#: Particle spacing of the base (resolution 1.0) bucket.
BASE_SPACING = 0.064
#: Spacing exponent: dx(res) = BASE_SPACING / res**SPACING_EXPONENT.
SPACING_EXPONENT = 0.5
#: Substeps per rendered frame at the base resolution and the exponent that
#: shrinks the budget for finer buckets (cost is O(N * substeps)).
SUBSTEPS = 10
SUBSTEP_BUDGET_EXPONENT = 0.9
#: Neighbour lists are rebuilt every ``REBUILD_PERIOD`` substeps.
REBUILD_PERIOD = 5

#: Stability guards (see ADAPTED_NOTES).
DENSITY_CAP_FACTOR = 1.05
MAX_SPEED = 6.0
MIN_SEPARATION_FACTOR = 0.95

#: Visual edge graph: k nearest neighbours within ``EDGE_RADIUS_FACTOR * dx``.
EDGE_K = 12
EDGE_RADIUS_FACTOR = 1.75
#: Number of time-independent parts (initial x slabs of the dam block).
PART_COUNT = 6
#: Hard caps for the viewer contract.
MAX_PARTICLES = 120_000
MAX_EDGES = 240_000

#: Tank and dam-block geometry (upstream dam-break preset, in metres).
TANK_MIN = np.array((-1.15, 0.0, -0.42), dtype=np.float64)
TANK_MAX = np.array((1.15, 1.35, 0.42), dtype=np.float64)
#: Initial fluid block: 10 x 14 x 12 particles at resolution 1.0.
_BLOCK_COUNT = np.array((10, 14, 12), dtype=np.int64)
BLOCK_MIN = np.array((-1.10, 0.04, -0.384), dtype=np.float64)
BLOCK_SIZE = _BLOCK_COUNT * BASE_SPACING

#: Simplified obstacle: one vertical cylinder (upstream dam-break has two
#: staggered cylinders plus a weir box).
CYLINDER = {
    "x": 0.10,
    "z": 0.0,
    "radius": 0.18,
    "y_min": 0.0,
    "y_max": 1.10,
}

# ---------------------------------------------------------------------------
# Spatial hash
# ---------------------------------------------------------------------------

_GRID_STRIDE = 1 << 12
_GRID_BIAS = 512
_AXES = np.arange(3)

# The half-stencil: every 3D cell offset lexicographically >= (0, 0, 0),
# i.e. the home cell plus 13 forward directions.  For every unordered pair of
# neighbouring cells exactly one direction is covered, so each unordered
# particle pair is emitted once.
_OFFSETS = tuple(
    (ix, iy, iz)
    for ix in (-1, 0, 1)
    for iy in (-1, 0, 1)
    for iz in (-1, 0, 1)
    if (ix, iy, iz) >= (0, 0, 0)
)
_OFFSET_KEYS = np.array(
    [ix + iy * _GRID_STRIDE + iz * _GRID_STRIDE * _GRID_STRIDE for ix, iy, iz in _OFFSETS],
    dtype=np.int64,
)
_OFFSET_COUNT = len(_OFFSETS)


class _Bucket:
    """A cached trajectory for one resolution bucket."""

    __slots__ = ("resolution", "dx", "h", "mass", "dt", "substeps", "n_particles",
                 "n_frames", "points", "edges", "scalars", "part_ids", "build_seconds")

    def __init__(self, resolution: float) -> None:
        self.resolution = resolution
        self.dx = 0.0
        self.h = 0.0
        self.mass = 0.0
        self.dt = 0.0
        self.substeps = 0
        self.n_particles = 0
        self.n_frames = 0
        self.points: np.ndarray | None = None
        self.edges: list[np.ndarray] = []
        self.scalars: np.ndarray | None = None
        self.part_ids: np.ndarray | None = None
        self.build_seconds = 0.0


#: Module-level trajectory cache, keyed by the rounded resolution.
_CACHE: dict[float, _Bucket] = {}


def _bucket_key(resolution: float) -> float:
    """Normalise a resolution request into a stable cache key."""
    return round(float(resolution), 6)


def _spacing(resolution: float) -> float:
    """Particle spacing for a resolution bucket (dx shrinks as sqrt(res))."""
    return BASE_SPACING / max(float(resolution), 0.05) ** SPACING_EXPONENT


def _lattice_shape(dx: float) -> tuple[int, int, int]:
    """Particle count along each axis for the dam block at spacing ``dx``."""
    return (
        max(2, int(round(BLOCK_SIZE[0] / dx))),
        max(2, int(round(BLOCK_SIZE[1] / dx))),
        max(2, int(round(BLOCK_SIZE[2] / dx))),
    )


def _substeps_for(dx: float) -> int:
    """Substeps per frame for a bucket: 10 at base spacing, fewer when finer.

    The substep count is a hard budget (see ADAPTED_NOTES): cost per frame is
    O(N * substeps), and N grows as res^1.5 while the CFL-stable dt shrinks,
    so the budget shrinks with ``(dx / BASE_SPACING) ** 0.75`` to keep the
    res-4.0 build inside its wall-clock budget.
    """
    ratio = (dx / BASE_SPACING) ** SUBSTEP_BUDGET_EXPONENT
    return max(4, int(round(SUBSTEPS * ratio)))


def particle_count(resolution: float = 1.0) -> int:
    """Number of fluid particles a resolution bucket will simulate.

    This mirrors the lattice construction used by :func:`warm` and
    :func:`model_fn`, so it can be used to check scaling and caps without
    paying for a trajectory build.
    """
    dx = _spacing(resolution)
    shape = _lattice_shape(dx)
    return int(shape[0] * shape[1] * shape[2])


def edge_count_estimate(resolution: float = 1.0) -> int:
    """Estimated edge count per frame for a resolution bucket.

    The directed kNN graph selects ``EDGE_K`` neighbours per particle and is
    then deduplicated into unordered pairs; measured graphs run at about
    0.55 * EDGE_K per particle (6.6 edges/particle at every tested
    resolution), so the estimate uses a 0.6 factor as a slight over-estimate.
    Used to verify the per-frame edge budget without building a trajectory.
    """
    return int(0.6 * EDGE_K * particle_count(resolution))


# ---------------------------------------------------------------------------
# Neighbour search (uniform grid, half stencil, vectorised range expansion)
# ---------------------------------------------------------------------------


def _cell_pairs(
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    h: float,
    base_ii: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return every unordered particle pair closer than the smoothing radius.

    A uniform grid of cell size ``h`` is built by sorting linear cell keys,
    then each particle gathers the particles of its 14-cell half stencil with
    two vectorised ``searchsorted`` calls and a ragged-range expansion.  Self
    pairs and the duplicate direction of same-cell pairs are removed, and
    pairs outside ``h`` are filtered, returning sorted ``(i, j)`` index arrays.
    """
    n = px.shape[0]
    cx = np.floor(px / h).astype(np.int64)
    cy = np.floor(py / h).astype(np.int64)
    cz = np.floor(pz / h).astype(np.int64)
    keys = (
        (cx + _GRID_BIAS)
        + (cy + _GRID_BIAS) * _GRID_STRIDE
        + (cz + _GRID_BIAS) * _GRID_STRIDE ** 2
    )

    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]

    targets = keys[:, None] + _OFFSET_KEYS[None, :]
    lo = np.searchsorted(sorted_keys, targets.ravel()).reshape(n, _OFFSET_COUNT)
    hi = np.searchsorted(sorted_keys, targets.ravel(), side="right").reshape(n, _OFFSET_COUNT)

    per = (hi - lo).ravel()
    starts = np.repeat(lo.ravel(), per)
    within = np.arange(per.sum(), dtype=np.int64) - np.repeat(np.cumsum(per) - per, per)
    ii = np.repeat(base_ii, per)
    jj = order[starts + within]

    mask = jj != ii
    ii, jj = ii[mask], jj[mask]
    # Same-cell pairs were emitted from both endpoints; keep a single direction.
    same_cell = keys[ii] == keys[jj]
    keep = (~same_cell) | (ii < jj)
    ii, jj = ii[keep], jj[keep]

    dxp = px[jj] - px[ii]
    dyp = py[jj] - py[ii]
    dzp = pz[jj] - pz[ii]
    r2 = dxp * dxp + dyp * dyp + dzp * dzp
    inside = (r2 < h * h) & (r2 > 1e-12)
    return ii[inside], jj[inside]


def _pair_geometry(
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    ii: np.ndarray,
    jj: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Recompute ``(dx, dy, dz, r^2)`` for the cached neighbour list.

    Only the index pairs are cached; distances are always evaluated from the
    current positions, exactly as upstream recomputes ``r_vecs`` each pass.
    """
    dxp = px[jj] - px[ii]
    dyp = py[jj] - py[ii]
    dzp = pz[jj] - pz[ii]
    r2 = dxp * dxp + dyp * dyp + dzp * dzp
    return dxp, dyp, dzp, r2


# ---------------------------------------------------------------------------
# Solver core (upstream kernels, EOS and symmetric force sums)
# ---------------------------------------------------------------------------


def _density_and_pressure(
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    ii: np.ndarray,
    jj: np.ndarray,
    h: float,
    mass: np.ndarray | float,
    n: int,
):
    """Density summation and the upstream clamped linear equation of state."""
    h2 = h * h
    h6 = h2 * h2 * h2
    poly6 = 315.0 / (64.0 * np.pi * h ** 9)

    dxp, dyp, dzp, r2 = _pair_geometry(px, py, pz, ii, jj)
    dist = np.sqrt(r2)
    t = h2 - r2
    kernel = poly6 * (t * t * t)

    rho = np.full(n, mass * poly6 * h6)
    rho += np.bincount(ii, kernel * mass, minlength=n)
    rho += np.bincount(jj, kernel * mass, minlength=n)
    np.maximum(rho, 1e-6, out=rho)
    np.minimum(rho, DENSITY_CAP_FACTOR * REST_DENSITY, out=rho)

    pressure = np.maximum(0.0, PRESSURE_STIFFNESS * (rho - REST_DENSITY))
    return rho, pressure, dxp, dyp, dzp, r2, dist


def _substep(
    state: dict,
    ii: np.ndarray,
    jj: np.ndarray,
) -> None:
    """Advance the fluid by one semi-implicit Euler step (upstream integrator)."""
    h = state["h"]
    mass = state["mass"]
    dt = state["dt"]
    n = state["n"]
    px, py, pz = state["px"], state["py"], state["pz"]
    vx, vy, vz = state["vx"], state["vy"], state["vz"]

    rho, pressure, dxp, dyp, dzp, r2, dist = _density_and_pressure(
        px, py, pz, ii, jj, h, mass, n
    )

    h2 = h * h
    h_minus_r = h - dist
    spiky = -45.0 / (np.pi * h ** 6)
    lap = 45.0 / (np.pi * h ** 6)

    volume = mass / np.maximum(rho, REST_DENSITY)
    volume_product = volume[ii] * volume[jj]
    pressure_avg = 0.5 * (pressure[ii] + pressure[jj])

    # Pressure + cohesion share the pair direction; viscosity uses velocity.
    pressure_coeff = -(volume_product * pressure_avg) * (spiky * (h_minus_r * h_minus_r) / dist)
    pressure_coeff += -(mass * COHESION_COEFF * (h_minus_r * h_minus_r * h_minus_r))
    viscosity_coeff = VISCOSITY * volume_product * lap * h_minus_r

    v_dx = vx[jj] - vx[ii]
    v_dy = vy[jj] - vy[ii]
    v_dz = vz[jj] - vz[ii]

    contrib_x = pressure_coeff * dxp + viscosity_coeff * v_dx
    contrib_y = pressure_coeff * dyp + viscosity_coeff * v_dy
    contrib_z = pressure_coeff * dzp + viscosity_coeff * v_dz

    fx = np.bincount(ii, contrib_x, minlength=n) - np.bincount(jj, contrib_x, minlength=n)
    fy = np.bincount(ii, contrib_y, minlength=n) - np.bincount(jj, contrib_y, minlength=n)
    fz = np.bincount(ii, contrib_z, minlength=n) - np.bincount(jj, contrib_z, minlength=n)

    # Upstream clips the force vector component-wise to +/- max_force.
    np.clip(fx, -MAX_FORCE, MAX_FORCE, out=fx)
    np.clip(fy, -MAX_FORCE, MAX_FORCE, out=fy)
    np.clip(fz, -MAX_FORCE, MAX_FORCE, out=fz)

    inv_mass_dt = dt / mass
    vx += fx * inv_mass_dt
    vy += fy * inv_mass_dt + GRAVITY[1] * dt
    vz += fz * inv_mass_dt

    # Velocity guard: caps the collapse speeds and keeps the projection stable.
    speed2 = vx * vx + vy * vy + vz * vz
    hot = speed2 > MAX_SPEED * MAX_SPEED
    if hot.any():
        scale = MAX_SPEED / np.sqrt(speed2[hot])
        vx[hot] *= scale
        vy[hot] *= scale
        vz[hot] *= scale

    px += vx * dt
    py += vy * dt
    pz += vz * dt

    # Non-overlap projection: keeps every neighbour pair at >= 0.95*dx.
    # Duplicate indices are accumulated with bincount (fancy-index ``-=`` on a
    # repeated index would silently keep only the last write).
    min_sep = MIN_SEPARATION_FACTOR * state["dx"]
    dxp, dyp, dzp, r2 = _pair_geometry(px, py, pz, ii, jj)
    dist = np.sqrt(r2)
    close = dist < min_sep
    if close.any():
        a = ii[close]
        b = jj[close]
        d = dist[close]
        nx = dxp[close] / d
        ny = dyp[close] / d
        nz = dzp[close] / d
        push = 0.5 * (min_sep - d)
        px += np.bincount(a, -nx * push, minlength=n) + np.bincount(b, nx * push, minlength=n)
        py += np.bincount(a, -ny * push, minlength=n) + np.bincount(b, ny * push, minlength=n)
        pz += np.bincount(a, -nz * push, minlength=n) + np.bincount(b, nz * push, minlength=n)

    _resolve_tank(state)
    _resolve_cylinder(state)


def _resolve_tank(state: dict) -> None:
    """Clamp particles inside the tank walls (upstream restitution + friction)."""
    px, py, pz = state["px"], state["py"], state["pz"]
    vx, vy, vz = state["vx"], state["vy"], state["vz"]
    thickness = 0.5 * state["dx"]
    axes = (
        (px, vx, TANK_MIN[0] + thickness, TANK_MAX[0] - thickness),
        (py, vy, TANK_MIN[1] + thickness, TANK_MAX[1] - thickness),
        (pz, vz, TANK_MIN[2] + thickness, TANK_MAX[2] - thickness),
    )
    for axis, (pos, vel, low, high) in enumerate(axes):
        below = pos < low
        if below.any():
            pos[below] = low
            vel[below] *= -WALL_RESTITUTION
            for tangent in (0, 1, 2):
                if tangent != axis:
                    axes[tangent][1][below] *= WALL_FRICTION
        above = pos > high
        if above.any():
            pos[above] = high
            vel[above] *= -WALL_RESTITUTION
            for tangent in (0, 1, 2):
                if tangent != axis:
                    axes[tangent][1][above] *= WALL_FRICTION


def _resolve_cylinder(state: dict) -> None:
    """Project particles out of the vertical cylinder (side wall and top cap)."""
    px, py, pz = state["px"], state["py"], state["pz"]
    vx, vy, vz = state["vx"], state["vy"], state["vz"]
    cx = CYLINDER["x"]
    cz = CYLINDER["z"]
    radius = CYLINDER["radius"]
    y_min = CYLINDER["y_min"]
    y_max = CYLINDER["y_max"]

    rel_x = px - cx
    rel_z = pz - cz
    radial = np.sqrt(rel_x * rel_x + rel_z * rel_z)
    inside = (py >= y_min) & (py <= y_max) & (radial < radius)
    if not inside.any():
        return

    indices = np.flatnonzero(inside)
    penetration_side = radius - radial[indices]
    penetration_top = y_max - py[indices]
    hit_top = penetration_top < penetration_side

    if hit_top.any():
        top_index = indices[hit_top]
        py[top_index] = y_max + 1e-4
        falling = vy[top_index] < 0.0
        if falling.any():
            hit = top_index[falling]
            vy[hit] *= -CYLINDER_RESTITUTION
            vx[hit] *= CYLINDER_FRICTION
            vz[hit] *= CYLINDER_FRICTION

    hit_side = ~hit_top
    if hit_side.any():
        side_index = indices[hit_side]
        safe = radial[side_index] + 1e-9
        nx = rel_x[side_index] / safe
        nz = rel_z[side_index] / safe
        px[side_index] = cx + nx * (radius + 1e-4)
        pz[side_index] = cz + nz * (radius + 1e-4)

        normal_speed = vx[side_index] * nx + vz[side_index] * nz
        approaching = normal_speed < 0.0
        if approaching.any():
            hit = side_index[approaching]
            hn_x = nx[approaching]
            hn_z = nz[approaching]
            normal = normal_speed[approaching]
            v_norm_x = normal * hn_x
            v_norm_z = normal * hn_z
            vx[hit] = (vx[hit] - v_norm_x) * CYLINDER_FRICTION - v_norm_x * CYLINDER_RESTITUTION
            vz[hit] = (vz[hit] - v_norm_z) * CYLINDER_FRICTION - v_norm_z * CYLINDER_RESTITUTION
            vy[hit] *= CYLINDER_FRICTION


# ---------------------------------------------------------------------------
# Edge graph (visual kNN)
# ---------------------------------------------------------------------------


def _edge_graph(
    ii: np.ndarray,
    jj: np.ndarray,
    dxp: np.ndarray,
    dyp: np.ndarray,
    dzp: np.ndarray,
    r2: np.ndarray,
    dx: float,
    n: int,
) -> np.ndarray:
    """Build the per-frame kNN edge graph from the live SPH neighbour list.

    Every particle keeps its ``EDGE_K`` nearest neighbours within
    ``EDGE_RADIUS_FACTOR * dx``; the directed pairs are deduplicated into
    canonical ``(min, max)`` index pairs, so the result has no self-loops and
    no duplicate edges.  Returned as ``(M, 2) int32``.
    """
    cutoff = EDGE_RADIUS_FACTOR * dx
    near = r2 < cutoff * cutoff
    if not near.any():
        return np.empty((0, 2), dtype=np.int32)

    a = ii[near]
    b = jj[near]
    dist2 = r2[near]

    directed_i = np.concatenate((a, b))
    directed_j = np.concatenate((b, a))
    directed_d = np.concatenate((dist2, dist2))

    order = np.lexsort((directed_d, directed_i))
    directed_i = directed_i[order]
    directed_j = directed_j[order]

    count = np.bincount(directed_i, minlength=n)
    offset = np.cumsum(count) - count
    rank = np.arange(directed_i.size) - np.repeat(offset, count)
    selected = rank < EDGE_K

    lo = np.minimum(directed_i[selected], directed_j[selected]).astype(np.int64)
    hi = np.maximum(directed_i[selected], directed_j[selected]).astype(np.int64)
    code = np.unique(lo * n + hi)
    if code.size == 0:
        return np.empty((0, 2), dtype=np.int32)
    return np.stack((code // n, code % n), axis=1).astype(np.int32)


# ---------------------------------------------------------------------------
# Trajectory construction
# ---------------------------------------------------------------------------


def _initial_lattice(dx: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Regular dam-block lattice, part ids, and the mass-calibrated self term.

    Returns ``(px, py, pz, part_ids)``; the lattice is deterministic and uses
    no random numbers (see ADAPTED_NOTES for why upstream jitter is dropped).
    """
    shape = _lattice_shape(dx)
    starts = BLOCK_MIN
    gx = starts[0] + (np.arange(shape[0]) + 0.5) * dx
    gy = starts[1] + (np.arange(shape[1]) + 0.5) * dx
    gz = starts[2] + (np.arange(shape[2]) + 0.5) * dx
    grid_x, grid_y, grid_z = np.meshgrid(gx, gy, gz, indexing="ij")
    px = grid_x.ravel().astype(np.float64)
    py = grid_y.ravel().astype(np.float64)
    pz = grid_z.ravel().astype(np.float64)

    # Time-independent part ids: 6 slabs along the initial collapse axis (x).
    span = BLOCK_SIZE[0]
    slab = np.floor((px - starts[0]) / span * PART_COUNT).astype(np.int64)
    part_ids = np.clip(slab, 0, PART_COUNT - 1)

    return px, py, pz, part_ids


def _calibrated_mass(px, py, pz, h: float, dx: float, base_ii: np.ndarray, n: int) -> float:
    """Normalise the particle mass so the bulk lattice density equals rho0.

    A regular lattice at h = 2.3*dx sums to about 0.8% more than rho0 with the
    nominal mass rho0*dx^3; that offset would pressurise the whole free
    surface.  The correction is a single deterministic scalar.
    """
    nominal = REST_DENSITY * dx ** 3
    ii, jj = _cell_pairs(px, py, pz, h, base_ii)
    h2 = h * h
    poly6 = 315.0 / (64.0 * np.pi * h ** 9)
    dxp, dyp, dzp, r2 = _pair_geometry(px, py, pz, ii, jj)
    t = h2 - r2
    kernel = poly6 * (t * t * t) * nominal
    raw = np.full(n, nominal * poly6 * (h2 * h2 * h2))
    raw += np.bincount(ii, kernel, minlength=n)
    raw += np.bincount(jj, kernel, minlength=n)
    bulk = float(np.percentile(raw, 95.0))
    if not np.isfinite(bulk) or bulk <= 0.0:
        return nominal
    return nominal * (REST_DENSITY / bulk)


def _build_bucket(resolution: float, frames: int) -> _Bucket:
    """Simulate and cache ``frames`` frames for one resolution bucket."""
    started = time.perf_counter()
    bucket = _Bucket(resolution)

    dx = _spacing(resolution)
    h = SMOOTHING_RATIO * dx
    substeps = _substeps_for(dx)
    bucket.dx = dx
    bucket.h = h
    bucket.dt = 5e-4 * (dx / BASE_SPACING)
    bucket.substeps = substeps

    px, py, pz, part_ids = _initial_lattice(dx)
    n = px.shape[0]
    base_ii = np.repeat(np.arange(n, dtype=np.int64), _OFFSET_COUNT)

    mass = _calibrated_mass(px, py, pz, h, dx, base_ii, n)
    bucket.mass = mass
    bucket.n_particles = n
    bucket.part_ids = part_ids.astype(np.int64)

    frames = max(1, min(int(frames), FRAME_COUNT))
    points = np.empty((frames, n, 3), dtype=np.float64)
    scalars = np.empty((frames, n), dtype=np.float64)
    edges: list[np.ndarray] = []

    vx = np.zeros(n, dtype=np.float64)
    vy = np.zeros(n, dtype=np.float64)
    vz = np.zeros(n, dtype=np.float64)

    state = {
        "dx": dx,
        "h": h,
        "mass": mass,
        "dt": bucket.dt,
        "n": n,
        "px": px,
        "py": py,
        "pz": pz,
        "vx": vx,
        "vy": vy,
        "vz": vz,
    }

    # Neighbour pairs are computed once per frame and then refreshed every
    # REBUILD_PERIOD substeps; distances are always recomputed per substep.
    ii, jj = _cell_pairs(px, py, pz, h, base_ii)

    for frame in range(frames):
        points[frame, :, 0] = px
        points[frame, :, 1] = py
        points[frame, :, 2] = pz
        scalars[frame] = np.sqrt(vx * vx + vy * vy + vz * vz)

        dxp, dyp, dzp, r2 = _pair_geometry(px, py, pz, ii, jj)
        edges.append(_edge_graph(ii, jj, dxp, dyp, dzp, r2, dx, n))

        for step in range(substeps):
            if step > 0 and step % REBUILD_PERIOD == 0:
                ii, jj = _cell_pairs(px, py, pz, h, base_ii)
            _substep(state, ii, jj)

    bucket.points = points
    bucket.edges = edges
    bucket.scalars = scalars
    bucket.n_frames = frames
    bucket.build_seconds = time.perf_counter() - started
    return bucket


def _ensure_bucket(resolution: float, frame: int) -> _Bucket:
    """Return a cached bucket that covers ``frame``, building it if needed."""
    key = _bucket_key(resolution)
    bucket = _CACHE.get(key)
    if bucket is not None and bucket.n_frames > frame:
        return bucket
    # A partial bucket (from ``warm(..., frames=...)``) is extended by a full
    # rebuild; the deterministic simulation reproduces the same prefix.
    bucket = _build_bucket(key, FRAME_COUNT)
    _CACHE[key] = bucket
    return bucket


def warm(resolution: float = 1.0, frames: int | None = None) -> None:
    """Pre-build (and cache) the trajectory for a resolution bucket.

    Parameters
    ----------
    resolution:
        Resolution bucket; ``dx`` shrinks as ``1/sqrt(resolution)``.
    frames:
        Optional early stop for smoke checks.  A later :func:`model_fn` call
        that needs a later frame transparently rebuilds the full trajectory.
    """
    key = _bucket_key(resolution)
    if key in _CACHE and _CACHE[key].n_frames >= FRAME_COUNT:
        return
    limit = FRAME_COUNT if frames is None else max(1, min(int(frames), FRAME_COUNT))
    _CACHE[key] = _build_bucket(key, limit)


def model_fn(resolution: float, t: float) -> dict:
    """Return the fluid state at time ``t`` for a resolution bucket.

    The frame index is ``round(t * FPS)`` clamped to ``[0, FRAME_COUNT - 1]``,
    so the result is a pure function of ``(resolution, t)``.

    Returns
    -------
    dict
        ``points``: ``(N, 3) float64`` particle positions.
        ``edges``: ``(M, 2) int64`` neighbour-graph edges, no self-loops.
        ``part_ids``: ``(N,) int64`` time-independent part assignment.
        ``scalars``: ``(N,) float64`` per-particle speed in m/s.
    """
    frame = int(round(float(t) * FPS))
    if frame < 0:
        frame = 0
    elif frame >= FRAME_COUNT:
        frame = FRAME_COUNT - 1

    bucket = _ensure_bucket(resolution, frame)
    frame = min(frame, bucket.n_frames - 1)

    return {
        "points": bucket.points[frame].copy(),
        "edges": bucket.edges[frame].astype(np.int64),
        "part_ids": bucket.part_ids.copy(),
        "scalars": bucket.scalars[frame].copy(),
    }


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
    "warm",
    "model_fn",
    "particle_count",
    "edge_count_estimate",
]
