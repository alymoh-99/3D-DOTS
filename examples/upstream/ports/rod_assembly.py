"""Reduced discrete elastic rod (Cosserat rod) adapted from PyElastica.

Upstream project : PyElastica
Upstream URL     : https://github.com/GazzolaLab/PyElastica
Upstream licence : MIT
Copyright        : (c) 2019-2026 GazzolaLab

This module is an *adapted reduction* of PyElastica's discrete Cosserat-rod
core.  PyElastica is a 41k-line Python/numba rod simulator; here only the
positional/rotational dynamics kernel is kept and rewritten in pure NumPy, so
that the ``threeddots`` example gallery can animate a large rod assembly with
no numba, no simulator, no coupling layer and no visualisation dependency.

The equations follow the published discrete elastic rod formulation used by
upstream (Gazzola, Dudte, McCormick & Mahadevan, *Phys. Rev. Lett.* 2018):

* geometry: element length ``l``, unit tangent ``t``, dilatation ``e = l / l0``
* shear/stretch strain: ``sigma = e * (Q^T t) - e3``
* bending/twist strain: axis-angle vector of ``Q[k+1] @ Q[k].T`` divided by the
  rest Voronoi length
* linear constitutive laws (Timoshenko rod, ``alpha_c = 27/28``)
* zero-ghost forward differences for the nodal forces and the discrete torques
* symplectic Euler for the kinematic update.

Everything user-facing is the module contract below; ``model_fn`` returns a
plain ``dict`` of arrays (points / edges / part ids / scalars) for a requested
render resolution and normalised animation time.

The port is deliberately limited: each rod is advanced independently, there is
no inter-rod contact or connection, and the actuation is an authored external
force field rather than an upstream module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Public module contract
# ---------------------------------------------------------------------------

NAME = "rod_assembly"
TITLE = "Cosserat rod arm assembly"
UPSTREAM = "https://github.com/GazzolaLab/PyElastica"
UPSTREAM_AUTHORS = "GazzolaLab"
UPSTREAM_LICENSE = "MIT"
LICENSE_FILE = "licenses/pyelastica-LICENSE.txt"

FRAME_COUNT = 96
FPS = 30.0

ADAPTED_NOTES = """\
Reduced discrete elastic rod (Cosserat rod) ported from PyElastica.

Re-implemented in pure NumPy (numba removed)
--------------------------------------------
* ``_compute_geometry_from_state``: element lengths l, unit tangents t and the
  dilatation e = l / l0 from the node positions (with upstream's 1e-14 length
  guard).
* ``_compute_shear_stretch_strains``: sigma = e * (Q^T t) - e3.
* ``_inv_rotate`` + ``_compute_bending_twist_strains``: relative rotation of
  neighbouring element frames, converted to its axis-angle vector with the
  upstream trace clipping to [-1, 3] and the 1e-14 angle guard, then divided
  by the rest Voronoi length (trapezoidal average of l0).
* ``factory_function.allocate`` constitutive laws: A0 = pi*r^2,
  I0_1 = A0^2/(4*pi), G = E/(2*(1+nu)) with nu = 0.5, alpha_c = 27/28,
  S = diag(alpha_c*G*A0, alpha_c*G*A0, E*A0) and
  B = diag(E*I0_1, E*I0_1, G*I0_1); rest strains are zero (straight rod).
* ``_compute_internal_forces``: nodal force as the zero-ghost forward
  difference of Q n / e (the material stress rotated into the world frame), so
  interior nodes get the difference of adjacent element stresses and the end
  nodes get a one-sided term.
* ``_compute_internal_torques`` (reduced subset): the Delta(tau / eps^3) term,
  the shear-stretch couple t x (Q n) * l_rest and the Lagrangian transport term
  (J w / e) x w, with eps the Voronoi dilatation.  The material-frame couple of
  each element is rotated into the world frame with that element's own
  directors before the zero-ghost difference, which makes the discrete torque
  rotationally covariant: a rod pointing anywhere on the sphere is as stable as
  one pointing along +z.
* ``_update_accelerations``: a = (f_int + f_ext)/m and
  alpha = J^-1 (q_int + q_ext) * e.
* ``data_structures.update_kinematics`` with symplectic Euler: v += dt*a,
  w += dt*alpha, P += dt*V and Q <- R(dt*w) @ Q, with the upstream Rodrigues
  rotation matrix ``_get_rotation_matrix`` (axis normalised with a 1e-14 guard).
  That matrix is the *inverse* Rodrigues form, so the port's angular velocity
  has the opposite sense to upstream's material-frame omega; the discrete
  torque is therefore returned negated, which is verified against the discrete
  strain-energy gradient (q = -dU/dtheta): energy is conserved to O(dt) and the
  scheme is stable for arbitrary rod orientations.

Dropped
-------
* numba, the ``simulator``/``modules``/``coupling`` layers, every external
  forcing module and all visualisation.  Rods are integrated independently;
  they merely share a visual base region.
* The ``A[(kappa x tau) * Dhat / eps^3]`` bend-twist torque term and the
  unsteady-dilatation torque term ``(J w / e^2) (de/dt)``.

Deviations
----------
* Damping: upstream moved damping into a mixin.  Here a multiplicative
  velocity damping exp(-0.25*dt) is applied to V and W after each velocity
  update.  Because this port's dt is ~9.5e-4 s, the upstream "0.999 per step"
  rule would remove nearly all the energy over the 3.2 s clip; a dt-independent
  rate is used instead so damping does not depend on the substep count.
* The twist diagonal of B and of J uses I0_1 instead of upstream's
  I0_3 = 2*I0_1, as specified for this port.  Twist is never excited here
  (zero rest curvature, no torque about the rod axis), and the resulting
  isotropic inertia makes the (J w / e) x w transport term identically zero.
* The solver discretisation is *fixed* at N_ELEMENTS = 40 for every render
  resolution.  ``resolution`` only changes how densely the solved centreline
  is resampled for rendering, so the dynamics are bit-identical at 1x and 5x.
* Rendering: the solved polyline is resampled with a clamped uniform
  Catmull-Rom spline to clip(round(41*resolution), 16, 201) samples per rod.
  At resolution 1.0 the stencil reproduces the solver nodes exactly.
* The base is a kinematic clamp: node 0 of every rod is pinned to its root,
  its velocities are zeroed and its frame is held fixed at every step
  (clamped cantilever base).
* The scene (8-arm crown, 2 independent flagella, base star, octahedral root
  markers) and its drive are authored for the viewer; PyElastica ships no such
  scene.  The drive is a smooth downward body acceleration with a slowly
  turning horizontal component plus a travelling lateral wave; it ramps up over
  0.6 s and is tuned to the bending compliance of the arms.
* ``model_fn``'s ``t`` is the callback time in **seconds** (the library samples
  ``t = t_start + i / fps``), wrapped modulo the FRAME_COUNT/FPS clip, not a
  normalised 0..1 phase.
"""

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
]

# ---------------------------------------------------------------------------
# Scene, material and integrator constants
# ---------------------------------------------------------------------------

#: Solver elements per rod (fixed for every render resolution).
N_ELEMENTS = 40
#: Number of arms in the crown.
ARM_COUNT = 8
#: Number of independent free rods ("flagella").
FLAGELLA_COUNT = 2
ROD_COUNT = ARM_COUNT + FLAGELLA_COUNT

#: Length, radius and material of the arms (metres, kg/m^3, Pa).
ARM_LENGTH = 1.0
ARM_RADIUS = 0.025
#: Length and radius of the flagella.
FLAGELLA_LENGTH = 0.8
FLAGELLA_RADIUS = 0.04
DENSITY = 1200.0
YOUNGS_MODULUS = 2.0e4
POISSON_RATIO = 0.5
#: Timoshenko shear correction factor for nu = 0.5 (Kaneko 1975, via upstream).
TIMOSHENKO_FACTOR = 27.0 / 28.0

#: Radius of the shared base region: every rod root sits on this sphere.
BASE_CLUSTER_RADIUS = 0.08
#: Half-size of the octahedral marker drawn at each rod root.
MARKER_RADIUS = 0.032


def _bending_scale(
    base_length: float, base_radius: float, density: float, youngs_modulus: float
) -> float:
    """Body acceleration that bends a cantilever by about its own length.

    ``a ~ 8 E I0_1 / (rho A0 L^3)`` is the uniform-load tip deflection
    ``q L^4 / (8 E I0_1)`` solved for ``a`` with ``q = rho A0 a``.  The drive
    amplitudes are expressed as fractions of this scale so the scene stays
    legible if the material constants are retuned.
    """
    area = math.pi * base_radius**2
    second_moment = area**2 / (4.0 * math.pi)
    return 8.0 * youngs_modulus * second_moment / (density * area * base_length**3)


#: Reference body acceleration of the arms (see :func:`_bending_scale`).
BENDING_SCALE = _bending_scale(ARM_LENGTH, ARM_RADIUS, DENSITY, YOUNGS_MODULUS)
#: The same scale for the thinner, longer flagella.
FLAGELLA_BENDING_SCALE = _bending_scale(
    FLAGELLA_LENGTH, FLAGELLA_RADIUS, DENSITY, YOUNGS_MODULUS
)

#: Drive: a slowly rotating body acceleration plus a travelling lateral wave.
#: The amplitudes are fractions of :data:`BENDING_SCALE`, i.e. of the body
#: acceleration that would deflect a cantilever by its own length.
DRIVE_ACCEL = 8.0 * BENDING_SCALE
DRIVE_SPIN_RATE = 0.35
DRIVE_SWIRL = 0.55
DRIVE_VERTICAL = -1.0
DRIVE_RAMP_TIME = 0.6
#: Per-rod travelling wave (amplitudes are extra accelerations, m/s^2).
ARM_WAVE_AMP = 3.0 * BENDING_SCALE
ARM_WAVE_RATE = 2.5
ARM_WAVE_NUMBER = 0.9
FLAGELLA_WAVE_AMP = 0.9 * FLAGELLA_BENDING_SCALE
FLAGELLA_WAVE_RATE = 3.0
FLAGELLA_WAVE_NUMBER = 1.2
#: Ratio between the d2 ("binormal") and d1 ("normal") wave components.
WAVE_TWIST_RATIO = 0.6

#: Multiplicative velocity damping rate, 1/s (see ADAPTED_NOTES).
DAMPING_RATE = 0.25

#: Render sampling of the solved centreline; 41 = N_ELEMENTS + 1 solver nodes.
RENDER_MIN_SAMPLES = 16
RENDER_MAX_SAMPLES = 201

_E3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _stable_timestep(
    base_length: float,
    n_elements: int,
    base_radius: float,
    density: float,
    youngs_modulus: float,
) -> float:
    """Return the conservative explicit-step bound used by this port.

    Implements the bound ``dt <= 0.1 * l0^2 * sqrt(rho A0 / (E I0_1))`` for a
    straight rod of ``n_elements`` uniform elements, with
    ``A0 = pi r^2`` and ``I0_1 = A0^2 / (4 pi)``.
    """
    element_length = base_length / n_elements
    area = math.pi * base_radius**2
    second_moment = area**2 / (4.0 * math.pi)
    return (
        0.1
        * element_length**2
        * math.sqrt(density * area / (youngs_modulus * second_moment))
    )


#: Largest admissible step for the arm discretisation (the stiffest rod).
TIMESTEP_BOUND = _stable_timestep(
    ARM_LENGTH, N_ELEMENTS, ARM_RADIUS, DENSITY, YOUNGS_MODULUS
)
#: Safety factor applied to :data:`TIMESTEP_BOUND`.
TIMESTEP_SAFETY = 0.8
#: Solver substeps per animation frame.
SUBSTEPS_PER_FRAME = int(math.ceil((1.0 / FPS) / (TIMESTEP_SAFETY * TIMESTEP_BOUND)))
#: Fixed solver time step (one frame integrates :data:`SUBSTEPS_PER_FRAME` of them).
DT = (1.0 / FPS) / SUBSTEPS_PER_FRAME


# ---------------------------------------------------------------------------
# Linear-algebra kernels (faithful to ``elastica._rotations``)
# ---------------------------------------------------------------------------


def _rotation_matrices(scale: float, axes: np.ndarray) -> np.ndarray:
    """Rodrigues rotation matrices for an axis/angle collection.

    Mirrors upstream ``_rotations._get_rotation_matrix``: the axes are
    normalised with a ``1e-14`` guard and the rotation angle is
    ``scale * |axis|``.  Accepts any leading batch shape.

    Parameters
    ----------
    scale:
        Angle multiplier (the time step for the director update).
    axes:
        Array of shape ``(..., 3)`` of rotation axes (axis-angle vectors).

    Returns
    -------
    numpy.ndarray
        Rotation matrices of shape ``(..., 3, 3)`` acting on column vectors.
    """
    theta = np.linalg.norm(axes, axis=-1)
    unit = axes / (theta[..., None] + 1e-14)
    angle = theta * scale

    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    one_minus_cos = 1.0 - cos_a

    x = unit[..., 0]
    y = unit[..., 1]
    z = unit[..., 2]

    r00 = 1.0 - one_minus_cos * (y * y + z * z)
    r11 = 1.0 - one_minus_cos * (x * x + z * z)
    r22 = 1.0 - one_minus_cos * (x * x + y * y)
    r01 = sin_a * z + one_minus_cos * x * y
    r10 = -sin_a * z + one_minus_cos * x * y
    r02 = -sin_a * y + one_minus_cos * x * z
    r20 = sin_a * y + one_minus_cos * x * z
    r12 = sin_a * x + one_minus_cos * y * z
    r21 = -sin_a * x + one_minus_cos * y * z

    row_0 = np.stack([r00, r01, r02], axis=-1)
    row_1 = np.stack([r10, r11, r12], axis=-1)
    row_2 = np.stack([r20, r21, r22], axis=-1)
    return np.stack([row_0, row_1, row_2], axis=-2)


def _relative_rotation_axes(directors: np.ndarray) -> np.ndarray:
    """Axis-angle vectors between consecutive element frames.

    Mirrors upstream ``_rotations._inv_rotate``: the relative rotation, its
    trace clipped to ``[-1, 3]``, the angle ``arccos(trace/2 - 1/2) + 1e-14``,
    and the vector part ``[rel21 - rel12, rel02 - rel20, rel10 - rel01]``
    scaled by ``-0.5 * theta / sin(theta)``.

    Convention note: upstream stores directors as *rows* of a
    ``(3, 3, n)`` array, so its relative rotation is the row layout's
    ``Q[k+1] Q[k].T``.  This port stores the frames with the directors as
    **columns** (``Q[..., :, 2]`` is the material 3-axis, as required by the
    viewer contract), which is the transpose of upstream's array; the
    equivalent relative rotation is therefore
    ``rel = Q[k+1].T @ Q[k]``.  Using the untransposed product flips the sign
    of ``kappa`` and makes the discrete torques anti-restoring, so this is not
    an arbitrary choice --- it is the upstream sign convention.

    Parameters
    ----------
    directors:
        Element frames of shape ``(..., n, 3, 3)`` whose **columns** are the
        material director vectors.

    Returns
    -------
    numpy.ndarray
        Curvature/twist vectors of shape ``(..., n - 1, 3)`` (before dividing
        by the rest Voronoi length).
    """
    left = directors[..., 1:, :, :]
    right = directors[..., :-1, :, :]
    # rel[i, j] = sum_l Q[k+1][l, i] * Q[k][l, j]  (upstream layout: Q[k+1] Q[k]^T)
    relative = np.matmul(np.swapaxes(left, -1, -2), right)

    trace = relative[..., 0, 0] + relative[..., 1, 1] + relative[..., 2, 2]
    theta = np.arccos(0.5 * np.clip(trace, -1.0, 3.0) - 0.5) + 1e-14

    vector = np.stack(
        [
            relative[..., 2, 1] - relative[..., 1, 2],
            relative[..., 0, 2] - relative[..., 2, 0],
            relative[..., 1, 0] - relative[..., 0, 1],
        ],
        axis=-1,
    )
    magnitude = -0.5 * theta / np.sin(theta)
    return magnitude[..., None] * vector


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vector cross product along the last axis (faster than ``np.cross``)."""
    return np.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        axis=-1,
    )


def _forward_difference(values: np.ndarray) -> np.ndarray:
    """Zero-ghost forward difference, as upstream's ``difference_kernel``.

    For an input of length ``m`` (along axis ``-2``) the result has length
    ``m + 1`` and reads ``out[0] = values[0]``,
    ``out[k] = values[k] - values[k-1]`` for ``1 <= k < m`` and
    ``out[m] = -values[m-1]``.  Applied to the ``n`` element stresses this
    yields the ``n + 1`` nodal forces; applied to the ``n - 1`` element couples
    it yields the ``n`` discrete torques.
    """
    m = values.shape[-2]
    out = np.empty(values.shape[:-2] + (m + 1, values.shape[-1]), dtype=values.dtype)
    out[..., 0, :] = values[..., 0, :]
    if m > 1:
        out[..., 1:m, :] = values[..., 1:, :] - values[..., :-1, :]
    out[..., m, :] = -values[..., -1, :]
    return out


# ---------------------------------------------------------------------------
# Rod parameters and constitutive laws (upstream ``factory_function.allocate``)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RodParameters:
    """Discretisation and material parameters of a batch of rods.

    Every field carries an optional leading batch axis, so the same object can
    describe a single rod (arrays of shape ``(n, ...)``) or an assembly of
    identical rods (arrays of shape ``(rods, n, ...)``).
    """

    n_elements: int
    rest_lengths: np.ndarray  # (..., n)
    rest_voronoi_lengths: np.ndarray  # (..., n - 1)
    shear_diagonal: np.ndarray  # (..., n, 3)  = S diagonal
    bend_diagonal: np.ndarray  # (..., n - 1, 3)  = B diagonal
    inertia_diagonal: np.ndarray  # (..., n, 3)  = J diagonal
    mass: np.ndarray  # (..., n + 1) lumped nodal mass


def rod_parameters(
    n_elements: int | None = None,
    base_length: float | None = None,
    base_radius: float | None = None,
    density: float | None = None,
    youngs_modulus: float | None = None,
    shear_modulus: float | None = None,
) -> RodParameters:
    """Build the constitutive parameters of one uniform straight rod.

    Follows upstream ``factory_function.allocate``: ``A0 = pi*r^2``,
    ``I0_1 = A0^2/(4*pi)``, ``G = E/(2*(1+nu))`` with ``nu = 0.5`` when the
    shear modulus is not given, the Timoshenko factor ``alpha_c = 27/28``, and
    lumped nodal masses that each receive half of the adjacent element mass.

    Parameters
    ----------
    n_elements:
        Number of elements; the rod has ``n_elements + 1`` nodes.  Defaults to
        :data:`N_ELEMENTS`.
    base_length:
        Rest length of the rod (sum of the element rest lengths).  Defaults to
        :data:`ARM_LENGTH`.
    base_radius:
        Cross-section radius (constant along the rod).  Defaults to
        :data:`ARM_RADIUS`.
    density:
        Volumetric density.  Defaults to :data:`DENSITY`.
    youngs_modulus:
        Young's modulus ``E``.  Defaults to :data:`YOUNGS_MODULUS`.
    shear_modulus:
        Optional ``G``; defaults to ``E / (2 * (1 + 0.5))`` as upstream.

    Returns
    -------
    RodParameters
        Arrays with a single (unbatched) leading shape.
    """
    n_elements = N_ELEMENTS if n_elements is None else int(n_elements)
    base_length = ARM_LENGTH if base_length is None else float(base_length)
    base_radius = ARM_RADIUS if base_radius is None else float(base_radius)
    density = DENSITY if density is None else float(density)
    youngs_modulus = YOUNGS_MODULUS if youngs_modulus is None else float(youngs_modulus)

    if n_elements < 2:
        raise ValueError(f"n_elements must be >= 2, got {n_elements}")
    if base_length <= 0.0 or base_radius <= 0.0 or density <= 0.0:
        raise ValueError("base_length, base_radius and density must be positive")
    if youngs_modulus <= 0.0:
        raise ValueError("youngs_modulus must be positive")

    if shear_modulus is None:
        shear_modulus = youngs_modulus / (2.0 * (1.0 + POISSON_RATIO))
    if shear_modulus <= 0.0:
        raise ValueError("shear_modulus must be positive")

    rest_lengths = np.full(n_elements, base_length / n_elements, dtype=np.float64)
    area = math.pi * base_radius**2
    second_moment = area**2 / (4.0 * math.pi)

    shear_diagonal = np.empty((n_elements, 3), dtype=np.float64)
    shear_diagonal[:, 0] = TIMOSHENKO_FACTOR * shear_modulus * area
    shear_diagonal[:, 1] = TIMOSHENKO_FACTOR * shear_modulus * area
    shear_diagonal[:, 2] = youngs_modulus * area

    bend_diagonal = np.empty((n_elements - 1, 3), dtype=np.float64)
    bend_diagonal[:, 0] = youngs_modulus * second_moment
    bend_diagonal[:, 1] = youngs_modulus * second_moment
    bend_diagonal[:, 2] = shear_modulus * second_moment

    inertia_diagonal = np.empty((n_elements, 3), dtype=np.float64)
    inertia_diagonal[:, :] = density * second_moment * rest_lengths[:, None]

    volume = area * rest_lengths
    mass = np.zeros(n_elements + 1, dtype=np.float64)
    mass[:-1] += 0.5 * density * volume
    mass[1:] += 0.5 * density * volume

    rest_voronoi_lengths = 0.5 * (rest_lengths[1:] + rest_lengths[:-1])

    return RodParameters(
        n_elements=n_elements,
        rest_lengths=rest_lengths,
        rest_voronoi_lengths=rest_voronoi_lengths,
        shear_diagonal=shear_diagonal,
        bend_diagonal=bend_diagonal,
        inertia_diagonal=inertia_diagonal,
        mass=mass,
    )


def _stack_parameters(parameters: list[RodParameters]) -> RodParameters:
    """Stack per-rod parameters into one batched :class:`RodParameters`."""
    if not parameters:
        raise ValueError("at least one rod parameter set is required")
    n_elements = parameters[0].n_elements
    for item in parameters[1:]:
        if item.n_elements != n_elements:
            raise ValueError("all rods must share the same n_elements")
    return RodParameters(
        n_elements=n_elements,
        rest_lengths=np.stack([p.rest_lengths for p in parameters], axis=0),
        rest_voronoi_lengths=np.stack(
            [p.rest_voronoi_lengths for p in parameters], axis=0
        ),
        shear_diagonal=np.stack([p.shear_diagonal for p in parameters], axis=0),
        bend_diagonal=np.stack([p.bend_diagonal for p in parameters], axis=0),
        inertia_diagonal=np.stack(
            [p.inertia_diagonal for p in parameters], axis=0
        ),
        mass=np.stack([p.mass for p in parameters], axis=0),
    )


# ---------------------------------------------------------------------------
# Discrete elastic rod loads
# ---------------------------------------------------------------------------


def _geometry(position: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Element vectors, lengths and unit tangents (upstream geometry kernel)."""
    delta = position[..., 1:, :] - position[..., :-1, :]
    # Upstream adds 1e-14 to guard against ghost/zero lengths.
    lengths = np.linalg.norm(delta, axis=-1) + 1e-14
    tangents = delta / lengths[..., None]
    return delta, lengths, tangents


def _bending_twist_strain(
    directors: np.ndarray, rest_voronoi_lengths: np.ndarray
) -> np.ndarray:
    """Curvature/twist vector ``kappa`` per Voronoi element."""
    return _relative_rotation_axes(directors) / rest_voronoi_lengths[..., None]


def _internal_force(
    directors: np.ndarray, stress: np.ndarray, dilatation: np.ndarray
) -> np.ndarray:
    """Nodal internal forces, ``difference(Q n / e)`` (upstream kernel).

    ``Q n`` rotates the material-frame stress into world coordinates, so the
    zero-ghost difference of neighbouring element stresses is rotationally
    covariant (upstream's ``cosserat_internal_stress`` loop is exactly this
    product because it stores director *rows*).
    """
    world_stress = np.einsum("...ij,...j->...i", directors, stress)
    return _forward_difference(world_stress / dilatation[..., None])


def _internal_torque(
    tangents: np.ndarray,
    directors: np.ndarray,
    stress: np.ndarray,
    couple: np.ndarray,
    lengths: np.ndarray,
    dilatation: np.ndarray,
    omega: np.ndarray,
    parameters: RodParameters,
) -> np.ndarray:
    """Per-element internal torques (reduced three-term subset).

    Kept terms (upstream ``_compute_internal_torques``), all written in the
    world frame used by this port's director update:

    ``Delta(tau / eps^3)``
        zero-ghost difference of the element couple divided by the Voronoi
        dilatation cubed.  The material-frame couple of element ``k`` is
        rotated into the world frame with that element's own directors before
        differencing, so neighbouring frames are compared in a common basis
        (upstream can subtract them directly only because its rods are
        integrated close to their reference orientation);
    ``(Q t x n) * l_rest``
        shear/stretch couple, equivalently ``t x (Q n)`` in world coordinates;
    ``(J w / e) x w``
        Lagrangian transport of the angular momentum.  With the isotropic
        inertia this port is specified to use, the term is identically zero;
        it is kept for parity with upstream.

    The ``A[(kappa x tau) * Dhat / eps^3]`` and ``(J w / e^2) * de/dt`` terms
    are dropped (see :data:`ADAPTED_NOTES`).
    """
    voronoi_lengths = 0.5 * (lengths[..., 1:] + lengths[..., :-1])
    eps = voronoi_lengths / parameters.rest_voronoi_lengths

    # Rotate each material couple into the world frame with its own frame.
    world_couple = np.einsum("...ij,...j->...i", directors[..., :-1, :, :], couple)
    torques = _forward_difference(world_couple / eps[..., None] ** 3)

    world_stress = np.einsum("...ij,...j->...i", directors, stress)
    torques = torques + _cross(tangents, world_stress) * parameters.rest_lengths[
        ..., None
    ]

    j_omega = parameters.inertia_diagonal * omega / dilatation[..., None]
    torques = torques + _cross(j_omega, omega)

    # Sign convention: upstream's ``_get_rotation_matrix`` is the *inverse*
    # Rodrigues matrix (its explicit entries are those of R(-angle)), and its
    # torque is the material-frame couple.  This port updates Q <- R(dt*W) Q
    # with that same matrix, i.e. it rotates the frames by -dt*W, so its angular
    # velocity carries the opposite sign and the whole discrete torque changes
    # sign.  Verified against the discrete strain-energy gradient
    # (q = -dU/dtheta): without the sign the scheme anti-damps and blows up,
    # with it the total energy is conserved to O(dt) for an arbitrary rod
    # orientation.
    return -torques


def _rod_loads(
    position: np.ndarray,
    directors: np.ndarray,
    velocity: np.ndarray,
    omega: np.ndarray,
    parameters: RodParameters,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Internal forces, internal torques and dilatation of a rod batch.

    Returns ``(forces, torques, dilatation)`` with shapes ``(..., n+1, 3)``,
    ``(..., n, 3)`` and ``(..., n)``.  ``velocity`` is accepted for signature
    parity with the upstream kernel; it enters only through ``omega``.
    """
    del velocity  # only omega enters the retained torque terms
    _, lengths, tangents = _geometry(position)
    dilatation = lengths / parameters.rest_lengths

    local_tangent = np.einsum("...ji,...j->...i", directors, tangents)
    sigma = dilatation[..., None] * local_tangent - _E3
    stress = sigma * parameters.shear_diagonal

    kappa = _bending_twist_strain(directors, parameters.rest_voronoi_lengths)
    couple = kappa * parameters.bend_diagonal

    forces = _internal_force(directors, stress, dilatation)
    torques = _internal_torque(
        tangents,
        directors,
        stress,
        couple,
        lengths,
        dilatation,
        omega,
        parameters,
    )
    return forces, torques, dilatation


def _accelerations(
    forces: np.ndarray,
    torques: np.ndarray,
    dilatation: np.ndarray,
    parameters: RodParameters,
) -> tuple[np.ndarray, np.ndarray]:
    """Linear and angular accelerations (upstream ``_update_accelerations``)."""
    linear = forces / parameters.mass[..., None]
    angular = torques * dilatation[..., None] / parameters.inertia_diagonal
    return linear, angular


def _internal_forces(
    position: np.ndarray,
    directors: np.ndarray,
    velocity: np.ndarray | None = None,
    omega: np.ndarray | None = None,
    parameters: RodParameters | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Internal nodal forces and element torques of a rod.

    Test/diagnostic entry point to the upstream load kernels.  A straight,
    undeformed, resting rod must return (numerically) zero for both.

    Parameters
    ----------
    position:
        Node positions of shape ``(..., n + 1, 3)``.
    directors:
        Element frames of shape ``(..., n, 3, 3)``, columns are the directors.
    velocity:
        Optional nodal velocities, ``(..., n + 1, 3)``; unused by the retained
        torque terms but accepted for parity with the upstream kernel.
    omega:
        Optional element angular velocities, ``(..., n, 3)``.
    parameters:
        Constitutive parameters; defaults to :func:`rod_parameters` for the arm
        discretisation.

    Returns
    -------
    tuple of numpy.ndarray
        ``(forces, torques)`` with shapes ``(..., n + 1, 3)`` and
        ``(..., n, 3)``.
    """
    position = np.asarray(position, dtype=np.float64)
    directors = np.asarray(directors, dtype=np.float64)
    if parameters is None:
        parameters = rod_parameters()
    if velocity is None:
        velocity = np.zeros_like(position)
    if omega is None:
        omega = np.zeros(directors.shape[:-2] + (3,), dtype=np.float64)
    forces, torques, _ = _rod_loads(
        position, directors, velocity, omega, parameters
    )
    return forces, torques


def straight_rod_state(
    n_elements: int = N_ELEMENTS,
    base_length: float = ARM_LENGTH,
    base_radius: float = ARM_RADIUS,
    direction: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Positions and director frames of a straight rod along ``direction``.

    The frame is ``d3 = tangent``, ``d1 = normal``, ``d2 = d3 x d1``, matching
    upstream ``allocate``'s director convention.

    Returns
    -------
    tuple of numpy.ndarray
        ``(position, directors)`` with shapes ``(n + 1, 3)`` and
        ``(n, 3, 3)``.
    """
    if direction is None:
        direction = np.array([0.0, 0.0, 1.0])
    tangent = np.asarray(direction, dtype=np.float64)
    norm = np.linalg.norm(tangent)
    if norm <= 0.0:
        raise ValueError("direction must be non-zero")
    tangent = tangent / norm
    normal = _perpendicular(tangent)

    parameter = base_length / n_elements
    nodes = np.arange(n_elements + 1, dtype=np.float64) * parameter
    position = nodes[:, None] * tangent[None, :]

    directors = np.empty((n_elements, 3, 3), dtype=np.float64)
    directors[:, :, 0] = normal
    directors[:, :, 1] = np.cross(tangent, normal)
    directors[:, :, 2] = tangent
    return position, directors


def _perpendicular(tangent: np.ndarray) -> np.ndarray:
    """A deterministic unit vector perpendicular to every row of ``tangent``."""
    tangent = np.atleast_2d(tangent)
    # Pick the coordinate axis least aligned with the tangent, then orthogonalise.
    axis_index = np.argmin(np.abs(tangent), axis=-1)
    axis = np.zeros_like(tangent)
    np.put_along_axis(axis, axis_index[..., None], 1.0, axis=-1)
    normal = axis - tangent * np.sum(axis * tangent, axis=-1, keepdims=True)
    return normal / np.linalg.norm(normal, axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# Assembly: scene layout and time integration
# ---------------------------------------------------------------------------


def _sphere_directions(count: int) -> np.ndarray:
    """Deterministic near-uniform directions on the unit sphere.

    Uses the Fibonacci (golden-angle) construction so that the arms of the
    crown are spread over the whole sphere, as an octopus arm array.
    """
    index = np.arange(count, dtype=np.float64)
    z = 1.0 - 2.0 * (index + 0.5) / count
    radius = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
    azimuth = index * (math.pi * (3.0 - math.sqrt(5.0)))
    return np.stack([radius * np.cos(azimuth), radius * np.sin(azimuth), z], axis=-1)


def _smooth_ramp(time: float, duration: float) -> float:
    """Smoothstep ramp from 0 to 1 over ``duration`` seconds."""
    if time <= 0.0:
        return 0.0
    if time >= duration:
        return 1.0
    u = time / duration
    return u * u * (3.0 - 2.0 * u)


class _RodAssembly:
    """A batch of identical-discretisation rods sharing one integrator.

    The assembly owns the full state (positions, element frames, velocities,
    angular velocities) as arrays with a leading rod axis, so one NumPy pass
    advances every rod.  Rods are dynamically independent: they share only the
    visual base region.
    """

    def __init__(
        self,
        directions: np.ndarray,
        lengths: np.ndarray,
        radii: np.ndarray,
        field_gain: np.ndarray,
        wave_amplitude: np.ndarray,
        wave_rate: np.ndarray,
        wave_number: np.ndarray,
        wave_phase: np.ndarray,
        n_elements: int = N_ELEMENTS,
    ) -> None:
        directions = np.asarray(directions, dtype=np.float64)
        directions = directions / np.linalg.norm(directions, axis=-1, keepdims=True)
        self.directions = directions
        self.n_elements = int(n_elements)
        self.n_rods = directions.shape[0]

        self.parameters = _stack_parameters(
            [
                rod_parameters(
                    n_elements=self.n_elements,
                    base_length=float(length),
                    base_radius=float(radius),
                )
                for length, radius in zip(lengths, radii)
            ]
        )

        self.roots = directions * BASE_CLUSTER_RADIUS
        normals = _perpendicular(directions)
        self.normals = normals
        self.binormals = np.cross(directions, normals)

        self._s = np.linspace(0.0, 1.0, self.n_elements + 1)
        node_offsets = self._s * np.asarray(lengths, dtype=np.float64)[:, None]
        self.position = self.roots[:, None, :] + (
            directions[:, None, :] * node_offsets[..., None]
        )

        directors = np.empty((self.n_rods, self.n_elements, 3, 3), dtype=np.float64)
        directors[:, :, :, 0] = normals[:, None, :]
        directors[:, :, :, 1] = np.cross(directions, normals)[:, None, :]
        directors[:, :, :, 2] = directions[:, None, :]
        self.directors = directors
        self.root_directors = directors[:, 0, :, :].copy()

        self.velocity = np.zeros_like(self.position)
        self.omega = np.zeros((self.n_rods, self.n_elements, 3), dtype=np.float64)

        self.field_gain = np.asarray(field_gain, dtype=np.float64)
        self.wave_amplitude = np.asarray(wave_amplitude, dtype=np.float64)
        self.wave_rate = np.asarray(wave_rate, dtype=np.float64)
        self.wave_number = np.asarray(wave_number, dtype=np.float64)
        self.wave_phase = np.asarray(wave_phase, dtype=np.float64)

    # -- actuation ---------------------------------------------------------

    def _external_acceleration(self, time: float) -> np.ndarray:
        """Authored external acceleration field, shape ``(rods, n + 1, 3)``.

        The dominant term is a body acceleration that ramps up over
        :data:`DRIVE_RAMP_TIME`: mostly downward, with a horizontal component
        turning slowly about the vertical axis so the crown sweeps and coils.
        A travelling lateral wave, expressed in each rod's material
        ``d1``/``d2`` directions, ripples along the arms and drives the two
        flagella independently.  The turn rate is kept well below the rod's
        lowest bending frequency so that the arms follow it quasi-statically
        over the animation window instead of averaging it out.
        """
        ramp = _smooth_ramp(time, DRIVE_RAMP_TIME)
        spin = DRIVE_SPIN_RATE * time
        field = np.array(
            [
                DRIVE_SWIRL * math.cos(spin),
                DRIVE_SWIRL * math.sin(spin),
                DRIVE_VERTICAL,
            ],
            dtype=np.float64,
        )
        field *= DRIVE_ACCEL * ramp

        phase = (
            self.wave_rate[:, None] * time
            + self.wave_phase[:, None]
            - 2.0 * math.pi * self.wave_number[:, None] * self._s[None, :]
        )
        wave = self.wave_amplitude[:, None] * ramp
        return (
            field[None, None, :] * self.field_gain[:, None, None]
            + self.normals[:, None, :] * (wave * np.sin(phase))[..., None]
            + self.binormals[:, None, :]
            * (WAVE_TWIST_RATIO * wave * np.cos(phase))[..., None]
        )

    # -- integrator --------------------------------------------------------

    def _clamp_root(self) -> None:
        """Enforce the clamped base: pin node 0 and hold its frame fixed."""
        self.position[..., 0, :] = self.roots
        self.velocity[..., 0, :] = 0.0
        self.omega[..., 0, :] = 0.0
        self.directors[..., 0, :, :] = self.root_directors

    def step(self, time: float, dt: float) -> None:
        """One symplectic Euler step (upstream ``update_dynamics/kinematics``)."""
        forces, torques, dilatation = _rod_loads(
            self.position, self.directors, self.velocity, self.omega, self.parameters
        )
        external = self._external_acceleration(time) * self.parameters.mass[
            ..., None
        ]
        linear, angular = _accelerations(
            forces + external, torques, dilatation, self.parameters
        )

        self.velocity += dt * linear
        self.omega += dt * angular

        damping = math.exp(-DAMPING_RATE * dt)
        self.velocity *= damping
        self.omega *= damping

        self.position += dt * self.velocity
        rotation = _rotation_matrices(dt, self.omega)
        self.directors[...] = np.matmul(rotation, self.directors)
        self._clamp_root()


def _make_assembly() -> _RodAssembly:
    """Author the scene: 7-arm crown plus 2 independent flagella."""
    arm_directions = _sphere_directions(ARM_COUNT)
    flagella_directions = np.array(
        [
            [0.62, 0.58, 0.53],
            [-0.74, -0.46, 0.49],
        ],
        dtype=np.float64,
    )
    directions = np.concatenate([arm_directions, flagella_directions], axis=0)
    rod_count = directions.shape[0]

    is_arm = np.zeros(rod_count, dtype=bool)
    is_arm[:ARM_COUNT] = True

    lengths = np.where(is_arm, ARM_LENGTH, FLAGELLA_LENGTH)
    radii = np.where(is_arm, ARM_RADIUS, FLAGELLA_RADIUS)
    field_gain = np.where(is_arm, 1.0, 0.55)
    wave_amplitude = np.where(is_arm, ARM_WAVE_AMP, FLAGELLA_WAVE_AMP)
    wave_rate = np.where(is_arm, ARM_WAVE_RATE, FLAGELLA_WAVE_RATE)
    wave_number = np.where(is_arm, ARM_WAVE_NUMBER, FLAGELLA_WAVE_NUMBER)

    wave_phase = np.empty(rod_count, dtype=np.float64)
    wave_phase[:ARM_COUNT] = np.linspace(0.0, 2.0 * math.pi * 0.8, ARM_COUNT)
    wave_phase[ARM_COUNT:] = [0.0, math.pi]

    return _RodAssembly(
        directions=directions,
        lengths=lengths,
        radii=radii,
        field_gain=field_gain,
        wave_amplitude=wave_amplitude,
        wave_rate=wave_rate,
        wave_number=wave_number,
        wave_phase=wave_phase,
    )


# ---------------------------------------------------------------------------
# Trajectory cache (solved once, then O(1) lookups)
# ---------------------------------------------------------------------------

_TRAJECTORY: dict[str, np.ndarray] | None = None
_GEOMETRY_CACHE: dict[float, dict[str, np.ndarray | int]] = {}


def _cached_trajectory() -> dict[str, np.ndarray]:
    """Solve (once) and return the cached trajectory.

    Returns
    -------
    dict
        ``frames`` of shape ``(FRAME_COUNT, rods, n + 1, 3)`` recorded at
        ``frame / FPS``, plus the per-rod ``rest_lengths``, ``roots`` and
        ``directions`` used to build the scene.  Exposed as a diagnostic hook
        for the stability test.
    """
    global _TRAJECTORY
    if _TRAJECTORY is not None:
        return _TRAJECTORY

    assembly = _make_assembly()
    node_count = N_ELEMENTS + 1
    frames = np.empty(
        (FRAME_COUNT, assembly.n_rods, node_count, 3), dtype=np.float64
    )
    time = 0.0
    for frame in range(FRAME_COUNT):
        frames[frame] = assembly.position
        for _ in range(SUBSTEPS_PER_FRAME):
            assembly.step(time, DT)
            time += DT

    _TRAJECTORY = {
        "frames": frames,
        "rest_lengths": assembly.parameters.rest_lengths[:, 0].copy(),
        "roots": assembly.roots.copy(),
        "directions": assembly.directions.copy(),
    }
    return _TRAJECTORY


# ---------------------------------------------------------------------------
# Rendering: resolution-dependent resampling and topology
# ---------------------------------------------------------------------------


def _render_samples(resolution: float) -> int:
    """Number of rendered samples per rod at ``resolution``."""
    if not math.isfinite(resolution) or resolution <= 0.0:
        raise ValueError(f"resolution must be a positive number, got {resolution!r}")
    samples = int(round((N_ELEMENTS + 1) * float(resolution)))
    return max(RENDER_MIN_SAMPLES, min(RENDER_MAX_SAMPLES, samples))


def _resampling_stencil(
    n_elements: int, n_samples: int
) -> tuple[np.ndarray, np.ndarray]:
    """Clamped uniform Catmull-Rom stencil for one solved centreline.

    Returns ``(indices, weights)``, both of shape ``(n_samples, 4)``, so that
    ``samples[t] = sum_j weights[t, j] * nodes[indices[t, j]]``.  For
    ``n_samples == n_elements + 1`` the stencil reproduces the solver nodes
    exactly (``u = 0`` on every sample).
    """
    nodes = np.arange(n_elements + 1, dtype=np.float64)
    parameter = np.linspace(0.0, n_elements, n_samples)
    segment = np.clip(np.floor(parameter).astype(np.int64), 0, n_elements - 1)
    frac = parameter - segment

    indices = np.stack(
        [
            np.clip(segment - 1, 0, n_elements),
            segment,
            segment + 1,
            np.clip(segment + 2, 0, n_elements),
        ],
        axis=-1,
    ).astype(np.int64)

    u = frac
    weights = 0.5 * np.stack(
        [
            -u + 2.0 * u**2 - u**3,
            2.0 - 5.0 * u**2 + 3.0 * u**3,
            u + 4.0 * u**2 - 3.0 * u**3,
            -u**2 + u**3,
        ],
        axis=-1,
    )
    del nodes
    return indices, weights


_OCTAHEDRON_SIGNS = np.array(
    [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)
#: The 12 octahedron edges (opposite vertex pairs, i.e. i // 2 == j // 2, removed).
_OCTAHEDRON_EDGES = np.array(
    [(i, j) for i in range(6) for j in range(i + 1, 6) if i // 2 != j // 2],
    dtype=np.int64,
)


def _resolution_geometry(resolution: float) -> dict[str, object]:
    """Build (and cache) the resolution-dependent render topology.

    Point layout: ``[rod 0 samples | ... | rod R-1 samples | rod 0 markers | ...
    | rod R-1 markers | base point]``.  Only the sampled positions change with
    time; edges, part ids, scalars and marker points are static.
    """
    key = round(float(resolution), 9)
    cached = _GEOMETRY_CACHE.get(key)
    if cached is not None:
        return cached

    trajectory = _cached_trajectory()
    roots = trajectory["roots"]
    rod_count = roots.shape[0]
    n_samples = _render_samples(resolution)
    sample_indices, weights = _resampling_stencil(N_ELEMENTS, n_samples)

    edges: list[np.ndarray] = []
    part_ids: list[np.ndarray] = []
    scalars: list[np.ndarray] = []

    for rod in range(rod_count):
        offset = rod * n_samples
        segments = np.arange(n_samples - 1, dtype=np.int64) + offset
        edges.append(np.stack([segments, segments + 1], axis=-1))
        part_ids.append(np.full(n_samples, rod, dtype=np.int64))
        scalars.append(np.linspace(0.0, 1.0, n_samples))

    marker_offset = rod_count * n_samples
    markers = np.empty((rod_count * 6, 3), dtype=np.float64)
    marker_edges: list[np.ndarray] = []
    for rod in range(rod_count):
        block = marker_offset + rod * 6
        markers[rod * 6 : (rod + 1) * 6] = (
            roots[rod][None, :] + MARKER_RADIUS * _OCTAHEDRON_SIGNS
        )
        marker_edges.append(_OCTAHEDRON_EDGES + block)
        spokes = np.stack(
            [
                np.full(6, rod * n_samples, dtype=np.int64),
                np.arange(6, dtype=np.int64) + block,
            ],
            axis=-1,
        )
        marker_edges.append(spokes)
        part_ids.append(np.full(6, rod, dtype=np.int64))
        scalars.append(np.zeros(6, dtype=np.float64))

    base_index = marker_offset + rod_count * 6
    base_point = np.zeros((1, 3), dtype=np.float64)
    star_sources = np.arange(rod_count, dtype=np.int64) * n_samples
    star_edges = np.stack(
        [
            np.full(rod_count, base_index, dtype=np.int64),
            star_sources,
        ],
        axis=-1,
    )

    parts = rod_count + 1
    result: dict[str, object] = {
        "n_samples": n_samples,
        "indices": sample_indices,
        "weights": weights,
        "edges": np.concatenate(edges + marker_edges + [star_edges], axis=0).astype(
            np.int64
        ),
        "part_ids": np.concatenate(part_ids + [np.full(1, rod_count, dtype=np.int64)]),
        "scalars": np.concatenate(scalars + [np.zeros(1)]),
        "markers": markers,
        "base_point": base_point,
        "part_count": parts,
    }
    _GEOMETRY_CACHE[key] = result
    return result


def _resample(state: np.ndarray, geometry: dict[str, object]) -> np.ndarray:
    """Clamped Catmull-Rom resampling of ``(rods, n + 1, 3)`` centreline nodes."""
    indices = geometry["indices"]
    weights = geometry["weights"]
    gathered = state[:, indices, :]  # (rods, samples, 4, 3)
    return np.sum(gathered * weights[None, :, :, None], axis=2)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

#: Wall-clock length of one full animation loop, in seconds.
DURATION = FRAME_COUNT / FPS


def _frame_index(t: float) -> int:
    """Map an animation time in seconds onto a cached frame index.

    The clip is :data:`DURATION` seconds long and loops, so ``t`` is wrapped
    modulo the duration; non-finite times fall back to the first frame.
    """
    time = float(t)
    if not math.isfinite(time):
        return 0
    phase = time % DURATION
    index = int(round(phase * FPS))
    return min(max(index, 0), FRAME_COUNT - 1)


def warm(resolution: float = 1.0) -> None:
    """Solve the trajectory and build the render topology for ``resolution``.

    Call once before animating so that :func:`model_fn` is a pure O(1) lookup
    plus a cheap resampling step.  Repeated calls are no-ops (cached).
    """
    _cached_trajectory()
    _resolution_geometry(float(resolution))


def model_fn(resolution: float, t: float) -> dict[str, np.ndarray]:
    """Return the scene geometry at animation time ``t`` (seconds).

    Parameters
    ----------
    resolution:
        Render density multiplier.  The solver always uses
        ``N_ELEMENTS = 40`` elements; ``resolution`` only changes the number
        of rendered samples per rod,
        ``clip(round(41 * resolution), 16, 201)``.
    t:
        Animation time in **seconds**, matching the library callback
        (``ConnectedModel.from_callback`` samples ``t = t_start + i / fps``).
        The clip is ``FRAME_COUNT / FPS`` seconds long; ``t`` is wrapped modulo
        that duration and mapped to the nearest cached frame, so looping
        viewers replay the motion continuously.

    Returns
    -------
    dict
        ``points`` ``(N, 3)`` float64, ``edges`` ``(M, 2)`` int64, ``part_ids``
        ``(N,)`` int64 and ``scalars`` ``(N,)`` float64 (per-point normalised
        arc length, an auxiliary colouring quantity).
    """
    geometry = _resolution_geometry(resolution)
    frames = _cached_trajectory()["frames"]

    frame_index = _frame_index(t)
    sampled = _resample(frames[frame_index], geometry)

    points = np.concatenate(
        [
            sampled.reshape(-1, 3),
            geometry["markers"],
            geometry["base_point"],
        ],
        axis=0,
    )
    return {
        "points": np.ascontiguousarray(points, dtype=np.float64),
        "edges": geometry["edges"].copy(),
        "part_ids": geometry["part_ids"].copy(),
        "scalars": geometry["scalars"].copy(),
    }



