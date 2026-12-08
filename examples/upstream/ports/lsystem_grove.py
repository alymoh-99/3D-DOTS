"""3D L-system grove -- adapted from ``Hiestaa/3D-Lsystem``.

Upstream project: https://github.com/Hiestaa/3D-Lsystem
Upstream authors: Romain G
License: The MIT License (MIT), Copyright (c) 2013 Romain G
Verbatim license: ``examples/upstream/licenses/lsystem3d-LICENSE.txt``.

This module is an **adapted reduction** of the upstream project.  It keeps only
the parts that produce mathematics -- the 3D turtle rotations/forward moves and
the bracketed parametric L-system rewrite engine -- and drops all pygame /
PyOpenGL drawing, shaders, the UI and the Python 2.7 era code.  Everything is
re-expressed with NumPy arrays and Python 3 typing so the result can drive a
plain point/edge viewer.

What is reimplemented faithfully
--------------------------------
* Turtle state: position + a single heading unit vector + colour, with no
  tracked up-vector.  Rotations act on the heading about *world* axes, exactly
  as in upstream ``turtle/Turtle.py``::

      rotX(a): (x, y cos - z sin, y sin + z cos)
      rotY(a): (x cos + z sin, y, -x sin + z cos)
      rotZ(a): (x cos - y sin, x sin + y cos, z)

  The ``irot*`` variants are the same with the angle negated.  Here they are
  exposed as 3x3 matrices (:func:`rot_x`, :func:`rot_y`, :func:`rot_z`,
  :func:`irot_x`, ...) which is equivalent because a whole branch heading is
  the product of its rotation matrices.
* ``forward(step)`` advances ``position += step * heading``.
* ``push()`` / ``pop()`` save and restore ``(position, heading)``; colour is
  dropped because geometry does not use it.
* Initial state from upstream ``Conf.py``: position ``(0, 0, 0)``, heading
  ``(0, 1, 0)`` (grow along +Y), colour ``(0.5, 0.25, 0.0)``.
* Three shipped grammars:
    - **Tree3** (``lsystem/Tree3.py``), ``angle = pi/8``, ``segment = 1``,
      ``F -> IFF[Y-FF][Y+FF][Y<FF][Y>FF]``.
    - **Tree5** (``lsystem/Tree5.py``), ``angle = pi/4``, ``segment = 5``,
      parametric shrinking branch lengths with factor ``0.6``::

          T(x) -> I T(x) F(x)
          F(x) -> I F(x) [+Y F(0.6x)] [-Y F(0.6x)] [<Y F(0.6x)] [>Y F(0.6x)]

    - **HilbertCurve3D** (``lsystem/HilbertCurve3D.py``), ``angle = pi/2``,
      ``segment = 1``, ``X -> ^<XF^<XFX-F^>>XFX&F+>>XFX-F>X->``.
* Prefix growth: upstream ``LSystem.update`` / ``inc_max_step`` renders only a
  prefix of the command stream (``AUTORUN_STEP = 5`` symbols per frame).  Here
  the fully grown geometry is precomputed once per resolution and each frame
  shows the first ``k(t)`` segments of that precomputation.

Dropped upstream behaviour
--------------------------
* pygame / OpenGL / GLUT windows, shaders, VBO drawing, keyboard controls and
  the forest viewer.
* Python 2.7 syntax and the ``Vector`` helper class.
* Stochastic jitter (``Turtle.randomize`` / ``LSStochRange``): Tree3 is
  stochastic upstream, this port is deterministic.
* Colour transitions (``setColor`` / ``nextColor``): colours are replaced by
  part ids.

Deviations / additions
----------------------
* **Axis remapping.**  The Hilbert grammar declares a *different* symbol table
  from the two trees: there ``^``/``&`` rotate about X and ``<``/``>`` about Y.
  Each grammar carries its own symbol -> rotation table (``TREE_AXIS_MAP`` and
  ``HILBERT_AXIS_MAP``); do not mix them.
* **Segment caps / graceful degradation.**  Upstream Tree3 replaces one ``F``
  with a string containing ten ``F`` symbols, so a full-depth expansion has
  ``10**depth`` forward moves (``10**6 = 1,000,000`` at the shipped depth 6, not
  ``5**6``; five is the number of branch groups, not the number of moves).
  Expanding that is impossible under the shared point cap, so the geometry
  depth is clipped (Tree3 to 4, Tree5 to 7, Hilbert to 5).  Expansion also
  carries a hard symbol budget (``SYMBOL_CAP``) and the build degrades a plant
  one depth level at a time if the global ``MAX_POINTS`` / ``MAX_EDGES`` would
  be exceeded.
* **Grove composition.**  Four plants share one world: a large Tree5, two
  smaller Tree3 (different depth/yaw/scale) and a HilbertCurve3D knot used as a
  garden sculpture.  Each plant is normalised to a target height, rotated and
  placed with a fixed 3x3 rotation + translation.
* **Edges.**  Vertices are unique per branch *chain*: every chain owns its own
  start vertex even when it shares coordinates with a fork.  Edges are
  ``(k, k+1)`` inside a chain only, so there are no cross-branch edges and no
  duplicate index pairs.
* **Growth animation + wind.**  ``k(t) = floor(growth_fraction(t) * segments)``
  with ``growth_fraction(0) = 0.25`` and a smoothstep ramp to 1.0 over
  ``GROWTH_SECONDS`` (the viewer embeds the ``t = 0`` frame as its base
  geometry, so frame 0 already shows a meaningful quarter-grown grove and the
  point count still scales with resolution); after full growth the whole grove
  sways about the world origin by
  ``SWAY_AMPLITUDE * sin(2*pi*t/SWAY_PERIOD)``.
* **Parts.**  Seven parts: two per tree plant (chain depth 0 = trunk, depth >= 1
  = branches) plus one for the Hilbert knot.  See ``PART_COUNT``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Public contract
# ---------------------------------------------------------------------------

NAME = "lsystem_grove"
TITLE = "3D L-system grove"
UPSTREAM = "https://github.com/Hiestaa/3D-Lsystem"
UPSTREAM_AUTHORS = "Romain G"
UPSTREAM_LICENSE = "MIT"
LICENSE_FILE = "licenses/lsystem3d-LICENSE.txt"

ADAPTED_NOTES = """\
Adapted from Hiestaa/3D-Lsystem (MIT, Copyright (c) 2013 Romain G).
Reimplemented with NumPy: the world-axis 3x3 turtle rotations rotX/rotY/rotZ
and their inverses, forward movement, push/pop state, and the Tree3, Tree5
(parametric shrinking length, factor 0.6) and HilbertCurve3D grammars.  Each
grammar carries its own symbol -> axis table because Hilbert remaps ^/& to X
and </> to Y.  Dropped: pygame/OpenGL/pygame drawing, shaders and UI, Python
2.7 code, and stochastic jitter.  Added: a four-plant grove (large Tree5, two
Tree3, one Hilbert knot), segment-indexed prefix growth that starts at a
quarter-grown first frame, a smoothstep ramp, and a gentle post-growth wind
sway, per-chain edges, seven part ids, and hard segment/point caps with
graceful depth degradation (Tree3 is capped at depth 4 because its rule has ten
F symbols per replacement, i.e. 10**depth moves, not 5**depth)."""

FRAME_COUNT = 96
FPS = 30.0

# Upstream ``Conf.py`` turtle defaults.
INIT_POS: tuple[float, float, float] = (0.0, 0.0, 0.0)
INIT_HEADING: tuple[float, float, float] = (0.0, 1.0, 0.0)
INIT_COLOR: tuple[float, float, float] = (0.5, 0.25, 0.0)

#: Hard global caps shared with the example viewer contract.
MAX_POINTS = 120_000
MAX_EDGES = 240_000

#: Hard cap on expanded grammar symbols; protects against rule explosion.
SYMBOL_CAP = 400_000

#: Number of parts (two per tree plant + one sculpture).
PART_COUNT = 7

#: Seconds of the ~3.2 s frame window spent growing before the sway starts.
GROWTH_SECONDS = 2.4
#: Frame 0 already shows this fraction of every plant (the viewer embeds the
#: first frame as base geometry, so an empty ``t = 0`` scene is undesirable).
BASE_GROWTH_FRACTION = 0.25
SWAY_AMPLITUDE = 0.035
SWAY_PERIOD = 2.5

# ---------------------------------------------------------------------------
# Turtle maths (upstream `turtle/Turtle.py`)
# ---------------------------------------------------------------------------


def _rotation_axis(axis: str, angle: float) -> np.ndarray:
    """Return the upstream 3x3 heading rotation for ``axis`` at ``angle``."""

    c = math.cos(angle)
    s = math.sin(angle)
    if axis == "x":
        return np.array(
            ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=np.float64
        )
    if axis == "y":
        return np.array(
            ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), dtype=np.float64
        )
    if axis == "z":
        return np.array(
            ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64
        )
    raise ValueError(f"unknown rotation axis {axis!r}")


def rotation_matrix(axis: str, angle: float) -> np.ndarray:
    """Rotation matrix applying the upstream heading formula about a world axis."""

    return _rotation_axis(axis, angle)


def rot_x(angle: float) -> np.ndarray:
    """Upstream ``Turtle.rotX``: rotate the heading about world +X."""

    return _rotation_axis("x", angle)


def rot_y(angle: float) -> np.ndarray:
    """Upstream ``Turtle.rotY``: rotate the heading about world +Y."""

    return _rotation_axis("y", angle)


def rot_z(angle: float) -> np.ndarray:
    """Upstream ``Turtle.rotZ``: rotate the heading about world +Z."""

    return _rotation_axis("z", angle)


def irot_x(angle: float) -> np.ndarray:
    """Upstream ``Turtle.irotX`` (same formula with the angle negated)."""

    return _rotation_axis("x", -angle)


def irot_y(angle: float) -> np.ndarray:
    """Upstream ``Turtle.irotY``."""

    return _rotation_axis("y", -angle)


def irot_z(angle: float) -> np.ndarray:
    """Upstream ``Turtle.irotZ``."""

    return _rotation_axis("z", -angle)


# ---------------------------------------------------------------------------
# Grammar definitions
# ---------------------------------------------------------------------------

#: ``(axis, sign, angle multiplier)`` per rotation symbol.
RotationMap = Mapping[str, tuple[str, float, float]]

#: Tree3 / Tree5 share the upstream symbol table: ``^`` is a Y rotation and
#: ``<`` is an X rotation.  ``|`` is a doubled X rotation (``LSAngle * 2``).
TREE_AXIS_MAP: dict[str, tuple[str, float, float]] = {
    "+": ("z", 1.0, 1.0),
    "-": ("z", -1.0, 1.0),
    "^": ("y", 1.0, 1.0),
    "&": ("y", -1.0, 1.0),
    "<": ("x", 1.0, 1.0),
    ">": ("x", -1.0, 1.0),
    "|": ("x", 1.0, 2.0),
}

#: HilbertCurve3D remaps the axes: ``^`` is an X rotation and ``<`` a Y one.
HILBERT_AXIS_MAP: dict[str, tuple[str, float, float]] = {
    "+": ("z", 1.0, 1.0),
    "-": ("z", -1.0, 1.0),
    "^": ("x", 1.0, 1.0),
    "&": ("x", -1.0, 1.0),
    "<": ("y", 1.0, 1.0),
    ">": ("y", -1.0, 1.0),
}

Token = tuple[str, float]

# ``I`` and ``Y`` only set colours upstream; they are kept as no-op tokens so the
# token stream stays a faithful record of the rewrite output.
_TREE3_EXPANSION: tuple[Token, ...] = tuple(
    (symbol, 1.0 if symbol == "F" else 0.0)
    for symbol in "IFF[Y-FF][Y+FF][Y<FF][Y>FF]"
)
_HILBERT_EXPANSION: tuple[Token, ...] = tuple(
    (symbol, 1.0 if symbol == "F" else 0.0)
    for symbol in "^<XF^<XFX-F^>>XFX&F+>>XFX-F>X->"
)

_TREE5_SHRINK = 0.6


def _tree3_rule(symbol: str, value: float) -> Sequence[Token] | None:
    """Upstream Tree3: ``F -> IFF[Y-FF][Y+FF][Y<FF][Y>FF]``."""

    return _TREE3_EXPANSION if symbol == "F" else None


def _hilbert_rule(symbol: str, value: float) -> Sequence[Token] | None:
    """Upstream HilbertCurve3D: ``X -> ^<XF^<XFX-F^>>XFX&F+>>XFX-F>X->``."""

    return _HILBERT_EXPANSION if symbol == "X" else None


def _tree5_rule(symbol: str, value: float) -> Sequence[Token] | None:
    """Upstream Tree5 parametric rule; ``value`` is the branch length ``x``."""

    if symbol == "T":
        return (("I", 0.0), ("T", value), ("F", value))
    if symbol == "F":
        shrunk = value * _TREE5_SHRINK
        return (
            ("I", 0.0),
            ("F", value),
            ("[", 0.0), ("+", 0.0), ("Y", 0.0), ("F", shrunk), ("]", 0.0),
            ("[", 0.0), ("-", 0.0), ("Y", 0.0), ("F", shrunk), ("]", 0.0),
            ("[", 0.0), ("<", 0.0), ("Y", 0.0), ("F", shrunk), ("]", 0.0),
            ("[", 0.0), (">", 0.0), ("Y", 0.0), ("F", shrunk), ("]", 0.0),
        )
    return None


@dataclass(frozen=True)
class Grammar:
    """One upstream grammar plus the metadata needed to expand and draw it."""

    key: str
    upstream_name: str
    angle: float
    segment: float
    axiom: tuple[Token, ...]
    axis_map: RotationMap
    forward_symbols: frozenset[str]
    rule: Callable[[str, float], Sequence[Token] | None]
    upstream_depth: int
    max_depth: int


GRAMMARS: dict[str, Grammar] = {
    "tree3": Grammar(
        key="tree3",
        upstream_name="Tree 3",
        angle=math.pi / 8.0,
        segment=1.0,
        axiom=(("F", 1.0),),
        axis_map=TREE_AXIS_MAP,
        forward_symbols=frozenset({"F"}),
        rule=_tree3_rule,
        upstream_depth=6,
        max_depth=4,
    ),
    "tree5": Grammar(
        key="tree5",
        upstream_name="Tree5",
        angle=math.pi / 4.0,
        segment=5.0,
        axiom=(("T", 5.0),),
        axis_map=TREE_AXIS_MAP,
        forward_symbols=frozenset({"F", "T"}),
        rule=_tree5_rule,
        upstream_depth=8,
        max_depth=7,
    ),
    "hilbert": Grammar(
        key="hilbert",
        upstream_name="Hilbert Curve",
        angle=math.pi / 2.0,
        segment=1.0,
        axiom=(("X", 0.0),),
        axis_map=HILBERT_AXIS_MAP,
        forward_symbols=frozenset({"F"}),
        rule=_hilbert_rule,
        upstream_depth=2,
        max_depth=5,
    ),
}

#: Precomputed rotation matrix for every symbol of every grammar.
_SYMBOL_MATRICES: dict[str, dict[str, np.ndarray]] = {
    key: {
        symbol: _rotation_axis(axis, sign * multiplier * grammar.angle)
        for symbol, (axis, sign, multiplier) in grammar.axis_map.items()
    }
    for key, grammar in GRAMMARS.items()
}


def symbol_rotation_matrix(grammar: str, symbol: str) -> np.ndarray | None:
    """Return the matrix a grammar's rotation symbol applies (or ``None``)."""

    return _SYMBOL_MATRICES[grammar].get(symbol)


# ---------------------------------------------------------------------------
# Rewrite engine
# ---------------------------------------------------------------------------


def expand_grammar(name: str, depth: int) -> tuple[Token, ...]:
    """Expand ``name`` ``depth`` times, returning ``(symbol, value)`` tokens.

    ``value`` is a branch length for forward symbols (``F``/``T``) and ``0``
    otherwise.  The expansion is capped at :data:`SYMBOL_CAP`; requesting a
    grammar depth that would exceed the budget raises :class:`ValueError`.
    """

    if name not in GRAMMARS:
        raise KeyError(f"unknown grammar {name!r}")
    if depth < 0:
        raise ValueError("depth must be non-negative")
    grammar = GRAMMARS[name]
    tokens: list[Token] = list(grammar.axiom)
    for _ in range(depth):
        expanded: list[Token] = []
        for symbol, value in tokens:
            replacement = grammar.rule(symbol, value)
            if replacement is None:
                expanded.append((symbol, value))
            else:
                expanded.extend(replacement)
            if len(expanded) > SYMBOL_CAP:
                raise ValueError(
                    f"{name} depth {depth} exceeds the {SYMBOL_CAP} symbol cap"
                )
        tokens = expanded
    return tuple(tokens)


def count_forward_moves(tokens: Iterable[Token]) -> int:
    """Number of forward moves in an expanded token stream."""

    return sum(1 for _symbol, _value in tokens if _symbol in ("F", "T"))


def forward_move_count(name: str, depth: int) -> int:
    """Analytic forward-move count for a grammar depth (no expansion needed)."""

    if name == "tree3":
        return 10**depth  # one F -> ten F symbols
    if name == "hilbert":
        return 8**depth - 1  # one X -> eight X, seven F
    if name == "tree5":
        return (5**depth + 3) // 4  # measured recurrence f(d) = 5 f(d-1) - 3
    raise KeyError(f"unknown grammar {name!r}")


def _stream_stats(tokens: Sequence[Token]) -> tuple[int, int]:
    """Return ``(forward_moves, chain_count)`` for an expanded token stream."""

    forwards = 0
    chains = 0
    active = False
    for symbol, _value in tokens:
        if symbol == "[" or symbol == "]":
            active = False
        elif symbol == "F" or symbol == "T":
            forwards += 1
            if not active:
                chains += 1
                active = True
    return forwards, chains


# ---------------------------------------------------------------------------
# Geometry build (one plant)
# ---------------------------------------------------------------------------


@dataclass
class _PlantPlan:
    """How one plant is built and where it sits in the grove."""

    grammar_key: str
    part_base: int
    target_height: float
    yaw: float
    lean: float
    x: float
    z: float
    on_ground: bool = True
    center_y: float = 0.0
    normalize_by: str = "height"


@dataclass
class _PlantBlock:
    """Fully grown geometry of one plant in world space, plus prefix lookups."""

    points: np.ndarray
    edges: np.ndarray
    part_ids: np.ndarray
    depths: np.ndarray
    plants: np.ndarray
    edge_start: np.ndarray
    point_start: np.ndarray
    total_edges: int
    chain_count: int


def _chain_vertices(
    chain: Sequence[Token],
    position: np.ndarray,
    heading: np.ndarray,
    matrices: Mapping[str, np.ndarray],
    forward_symbols: frozenset[str],
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """Rasterise one branch chain between two bracket boundaries.

    Returns ``(vertices, end_position, end_heading)``.  ``vertices`` has shape
    ``(m + 1, 3)`` for ``m`` forward moves, or is ``None`` for an empty chain
    that only rotated the heading.
    """

    headings: list[np.ndarray] = []
    steps: list[float] = []
    current = heading
    for symbol, value in chain:
        matrix = matrices.get(symbol)
        if matrix is not None:
            current = matrix @ current
        elif symbol in forward_symbols:
            headings.append(current)
            steps.append(value)
    if not steps:
        return None, position, current

    head_array = np.asarray(headings, dtype=np.float64)
    step_array = np.asarray(steps, dtype=np.float64)
    vertices = np.empty((len(steps) + 1, 3), dtype=np.float64)
    vertices[0] = position
    np.cumsum(step_array[:, None] * head_array, axis=0, out=vertices[1:])
    vertices[1:] += position
    return vertices, vertices[-1].copy(), current


def _build_plant_local(
    tokens: Sequence[Token], grammar: Grammar, part_of_depth: Callable[[int], int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build one plant in local coordinates.

    Returns ``(points, edges, part_ids, depths, chain_counts)`` where ``edges``
    indexes ``points`` and ``chain_counts`` is the per-chain edge count used by
    the prefix-growth lookups.
    """

    matrices = _SYMBOL_MATRICES[grammar.key]
    forward_symbols = grammar.forward_symbols

    point_blocks: list[np.ndarray] = []
    edge_blocks: list[np.ndarray] = []
    part_blocks: list[np.ndarray] = []
    depth_blocks: list[np.ndarray] = []
    chain_counts: list[int] = []

    position = np.asarray(INIT_POS, dtype=np.float64)
    heading = np.asarray(INIT_HEADING, dtype=np.float64)
    stack: list[tuple[np.ndarray, np.ndarray]] = []
    chain: list[Token] = []
    chain_depth = 0
    offset = 0

    def flush() -> None:
        nonlocal position, heading, offset
        if not chain:
            return
        vertices, position, heading = _chain_vertices(
            chain, position, heading, matrices, forward_symbols
        )
        chain.clear()
        if vertices is None:  # rotation-only chain: no geometry
            return
        segments = vertices.shape[0] - 1
        point_blocks.append(vertices)
        local_edges = np.empty((segments, 2), dtype=np.int64)
        local_edges[:, 0] = np.arange(offset, offset + segments, dtype=np.int64)
        local_edges[:, 1] = local_edges[:, 0] + 1
        edge_blocks.append(local_edges)
        part_blocks.append(np.full(segments + 1, part_of_depth(chain_depth)))
        depth_blocks.append(np.full(segments + 1, chain_depth, dtype=np.int64))
        chain_counts.append(segments)
        offset += segments + 1

    for symbol, value in tokens:
        if symbol == "[":
            flush()
            stack.append((position.copy(), heading.copy()))
            chain_depth += 1
        elif symbol == "]":
            flush()
            if not stack:
                raise ValueError("unbalanced ']' in expanded grammar")
            position, heading = stack.pop()
            chain_depth -= 1
        else:
            chain.append((symbol, value))
    flush()

    if not point_blocks:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 2), np.int64),
            np.zeros(0, np.int64),
            np.zeros(0, np.int64),
            np.zeros(0, np.int64),
        )

    points = np.concatenate(point_blocks, axis=0)
    edges = np.concatenate(edge_blocks, axis=0)
    part_ids = np.concatenate(part_blocks).astype(np.int64, copy=False)
    depths = np.concatenate(depth_blocks).astype(np.int64, copy=False)
    return points, edges, part_ids, depths, np.asarray(chain_counts, dtype=np.int64)


def _transform_plant(
    points: np.ndarray, plan: _PlantPlan
) -> np.ndarray:
    """Normalise, rotate and place one plant's local points in the grove."""

    if points.size == 0:
        return points.copy()
    low = points.min(axis=0)
    high = points.max(axis=0)
    extent = high - low
    if plan.normalize_by == "extent":
        reference = float(extent.max())
    else:
        reference = float(extent[1])
    scale = plan.target_height / reference if reference > 1e-12 else 1.0
    placed = points * scale

    rotation = rot_y(plan.yaw) @ rot_z(plan.lean)
    placed = placed @ rotation.T

    if plan.on_ground:
        placed[:, 1] -= placed[:, 1].min()
        placed[:, 0] += plan.x
        placed[:, 2] += plan.z
    else:
        placed -= placed.mean(axis=0)
        placed += np.asarray((plan.x, plan.center_y, plan.z), dtype=np.float64)
    return placed


# ---------------------------------------------------------------------------
# Grove planning / depth selection
# ---------------------------------------------------------------------------

#: The four plants of the grove.  The two trees use part ``base`` for the trunk
#: chain (depth 0) and ``base + 1`` for every branch chain; the Hilbert knot is
#: one part.  Part ids 0..6 are all used at every resolution.
_PLANT_PLANS: tuple[_PlantPlan, ...] = (
    _PlantPlan("tree5", part_base=0, target_height=6.6, yaw=0.55, lean=0.00, x=0.4, z=0.3),
    _PlantPlan("tree3", part_base=2, target_height=4.8, yaw=-2.15, lean=0.06, x=-3.9, z=1.5),
    _PlantPlan("tree3", part_base=4, target_height=3.7, yaw=1.10, lean=-0.05, x=3.7, z=-0.7),
    _PlantPlan(
        "hilbert",
        part_base=6,
        target_height=3.4,
        yaw=0.35,
        lean=0.0,
        x=0.2,
        z=-5.4,
        on_ground=False,
        center_y=2.1,
        normalize_by="extent",
    ),
)


def _clip(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _requested_depth(grammar_key: str, resolution: float) -> int:
    """Requested grammar depth for a plant at a resolution.

    Tree5 follows the brief: ``clip(3 + round(3 * resolution), 3, 7)``.  Tree3
    is clipped to depth 4 because its rule expands tenfold per pass (depth 5
    alone would need 100,000 forward moves / 150,000 points).  Hilbert is a
    single unbranched chain so it can afford depth 5.
    """

    if grammar_key == "tree5":
        return _clip(3 + int(round(3.0 * resolution)), 3, 7)
    if grammar_key == "tree3":
        return _clip(2 + int(round(2.0 * resolution)), 2, 4)
    if grammar_key == "hilbert":
        return _clip(2 + int(round(1.0 * resolution)), 2, 5)
    raise KeyError(grammar_key)


def _plant_depths(resolution: float) -> list[int]:
    """Depths of the four plants, degraded deterministically if caps bind."""

    depths = [_requested_depth(plan.grammar_key, resolution) for plan in _PLANT_PLANS]

    while True:
        streams = [expand_grammar(plan.grammar_key, depth) for plan, depth in zip(_PLANT_PLANS, depths)]
        stats = [_stream_stats(stream) for stream in streams]
        total_points = sum(forwards + chains for forwards, chains in stats)
        total_edges = sum(forwards for forwards, _chains in stats)
        if total_points <= MAX_POINTS and total_edges <= MAX_EDGES:
            return depths
        # Degrade the plant that currently contributes the most points.
        biggest = max(
            range(len(depths)),
            key=lambda index: (stats[index][0] + stats[index][1], -index),
        )
        minimum = 1 if _PLANT_PLANS[biggest].grammar_key != "hilbert" else 2
        if depths[biggest] <= minimum:
            raise RuntimeError("grove cannot fit inside the point/edge caps")
        depths[biggest] -= 1


# ---------------------------------------------------------------------------
# Cached fully grown grove
# ---------------------------------------------------------------------------


@dataclass
class _Grove:
    """One resolution bucket: the fully grown grove and prefix-growth data."""

    resolution: float
    plants: tuple[_PlantBlock, ...]
    total_edges: int
    total_points: int


_CACHE: dict[float, _Grove] = {}


def _resolution_key(resolution: float) -> float:
    value = float(resolution)
    if not math.isfinite(value):
        raise ValueError("resolution must be finite")
    return round(min(max(value, 0.0), 8.0), 2)


def _build_grove(resolution: float) -> _Grove:
    """Expand, rasterise and place the full grove once for one resolution."""

    depths = _plant_depths(resolution)
    blocks: list[_PlantBlock] = []
    total_edges = 0
    total_points = 0

    for plan, depth in zip(_PLANT_PLANS, depths):
        grammar = GRAMMARS[plan.grammar_key]
        tokens = expand_grammar(grammar.key, depth)
        part_of_depth = lambda chain_depth, base=plan.part_base: (  # noqa: E731
            base + (1 if chain_depth > 0 else 0)
        )
        (
            local_points,
            local_edges,
            local_parts,
            local_depths,
            chain_counts,
        ) = _build_plant_local(tokens, grammar, part_of_depth)

        world_points = _transform_plant(local_points, plan)
        edges_count = int(local_edges.shape[0])
        edge_start = np.empty(chain_counts.shape[0], dtype=np.int64)
        if edge_start.size:
            edge_start[0] = 0
            np.cumsum(chain_counts[:-1], out=edge_start[1:])
        point_start = np.empty(chain_counts.shape[0], dtype=np.int64)
        if point_start.size:
            point_start[0] = 0
            np.cumsum(chain_counts[:-1] + 1, out=point_start[1:])

        blocks.append(
            _PlantBlock(
                points=world_points,
                edges=local_edges,
                part_ids=local_parts,
                depths=local_depths,
                plants=np.full(local_parts.shape[0], len(blocks), dtype=np.int64),
                edge_start=edge_start,
                point_start=point_start,
                total_edges=edges_count,
                chain_count=int(chain_counts.shape[0]),
            )
        )
        total_edges += edges_count
        total_points += int(world_points.shape[0])

    if total_points > MAX_POINTS or total_edges > MAX_EDGES:  # pragma: no cover
        raise RuntimeError(f"grove exceeds caps: {total_points} points, {total_edges} edges")
    return _Grove(resolution=resolution, plants=tuple(blocks), total_edges=total_edges, total_points=total_points)


def warm(resolution: float = 1.0) -> None:
    """Precompute the fully grown grove for one resolution (idempotent)."""

    key = _resolution_key(resolution)
    if key not in _CACHE:
        _CACHE[key] = _build_grove(key)


def _grove_for(resolution: float) -> _Grove:
    key = _resolution_key(resolution)
    grove = _CACHE.get(key)
    if grove is None:
        grove = _build_grove(key)
        _CACHE[key] = grove
    return grove


# ---------------------------------------------------------------------------
# Animation
# ---------------------------------------------------------------------------


def growth_fraction(t: float) -> float:
    """Monotone growth ramp: ``0.25`` at ``t = 0``, smoothly reaching 1.0.

    A quarter of the fully grown grove is visible in the first frame (the
    viewer treats it as base geometry), and the remaining three quarters grow
    in with a smoothstep over :data:`GROWTH_SECONDS`.
    """

    if not math.isfinite(t):
        return BASE_GROWTH_FRACTION
    x = min(1.0, max(0.0, float(t) / GROWTH_SECONDS))
    ramp = x * x * (3.0 - 2.0 * x)
    return BASE_GROWTH_FRACTION + (1.0 - BASE_GROWTH_FRACTION) * ramp


def _prefix_point_count(block: _PlantBlock, segments: int) -> int:
    """Number of points needed for the first ``segments`` edges of a plant."""

    if segments <= 0 or block.total_edges == 0:
        return 0
    # ``edge_start[c]`` is the first edge index of chain ``c``; find the chain
    # that owns edge ``segments - 1`` (strictly below the next chain start).
    chain = int(np.searchsorted(block.edge_start, segments, side="left")) - 1
    within = segments - int(block.edge_start[chain])
    return int(block.point_start[chain]) + within + 1


def model_fn(resolution: float, t: float) -> dict[str, np.ndarray]:
    """Return the grove at animation time ``t`` (seconds) and ``resolution``.

    The fully grown geometry is cached; this call only slices a prefix and
    applies the post-growth wind sway, so it stays well below 20 ms.
    """

    grove = _grove_for(resolution)
    fraction = growth_fraction(t)

    point_blocks: list[np.ndarray] = []
    part_blocks: list[np.ndarray] = []
    depth_blocks: list[np.ndarray] = []
    plant_blocks: list[np.ndarray] = []
    edge_blocks: list[np.ndarray] = []
    point_offset = 0

    for plant_index, block in enumerate(grove.plants):
        if block.total_edges == 0:  # pragma: no cover - every plant has edges
            continue
        visible = int(math.floor(fraction * block.total_edges))
        visible = max(1, min(block.total_edges, visible))  # seed segment at t <= 0
        point_count = _prefix_point_count(block, visible)

        points = block.points[:point_count]
        edges = block.edges[:visible].copy()
        edges += point_offset
        point_blocks.append(points)
        edge_blocks.append(edges)
        part_blocks.append(block.part_ids[:point_count])
        depth_blocks.append(block.depths[:point_count])
        plant_blocks.append(block.plants[:point_count])
        point_offset += point_count

    if point_blocks:
        points = np.concatenate(point_blocks, axis=0).astype(np.float64, copy=False)
        edges = np.concatenate(edge_blocks, axis=0).astype(np.int64, copy=False)
        part_ids = np.concatenate(part_blocks).astype(np.int64, copy=False)
        depths = np.concatenate(depth_blocks).astype(np.float64, copy=False)
        plants = np.concatenate(plant_blocks).astype(np.float64, copy=False)
    else:  # pragma: no cover - defensive
        points = np.zeros((0, 3), dtype=np.float64)
        edges = np.zeros((0, 2), dtype=np.int64)
        part_ids = np.zeros(0, dtype=np.int64)
        depths = np.zeros(0, dtype=np.float64)
        plants = np.zeros(0, dtype=np.float64)

    # Gentle post-growth wind sway about the grove base (world origin).
    sway = SWAY_AMPLITUDE * math.sin(2.0 * math.pi * float(t) / SWAY_PERIOD) * fraction
    if sway:
        points = points @ rot_z(sway).T

    # Per-point depth normalized to [0, 1]: the library's single scalar channel
    # (seeds the Part 1 colour for single-part models).  The named per-point
    # channels stay available under "attributes" for consumers that want them.
    peak_depth = float(depths.max()) if depths.size else 0.0
    scalar_channel = (
        depths / peak_depth if peak_depth > 0.0 else np.zeros_like(depths)
    )

    return {
        "points": points,
        "edges": edges,
        "part_ids": part_ids,
        "scalars": np.clip(scalar_channel, 0.0, 1.0),
        "attributes": {"depth": depths, "plant": plants},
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
    "INIT_POS",
    "INIT_HEADING",
    "INIT_COLOR",
    "MAX_POINTS",
    "MAX_EDGES",
    "SYMBOL_CAP",
    "PART_COUNT",
    "GROWTH_SECONDS",
    "BASE_GROWTH_FRACTION",
    "TREE_AXIS_MAP",
    "HILBERT_AXIS_MAP",
    "GRAMMARS",
    "Grammar",
    "rot_x",
    "rot_y",
    "rot_z",
    "irot_x",
    "irot_y",
    "irot_z",
    "rotation_matrix",
    "symbol_rotation_matrix",
    "expand_grammar",
    "count_forward_moves",
    "forward_move_count",
    "growth_fraction",
    "warm",
    "model_fn",
]
