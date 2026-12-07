"""Array normalization and immutable point-cloud primitives.

All public helpers are deliberately strict: malformed geometry should fail in
Python with a useful message instead of producing a broken WebGL scene.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def normalize_points(points: Any, *, dimensions: int = 3) -> FloatArray:
    """Return a finite ``float64`` array of shape ``(N, dimensions)``.

    Empty input is allowed and normalized to ``(0, dimensions)``.
    """

    if not isinstance(dimensions, int) or dimensions < 1:
        raise ValueError("dimensions must be a positive integer")
    arr = np.asarray(points, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, dimensions), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != dimensions:
        raise ValueError(f"points must have shape (N, {dimensions}), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("points must contain only finite values")
    return arr.copy()


def normalize_edges(
    edges: Any | None, *, node_count: int | None = None
) -> IntArray:
    """Return an ``int64`` edge array of shape ``(M, 2)``.

    ``None`` and empty input are normalized to ``(0, 2)``.  Edge indices must
    be in ``[0, node_count)`` when *node_count* is supplied, and self-loops are
    rejected.
    """

    if edges is None:
        return np.empty((0, 2), dtype=np.int64)
    arr = np.asarray(edges)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"edges must have shape (M, 2), got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        if not np.issubdtype(arr.dtype, np.floating):
            raise ValueError("edges must contain integer vertex indices")
        if not np.equal(arr, np.floor(arr)).all():
            raise ValueError("edges must contain integer vertex indices")
    arr = arr.astype(np.int64, copy=True)
    if (arr < 0).any():
        raise ValueError("edge indices must be non-negative")
    if node_count is not None:
        if node_count < 0:
            raise ValueError("node_count must be non-negative")
        if arr.size and int(arr.max()) >= node_count:
            raise ValueError(
                f"edge index outside node range: max={int(arr.max())}, "
                f"node_count={node_count}"
            )
    if arr.size and np.any(arr[:, 0] == arr[:, 1]):
        raise ValueError("self-loop edges are not allowed")
    return arr


def normalize_colors(colors: Any | None, *, node_count: int) -> FloatArray | None:
    """Normalize RGB(A) colors to finite ``float64`` RGB values in ``[0, 1]``."""

    if colors is None:
        return None
    arr = np.asarray(colors, dtype=np.float64)
    if node_count == 0 and arr.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != node_count or arr.shape[1] not in (3, 4):
        raise ValueError(
            f"colors must have shape ({node_count}, 3) or ({node_count}, 4), "
            f"got {arr.shape}"
        )
    arr = arr[:, :3]
    if not np.isfinite(arr).all():
        raise ValueError("colors must contain only finite values")
    return np.clip(arr, 0.0, 1.0)


def scalar_colors(scalars: Any, *, node_count: int) -> FloatArray:
    """Map one scalar per point to a readable blue/cyan/yellow/red palette."""

    values = np.asarray(scalars, dtype=np.float64).reshape(-1)
    if values.shape[0] != node_count:
        raise ValueError(
            f"scalars must contain {node_count} values, got {values.shape[0]}"
        )
    if not np.isfinite(values).all():
        raise ValueError("scalars must contain only finite values")
    if node_count == 0:
        return np.empty((0, 3), dtype=np.float64)
    lo = float(values.min())
    hi = float(values.max())
    if hi <= lo:
        t = np.zeros_like(values)
    else:
        t = (values - lo) / (hi - lo)
    stops = np.array(
        [
            [0.16, 0.26, 0.72],
            [0.15, 0.72, 0.90],
            [0.98, 0.83, 0.30],
            [0.92, 0.29, 0.22],
        ],
        dtype=np.float64,
    )
    positions = np.linspace(0.0, 1.0, len(stops))
    out = np.empty((node_count, 3), dtype=np.float64)
    for channel in range(3):
        out[:, channel] = np.interp(t, positions, stops[:, channel])
    return out


@dataclass(frozen=True, slots=True)
class PointCloud:
    """Immutable normalized points, edges, and per-point float attributes."""

    points: FloatArray
    edges: IntArray = field(
        default_factory=lambda: np.empty((0, 2), dtype=np.int64)
    )
    attributes: Mapping[str, FloatArray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        pts = normalize_points(self.points)
        edges = normalize_edges(self.edges, node_count=len(pts))
        attrs: dict[str, FloatArray] = {}
        for name, value in self.attributes.items():
            if not isinstance(name, str) or not name:
                raise ValueError("attribute names must be non-empty strings")
            arr = np.asarray(value, dtype=np.float64)
            if arr.ndim == 0 or arr.shape[0] != len(pts):
                raise ValueError(
                    f"attribute {name!r} must have first dimension N={len(pts)}"
                )
            if not np.isfinite(arr).all():
                raise ValueError(f"attribute {name!r} contains non-finite values")
            attrs[name] = arr.copy()
        object.__setattr__(self, "points", pts)
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "attributes", attrs)

    @property
    def node_count(self) -> int:
        return int(self.points.shape[0])

    @property
    def edge_count(self) -> int:
        return int(self.edges.shape[0])

    @property
    def dimension(self) -> int:
        return int(self.points.shape[1])
