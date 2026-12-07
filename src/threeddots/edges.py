"""Graph and edge construction utilities.

The viewer only needs an ``(M, 2)`` integer array.  These helpers cover the
common ways of producing one: ordered polylines, grids, radius graphs, k-NN
graphs, plus density/decimation helpers used by :class:`ConnectedModel`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .data import FloatArray, IntArray, normalize_edges, normalize_points


@dataclass(frozen=True, slots=True)
class EdgeArray:
    """Canonical undirected edge list with optional distances."""

    edges: IntArray
    distances: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        edges = normalize_edges(self.edges)
        if len(edges):
            edges = np.sort(edges, axis=1)
            edges = np.unique(edges, axis=0)
        object.__setattr__(self, "edges", edges)
        if self.distances is not None:
            distances = np.asarray(self.distances, dtype=np.float64)
            if (
                distances.shape != (len(edges),)
                or not np.isfinite(distances).all()
                or np.any(distances < 0)
            ):
                raise ValueError(
                    "distances must be finite, non-negative, and have shape (M,)"
                )
            object.__setattr__(self, "distances", distances.copy())


def connect_adjacent(
    points: Any, *, close: bool = False, stride: int = 1
) -> IntArray:
    """Connect points in array order: a polyline, optionally closed.

    ``stride`` skips points (``2`` connects every second point).  This is the
    fallback used when a model provides no explicit edge list.
    """

    pts = normalize_points(points)
    if not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError("stride must be a positive integer")
    n = len(pts)
    indices = np.arange(0, n, int(stride))
    if len(indices) < 2:
        return np.empty((0, 2), dtype=np.int64)
    edges = np.column_stack((indices[:-1], indices[1:]))
    if close and len(indices) > 2:
        edges = np.vstack((edges, [[indices[-1], indices[0]]]))
    return edges.astype(np.int64)


def connect_grid(
    rows: int, columns: int, *, wrap_columns: bool = False
) -> IntArray:
    """Edges for a row-major ``rows x columns`` lattice (used by wave examples)."""

    if not isinstance(rows, (int, np.integer)) or rows < 1:
        raise ValueError("rows must be a positive integer")
    if not isinstance(columns, (int, np.integer)) or columns < 1:
        raise ValueError("columns must be a positive integer")
    rows, columns = int(rows), int(columns)
    if rows * columns < 2:
        return np.empty((0, 2), dtype=np.int64)
    ids = np.arange(rows * columns, dtype=np.int64).reshape(rows, columns)
    parts = [np.column_stack((ids[:, :-1].ravel(), ids[:, 1:].ravel()))]
    if rows > 1:
        parts.append(np.column_stack((ids[:-1, :].ravel(), ids[1:, :].ravel())))
    if wrap_columns and columns > 2:
        parts.append(np.column_stack((ids[:, -1], ids[:, 0])))
    return np.vstack(parts).astype(np.int64)


def build_radius_edges(
    points: Any, radius: float, *, include_distances: bool = False
) -> EdgeArray:
    """Connect every pair of points closer than *radius*.

    This is ``O(N^2)`` and intended for small, spatially compact clouds.
    """

    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be positive and finite")
    pts = normalize_points(points)
    n = len(pts)
    if n < 2:
        return EdgeArray(np.empty((0, 2), dtype=np.int64))
    delta = pts[:, None, :] - pts[None, :, :]
    distances = np.sqrt(np.sum(delta * delta, axis=2))
    i, j = np.where(np.triu((distances <= radius) & (distances > 0), 1))
    edges = np.column_stack((i, j)).astype(np.int64)
    return EdgeArray(
        edges, distances[i, j] if include_distances else None
    )


def knn_edges(
    points: Any, k: int, *, include_distances: bool = False
) -> EdgeArray:
    """Connect each point to its *k* nearest neighbours (undirected result)."""

    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    pts = normalize_points(points)
    n = len(pts)
    if n < 2:
        return EdgeArray(np.empty((0, 2), dtype=np.int64))
    k = min(int(k), n - 1)
    delta = pts[:, None, :] - pts[None, :, :]
    distances = np.sqrt(np.sum(delta * delta, axis=2))
    np.fill_diagonal(distances, np.inf)
    neighbours = np.argpartition(distances, kth=k - 1, axis=1)[:, :k]
    rows = np.repeat(np.arange(n), k)
    edges = np.column_stack((rows, neighbours.ravel())).astype(np.int64)
    # Canonicalize before constructing EdgeArray so duplicate neighbour pairs
    # and their distances stay aligned after deduplication.
    edges = np.sort(edges, axis=1)
    distances_out = (
        distances[rows, neighbours.ravel()] if include_distances else None
    )
    if distances_out is not None:
        unique_edges, first = np.unique(edges, axis=0, return_index=True)
        return EdgeArray(unique_edges, distances_out[first])
    return EdgeArray(edges)


def subset_graph(
    points: Any,
    edges: Any,
    keep: NDArray[np.int64] | Any,
) -> tuple[FloatArray, IntArray, IntArray]:
    """Keep *keep* vertex indices and every edge whose endpoints survive.

    Returns ``(points, edges, source_indices)``.  Indices in the returned edge
    array are remapped to the compacted point array.
    """

    pts = normalize_points(points)
    ed = normalize_edges(edges, node_count=len(pts))
    keep_arr = np.asarray(keep, dtype=np.int64)
    if keep_arr.ndim != 1:
        raise ValueError("keep must be a one-dimensional index array")
    if len(keep_arr) and (
        keep_arr.min() < 0 or keep_arr.max() >= len(pts)
    ):
        raise ValueError("keep contains an out-of-range vertex index")
    keep_arr = np.unique(keep_arr)
    mapping = np.full(len(pts), -1, dtype=np.int64)
    mapping[keep_arr] = np.arange(len(keep_arr), dtype=np.int64)
    if len(ed):
        mask = (mapping[ed[:, 0]] >= 0) & (mapping[ed[:, 1]] >= 0)
        new_edges = mapping[ed[mask]]
    else:
        new_edges = np.empty((0, 2), dtype=np.int64)
    return pts[keep_arr], new_edges, keep_arr


def decimate_graph(
    points: Any,
    edges: Any,
    factor: float,
) -> tuple[FloatArray, IntArray, IntArray]:
    """Reduce a graph to roughly ``factor`` of its edges.

    Edges are sampled evenly and only the vertices they reference survive.
    This preserves connectivity much better than slicing the point array.
    """

    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("factor must be positive and finite")
    pts = normalize_points(points)
    ed = normalize_edges(edges, node_count=len(pts))
    if not len(ed) or factor >= 1.0:
        return pts, ed, np.arange(len(pts), dtype=np.int64)
    count = max(1, int(round(len(ed) * float(factor))))
    chosen = np.unique(np.linspace(0, len(ed) - 1, count, dtype=np.int64))
    sampled = ed[chosen]
    keep = np.unique(sampled.reshape(-1))
    return subset_graph(pts, sampled, keep)


def densify_graph(
    points: Any,
    edges: Any,
    factor: float,
) -> tuple[FloatArray, IntArray, IntArray]:
    """Subdivide every edge so the result has roughly *factor* more edges.

    Factors above 1 use power-of-two levels: 2x -> 1 level, 4x -> 2 levels.
    The third return value maps each output vertex to the source edge's first
    endpoint (useful for interpolating point colors).
    """

    from .subdivision import subdivide_edges

    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("factor must be positive and finite")
    pts = normalize_points(points)
    ed = normalize_edges(edges, node_count=len(pts))
    if factor <= 1.0 or not len(ed):
        return pts, ed, np.arange(len(pts), dtype=np.int64)
    levels = max(0, int(round(np.log2(float(factor)))))
    new_points, new_edges = subdivide_edges(pts, ed, levels)
    # subdivide_edges keeps original points first, then adds edge midpoints.
    source = np.empty(len(new_points), dtype=np.int64)
    source[: len(pts)] = np.arange(len(pts), dtype=np.int64)
    cursor = len(pts)
    segments = 2**levels
    for a, _b in ed:
        added = segments - 1
        source[cursor : cursor + added] = int(a)
        cursor += added
    return new_points, new_edges, source
