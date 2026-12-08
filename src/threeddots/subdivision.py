"""Edge subdivision used for higher-density wireframes.

Each edge is split into ``2**levels`` segments.  Vertices created on shared
edges are deduplicated, so a triangulated or grid mesh stays watertight.

The implementation is fully vectorized: one sort + one ``np.unique`` per call
replaces the per-edge Python loop.  A 4x split of a 250k-edge wireframe drops
from several seconds of interpreter work to a few tens of milliseconds, which
matters because ``max`` quality precomputes whole animation frames.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .data import (
    FloatArray,
    IntArray,
    normalize_colors,
    normalize_edges,
    normalize_points,
)


def _validate_levels(levels: Any) -> int:
    if not isinstance(levels, (int, np.integer)) or isinstance(levels, bool):
        raise ValueError("levels must be a non-negative integer")
    levels = int(levels)
    if levels < 0:
        raise ValueError("levels must be a non-negative integer")
    if levels > 16:
        raise ValueError("levels above 16 would allocate an unusable mesh")
    return levels


def _interior_layout(
    edges: IntArray, point_count: int, segments: int
) -> tuple[IntArray, FloatArray, IntArray, IntArray]:
    """Canonical interior vertices for every ``(edge, step)`` pair.

    Returns ``(source_low, parameter, unique_edges, inverse)`` where
    ``unique_edges`` indexes the *unique* interior vertices and ``inverse``
    maps every ``(edge, step)`` slot back onto one of them.
    """

    low = np.minimum(edges[:, 0], edges[:, 1])
    high = np.maximum(edges[:, 0], edges[:, 1])
    steps = np.arange(1, segments, dtype=np.int64)

    # Composite canonical key: ((low * N) + high) * segments + step.  The
    # parameter is always measured from the lower-numbered endpoint so an edge
    # listed as (a, b) and again as (b, a) shares one set of midpoints.
    edge_key = low * point_count + high
    keys = (edge_key[:, None] * segments + steps[None, :]).reshape(-1)
    unique_keys, inverse = np.unique(keys, return_inverse=True)

    unique_edge = unique_keys // segments
    unique_step = unique_keys % segments
    source_low = unique_edge // point_count
    source_high = unique_edge % point_count
    parameter = unique_step.astype(np.float64) / float(segments)
    return source_low, parameter, source_high, inverse.reshape(
        len(edges), segments - 1
    )


def subdivide_edges(
    points: Any, edges: Any, levels: int = 1
) -> tuple[FloatArray, IntArray]:
    """Return points and edges after subdividing every edge."""

    result = subdivide_edges_with_attributes(points, edges, levels)
    return result[0], result[1]


def subdivide_edges_with_colors(
    points: Any,
    edges: Any,
    levels: int = 1,
    *,
    colors: Any | None = None,
) -> tuple[FloatArray, IntArray, FloatArray | None]:
    """Subdivide edges and linearly interpolate optional per-point colors."""

    result = subdivide_edges_with_attributes(points, edges, levels, colors=colors)
    return result[0], result[1], result[2]


def subdivide_edges_with_attributes(
    points: Any,
    edges: Any,
    levels: int = 1,
    *,
    colors: Any | None = None,
    part_ids: Any | None = None,
) -> tuple[FloatArray, IntArray, FloatArray | None, IntArray | None]:
    """Subdivide edges, interpolating colors and inheriting part ids."""

    pts = normalize_points(points)
    ed = normalize_edges(edges, node_count=len(pts))
    levels = _validate_levels(levels)
    color_arr = normalize_colors(colors, node_count=len(pts))
    part_arr: IntArray | None = None
    if part_ids is not None:
        part_arr = np.asarray(part_ids, dtype=np.int64).reshape(-1)
        if part_arr.shape != (len(pts),):
            raise ValueError(
                f"part_ids must have shape ({len(pts)},), got {part_arr.shape}"
            )
        if len(part_arr) and int(part_arr.min()) < 0:
            raise ValueError("part_ids must be non-negative")
        part_arr = part_arr.copy()

    if levels == 0 or not len(ed):
        return pts, ed, color_arr, part_arr

    segments = 2**levels
    point_count = len(pts)
    source_low, parameter, source_high, inverse = _interior_layout(
        ed, point_count, segments
    )

    interior = (
        pts[source_low] * (1.0 - parameter)[:, None]
        + pts[source_high] * parameter[:, None]
    )
    new_points = np.concatenate((pts, interior), axis=0)

    # Chain each edge from its own first endpoint through the shared interior
    # vertices to its second endpoint.  Reversed edges walk the canonical
    # interior order backwards.
    chain = np.empty((len(ed), segments + 1), dtype=np.int64)
    chain[:, 0] = ed[:, 0]
    chain[:, -1] = ed[:, 1]
    interior_index = point_count + inverse
    reversed_edges = ed[:, 0] > ed[:, 1]
    if reversed_edges.any():
        interior_index[reversed_edges] = interior_index[reversed_edges, ::-1]
    chain[:, 1:-1] = interior_index
    new_edges = np.stack(
        (chain[:, :-1].reshape(-1), chain[:, 1:].reshape(-1)), axis=1
    )

    new_colors: FloatArray | None = None
    if color_arr is not None:
        interpolated = (
            color_arr[source_low] * (1.0 - parameter)[:, None]
            + color_arr[source_high] * parameter[:, None]
        )
        new_colors = np.concatenate((color_arr, interpolated), axis=0)

    new_parts: IntArray | None = None
    if part_arr is not None:
        # A midpoint inherits the part of the lower-numbered endpoint.
        new_parts = np.concatenate((part_arr, part_arr[source_low]))

    return new_points, new_edges, new_colors, new_parts


def subdivide_edge_sources(
    points: Any, edges: Any, levels: int = 1
) -> IntArray:
    """Map every subdivided vertex to its originating edge's first endpoint.

    The first ``len(points)`` entries map identity indexes to themselves.
    Shared interior vertices are attributed to the first edge that created
    them, which is what :func:`threeddots.edges.densify_graph` needs to
    interpolate per-vertex attributes.
    """

    pts = normalize_points(points)
    ed = normalize_edges(edges, node_count=len(pts))
    levels = _validate_levels(levels)
    point_count = len(pts)
    if levels == 0 or not len(ed):
        return np.arange(point_count, dtype=np.int64)

    segments = 2**levels
    source_low, _parameter, _source_high, inverse = _interior_layout(
        ed, point_count, segments
    )
    # Attribute each unique interior vertex to the representative (lowest
    # index) edge that produced it.
    low = np.minimum(ed[:, 0], ed[:, 1])
    high = np.maximum(ed[:, 0], ed[:, 1])
    edge_key = low * point_count + high
    order = np.argsort(edge_key, kind="stable")
    sorted_keys = edge_key[order]
    unique_keys = low[source_low] * point_count + high[source_low]
    position = np.searchsorted(sorted_keys, unique_keys)
    representative = order[np.clip(position, 0, len(order) - 1)]
    return np.concatenate(
        (np.arange(point_count, dtype=np.int64), ed[representative, 0])
    )
