"""Edge subdivision used for higher-density wireframes.

Each edge is split into ``2**levels`` segments.  Vertices created on shared
edges are deduplicated, so a triangulated or grid mesh stays watertight.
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
    if not isinstance(levels, (int, np.integer)) or levels < 0:
        raise ValueError("levels must be a non-negative integer")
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

    levels = int(levels)
    if levels == 0 or not len(ed):
        return pts, ed, color_arr, part_arr

    segments = 2**levels
    out_points: list[FloatArray] = [pts[i] for i in range(len(pts))]
    out_colors: list[FloatArray] | None = (
        [color_arr[i] for i in range(len(pts))] if color_arr is not None else None
    )
    out_parts: list[int] | None = (
        [int(part_arr[i]) for i in range(len(pts))]
        if part_arr is not None
        else None
    )
    out_edges: list[tuple[int, int]] = []
    cache: dict[tuple[int, int, int], int] = {}

    for a_raw, b_raw in ed:
        a, b = int(a_raw), int(b_raw)
        chain = [a]
        for step in range(1, segments):
            # Canonical key: walking a->b at step is the same as b->a at
            # segments-step.  The canonical parameter is measured from the
            # lower-numbered endpoint so both orientations reuse one vertex.
            if a <= b:
                key = (a, b, step)
                canonical_t = step / segments
            else:
                key = (b, a, segments - step)
                canonical_t = (segments - step) / segments
            index = cache.get(key)
            if index is None:
                index = len(out_points)
                out_points.append(
                    (1.0 - canonical_t) * pts[key[0]]
                    + canonical_t * pts[key[1]]
                )
                if out_colors is not None:
                    out_colors.append(
                        (1.0 - canonical_t) * color_arr[key[0]]
                        + canonical_t * color_arr[key[1]]  # type: ignore[index]
                    )
                if out_parts is not None:
                    # A midpoint inherits the part of the lower endpoint.
                    out_parts.append(int(part_arr[key[0]]))  # type: ignore[index]
                cache[key] = index
            chain.append(index)
        chain.append(b)
        out_edges.extend(zip(chain[:-1], chain[1:]))

    new_points = np.asarray(out_points, dtype=np.float64).reshape(-1, 3)
    new_edges = (
        np.asarray(out_edges, dtype=np.int64).reshape(-1, 2)
        if out_edges
        else np.empty((0, 2), dtype=np.int64)
    )
    new_colors = (
        np.asarray(out_colors, dtype=np.float64).reshape(-1, 3)
        if out_colors is not None
        else None
    )
    new_parts = (
        np.asarray(out_parts, dtype=np.int64).reshape(-1)
        if out_parts is not None
        else None
    )
    return new_points, new_edges, new_colors, new_parts
