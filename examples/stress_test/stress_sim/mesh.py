"""Procedural wireframe builder.

Every station subsystem writes into the same :class:`MeshBuilder`.  The builder
owns vertex/edge de-duplication, part tags, and per-vertex stress/heat scalars;
subsystems only think about shape.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from .mathutils import (
    TAU,
    Vec3,
    as_vec,
    normalize,
    ring_points,
    sample_curve,
    vec3,
)

ScalarFn = Callable[[float, float], float]


@dataclass(frozen=True, slots=True)
class MeshData:
    """Immutable arrays produced by :class:`MeshBuilder`."""

    points: np.ndarray
    edges: np.ndarray
    part_ids: np.ndarray
    scalars: np.ndarray

    def __post_init__(self) -> None:
        points = np.asarray(self.points, dtype=np.float32)
        edges = np.asarray(self.edges, dtype=np.uint32)
        parts = np.asarray(self.part_ids, dtype=np.uint16)
        scalars = np.asarray(self.scalars, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points must be (N, 3), got {points.shape}")
        if edges.ndim != 2 or edges.shape[1] != 2:
            raise ValueError(f"edges must be (M, 2), got {edges.shape}")
        if parts.shape != (len(points),):
            raise ValueError("part_ids shape mismatch")
        if scalars.shape != (len(points),):
            raise ValueError("scalars shape mismatch")
        if len(edges) and int(edges.max()) >= len(points):
            raise ValueError("edge index outside vertex range")
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "part_ids", parts)
        object.__setattr__(self, "scalars", scalars)

    @property
    def point_count(self) -> int:
        return int(len(self.points))

    @property
    def edge_count(self) -> int:
        return int(len(self.edges))

    @property
    def part_count(self) -> int:
        return int(len(np.unique(self.part_ids)))

    @property
    def estimated_bytes(self) -> int:
        return (
            self.point_count * 12
            + self.edge_count * 8
            + self.point_count * 2
            + self.point_count * 4
        )

    def as_callback_dict(self) -> dict[str, np.ndarray]:
        return {
            "points": self.points,
            "edges": self.edges,
            "part_ids": self.part_ids,
            "scalars": self.scalars,
        }


class MeshBuilder:
    """Accumulates points, edges, part ids, and scalar attributes."""

    def __init__(self, *, strict: bool = True) -> None:
        self.strict = strict
        self._points: list[Vec3] = []
        self._parts: list[int] = []
        self._scalars: list[float] = []
        self._edges: set[tuple[int, int]] = set()
        self._quads = 0
        self._triangles = 0
        self._labels: dict[str, int] = {}

    # ------------------------------------------------------------------
    # Vertex/edge primitives
    # ------------------------------------------------------------------
    def add_point(
        self,
        position: Sequence[float] | Vec3,
        *,
        part: int,
        scalar: float = 0.0,
        label: str | None = None,
    ) -> int:
        index = len(self._points)
        self._points.append(as_vec(position))
        self._parts.append(int(part))
        self._scalars.append(float(np.clip(scalar, 0.0, 1.0)))
        if label is not None:
            self._labels[label] = index
        return index

    def add_edge(self, first: int, second: int) -> None:
        a, b = int(first), int(second)
        if a == b:
            return
        if self.strict and not (0 <= a < len(self._points) and 0 <= b < len(self._points)):
            raise IndexError("edge endpoint outside builder range")
        key = (a, b) if a < b else (b, a)
        self._edges.add(key)

    def add_edges(self, pairs: Iterable[tuple[int, int]]) -> None:
        for first, second in pairs:
            self.add_edge(first, second)

    def add_polyline(
        self,
        positions: Sequence[Sequence[float] | Vec3],
        *,
        part: int,
        scalar: float = 0.0,
        close: bool = False,
        scalar_fn: Callable[[int, int], float] | None = None,
    ) -> list[int]:
        ids: list[int] = []
        for offset, position in enumerate(positions):
            value = scalar_fn(offset, len(positions)) if scalar_fn else scalar
            ids.append(self.add_point(position, part=part, scalar=value))
        for first, second in zip(ids, ids[1:]):
            self.add_edge(first, second)
        if close and len(ids) > 2:
            self.add_edge(ids[-1], ids[0])
        return ids

    def add_ring(
        self,
        center: Sequence[float] | Vec3,
        radius: float,
        count: int,
        *,
        part: int,
        scalar: float = 0.25,
        axis: Vec3 | Sequence[float] = (0.0, 1.0, 0.0),
        phase: float = 0.0,
        radius_scale: float = 1.0,
        scalar_fn: Callable[[float], float] | None = None,
    ) -> list[int]:
        positions = ring_points(
            as_vec(center),
            float(radius),
            max(0, int(count)),
            axis=as_vec(axis),
            phase=phase,
            radius_scale=radius_scale,
        )
        ids: list[int] = []
        for offset, position in enumerate(positions):
            angle = TAU * offset / max(1, len(positions)) + phase
            value = scalar_fn(angle) if scalar_fn else scalar
            ids.append(self.add_point(position, part=part, scalar=value))
        self._connect_ring(ids, close=True)
        return ids

    def add_ring_ids(self, ids: Sequence[int], *, close: bool = True) -> None:
        self._connect_ring(list(ids), close=close)

    def _connect_ring(self, ids: Sequence[int], *, close: bool) -> None:
        for first, second in zip(ids, ids[1:]):
            self.add_edge(first, second)
        if close and len(ids) > 2:
            self.add_edge(ids[-1], ids[0])

    def bridge(self, first: Sequence[int], second: Sequence[int]) -> None:
        if self.strict and len(first) != len(second):
            raise ValueError("bridge rings must have equal length")
        for a, b in zip(first, second):
            self.add_edge(a, b)

    # ------------------------------------------------------------------
    # Tubes, grids, boxes
    # ------------------------------------------------------------------
    def add_tube(
        self,
        path: Sequence[Sequence[float] | Vec3],
        radius: float,
        radial_count: int,
        *,
        part: int,
        scalar: float = 0.3,
        close_path: bool = False,
        cap_start: bool = False,
        cap_end: bool = False,
        scalar_fn: ScalarFn | None = None,
    ) -> list[list[int]]:
        samples = [as_vec(point) for point in path]
        if len(samples) < 2:
            return []
        rings: list[list[int]] = []
        for index, point in enumerate(samples):
            if index == 0:
                tangent = samples[1] - samples[0]
            elif index == len(samples) - 1:
                tangent = samples[-1] - samples[-2]
            else:
                tangent = samples[index + 1] - samples[index - 1]
            u = index / max(1, len(samples) - 1)
            ring = self.add_ring(
                point,
                radius,
                radial_count,
                part=part,
                scalar=scalar,
                axis=tangent,
                scalar_fn=(
                    (lambda angle, u=u: scalar_fn(u, angle))
                    if scalar_fn is not None
                    else None
                ),
            )
            rings.append(ring)
        for first, second in zip(rings, rings[1:]):
            self.bridge(first, second)
        if close_path and len(rings) > 2:
            self.bridge(rings[-1], rings[0])
        if cap_start:
            self.add_fan(rings[0], center=samples[0], part=part, scalar=scalar)
        if cap_end:
            self.add_fan(rings[-1], center=samples[-1], part=part, scalar=scalar)
        return rings

    def add_fan(
        self,
        ring: Sequence[int],
        *,
        center: Sequence[float] | Vec3 | None,
        part: int,
        scalar: float = 0.3,
    ) -> int:
        if center is None:
            position = np.mean([self._points[index] for index in ring], axis=0)
        else:
            position = as_vec(center)
        apex = self.add_point(position, part=part, scalar=scalar)
        for vertex in ring:
            self.add_edge(apex, vertex)
        return apex

    def add_grid(
        self,
        positions: Sequence[Sequence[Sequence[float] | Vec3]],
        *,
        part: int,
        scalar: float = 0.25,
        scalar_grid: Sequence[Sequence[float]] | None = None,
        close_u: bool = False,
        close_v: bool = False,
        diagonals: bool = False,
    ) -> list[list[int]]:
        rows = len(positions)
        if rows == 0:
            return []
        columns = len(positions[0])
        grid: list[list[int]] = []
        for row_index in range(rows):
            if len(positions[row_index]) != columns:
                raise ValueError("grid rows must have equal length")
            row: list[int] = []
            for column_index in range(columns):
                if scalar_grid is not None:
                    value = float(scalar_grid[row_index][column_index])
                else:
                    u = row_index / max(1, rows - 1)
                    v = column_index / max(1, columns - 1)
                    value = scalar + 0.08 * np.sin(TAU * u) * np.cos(TAU * v)
                row.append(
                    self.add_point(
                        positions[row_index][column_index],
                        part=part,
                        scalar=value,
                    )
                )
            grid.append(row)
        for row_index in range(rows):
            for column_index in range(columns - 1):
                self.add_edge(grid[row_index][column_index], grid[row_index][column_index + 1])
        for row_index in range(rows - 1):
            for column_index in range(columns):
                self.add_edge(grid[row_index][column_index], grid[row_index + 1][column_index])
        if diagonals:
            for row_index in range(rows - 1):
                for column_index in range(columns - 1):
                    if (row_index + column_index) % 2 == 0:
                        self.add_edge(grid[row_index][column_index], grid[row_index + 1][column_index + 1])
                    else:
                        self.add_edge(grid[row_index][column_index + 1], grid[row_index + 1][column_index])
        if close_u and rows > 2:
            for column_index in range(columns):
                self.add_edge(grid[-1][column_index], grid[0][column_index])
        if close_v and columns > 2:
            for row_index in range(rows):
                self.add_edge(grid[row_index][-1], grid[row_index][0])
        self._quads += max(0, rows - 1) * max(0, columns - 1) * (2 if diagonals else 1)
        if diagonals:
            self._triangles += 2 * max(0, rows - 1) * max(0, columns - 1)
        return grid

    def add_panel(
        self,
        origin: Sequence[float] | Vec3,
        side_axis: Sequence[float] | Vec3,
        up_axis: Sequence[float] | Vec3,
        width: float,
        height: float,
        rows: int,
        columns: int,
        *,
        part: int,
        scalar: float = 0.25,
        scalar_fn: Callable[[float, float], float] | None = None,
        diagonals: bool = False,
        warp: Callable[[float, float], Vec3] | None = None,
    ) -> list[list[int]]:
        center = as_vec(origin)
        side = normalize(as_vec(side_axis), fallback=vec3(1.0, 0.0, 0.0))
        up = normalize(as_vec(up_axis), fallback=vec3(0.0, 1.0, 0.0))
        positions: list[list[Vec3]] = []
        scalar_grid: list[list[float]] = []
        for row in range(rows):
            u = row / max(1, rows - 1)
            row_positions: list[Vec3] = []
            row_scalars: list[float] = []
            for column in range(columns):
                v = column / max(1, columns - 1)
                point = center + (v - 0.5) * width * side + (u - 0.5) * height * up
                if warp is not None:
                    point = point + warp(u, v)
                row_positions.append(point)
                row_scalars.append(scalar_fn(u, v) if scalar_fn else scalar)
            positions.append(row_positions)
            scalar_grid.append(row_scalars)
        return self.add_grid(
            positions,
            part=part,
            scalar_grid=scalar_grid,
            diagonals=diagonals,
        )

    def add_box(
        self,
        center: Sequence[float] | Vec3,
        size: Sequence[float] | Vec3,
        *,
        part: int,
        scalar: float = 0.25,
    ) -> list[int]:
        c = as_vec(center)
        half = as_vec(size) / 2.0
        corners = [
            c + np.array([sx * half[0], sy * half[1], sz * half[2]])
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ]
        ids = [self.add_point(point, part=part, scalar=scalar) for point in corners]
        # 0:-,-,-  1:-,-,+  2:-,+,-  3:-,+,+  4:+,-,-  5:+,-,+  6:+,+,-  7:+,+,+
        edges = [
            (0, 1), (0, 2), (1, 3), (2, 3),
            (4, 5), (4, 6), (5, 7), (6, 7),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        self.add_edges((ids[a], ids[b]) for a, b in edges)
        self._quads += 6
        return ids

    def add_wire_sphere(
        self,
        center: Sequence[float] | Vec3,
        radius: float,
        latitude_count: int,
        longitude_count: int,
        *,
        part: int,
        scalar: float = 0.3,
    ) -> list[list[int]]:
        c = as_vec(center)
        rings: list[list[int]] = []
        for latitude in range(1, max(2, latitude_count)):
            polar = np.pi * latitude / max(1, latitude_count)
            r = radius * np.sin(polar)
            y = radius * np.cos(polar)
            ids = self.add_ring(
                c + np.array([0.0, y, 0.0]),
                r,
                max(4, longitude_count),
                part=part,
                scalar=scalar,
                axis=(0.0, 1.0, 0.0),
            )
            rings.append(ids)
        for first, second in zip(rings, rings[1:]):
            self.bridge(first, second)
        return rings

    def add_spokes(
        self,
        inner_ring: Sequence[int],
        outer_ring: Sequence[int],
        *,
        pairs: Sequence[tuple[int, int]] | None = None,
    ) -> None:
        if pairs is None:
            self.bridge(inner_ring, outer_ring)
            return
        for inner, outer in pairs:
            self.add_edge(inner_ring[inner], outer_ring[outer])

    # ------------------------------------------------------------------
    # Transforms and labels
    # ------------------------------------------------------------------
    def add_transformed_points(
        self,
        positions: Sequence[Sequence[float] | Vec3],
        transform: Callable[[Vec3], Vec3],
        *,
        part: int,
        scalar: float = 0.25,
    ) -> list[int]:
        return [
            self.add_point(transform(as_vec(position)), part=part, scalar=scalar)
            for position in positions
        ]

    def label(self, name: str, index: int) -> None:
        self._labels[name] = int(index)

    def labeled(self, name: str) -> int:
        if name not in self._labels:
            raise KeyError(f"unknown label {name!r}")
        return self._labels[name]

    def point_at(self, index: int) -> Vec3:
        if not 0 <= index < len(self._points):
            raise IndexError("point index outside builder range")
        return self._points[int(index)].copy()

    # ------------------------------------------------------------------
    # Completion/statistics
    # ------------------------------------------------------------------
    @property
    def point_count(self) -> int:
        return len(self._points)

    @property
    def edge_count(self) -> int:
        return len(self._edges)

    @property
    def quad_count(self) -> int:
        return self._quads

    @property
    def triangle_count(self) -> int:
        return self._triangles

    def part_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for part in self._parts:
            counts[part] = counts.get(part, 0) + 1
        return dict(sorted(counts.items()))

    def finish(self) -> MeshData:
        points = np.asarray(self._points, dtype=np.float32).reshape(-1, 3)
        edges = (
            np.asarray(sorted(self._edges), dtype=np.uint32).reshape(-1, 2)
            if self._edges
            else np.empty((0, 2), dtype=np.uint32)
        )
        parts = np.asarray(self._parts, dtype=np.uint16)
        scalars = np.asarray(self._scalars, dtype=np.float32)
        return MeshData(points, edges, parts, scalars)

    def sample_path(self, path: Sequence[Vec3], count: int) -> list[Vec3]:
        return sample_curve(path, count)
