"""Procedural spacecraft: live WebGL visualization and standalone preview.

Run directly:

    python examples/spacecraft_test.py

The script validates geometry at 0.25x, 1x, and 2x, exports
``spacecraft_preview.html`` (offline-capable), then opens the live Python
viewer.  For headless verification:

    python examples/spacecraft_test.py --no-live
    python examples/spacecraft_test.py --live-seconds 2 --no-open
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

from threeddots import ConnectedModel, export_html, show

TAU = 2.0 * np.pi


class _Builder:
    """Accumulates vertices, edges, and a per-vertex heat/stress scalar."""

    def __init__(self) -> None:
        self.points: list[list[float]] = []
        self.scalars: list[float] = []
        self.parts: list[int] = []
        self.edges: list[tuple[int, int]] = []
        self._edge_set: set[tuple[int, int]] = set()

    def point(
        self, xyz: tuple[float, float, float], scalar: float, part: int = 0
    ) -> int:
        index = len(self.points)
        self.points.append([float(xyz[0]), float(xyz[1]), float(xyz[2])])
        self.scalars.append(float(np.clip(scalar, 0.0, 1.0)))
        self.parts.append(int(part))
        return index

    def edge(self, a: int, b: int) -> None:
        if a == b:
            return
        key = (a, b) if a < b else (b, a)
        if key not in self._edge_set:
            self._edge_set.add(key)
            self.edges.append(key)

    def ring_edges(self, ring: list[int]) -> None:
        for i, vertex in enumerate(ring):
            self.edge(vertex, ring[(i + 1) % len(ring)])

    def bridge(self, first: list[int], second: list[int]) -> None:
        for a, b in zip(first, second):
            self.edge(a, b)

    def fan(self, apex: int, ring: list[int]) -> None:
        for vertex in ring:
            self.edge(apex, vertex)

    def result(self) -> dict[str, np.ndarray]:
        points = np.asarray(self.points, dtype=np.float32)
        edges = np.asarray(self.edges, dtype=np.uint32).reshape(-1, 2)
        scalars = np.asarray(self.scalars, dtype=np.float32)
        part_ids = np.asarray(self.parts, dtype=np.uint16)
        return {
            "points": points,
            "edges": edges,
            "scalars": scalars,
            "part_ids": part_ids,
        }


def _ring_x(
    builder: _Builder,
    x: float,
    radius: float,
    count: int,
    *,
    center_y: float = 0.0,
    center_z: float = 0.0,
    scalar: float = 0.3,
    phase: float = 0.0,
    part: int = 0,
) -> list[int]:
    ring: list[int] = []
    for i in range(count):
        angle = TAU * i / count
        y = center_y + radius * np.cos(angle)
        z = center_z + radius * np.sin(angle)
        ring.append(
            builder.point(
                (x, y, z),
                scalar + 0.04 * np.sin(angle * 3.0 + phase),
                part=part,
            )
        )
    return ring


def _add_fuselage(builder: _Builder, resolution: float, t: float) -> tuple[int, list[int]]:
    sections = max(4, int(round(10.0 * resolution)))
    ring_count = max(6, int(round(12.0 * resolution)))
    rear_x, front_x = -2.50, 2.65
    rings: list[list[int]] = []
    for section in range(sections):
        u = 0.08 + 0.90 * section / (sections - 1)
        x = rear_x + (front_x - rear_x) * u
        radius = 0.62 * np.sin(np.pi * u) ** 0.45
        stress = 0.18 + 0.34 * u + 0.04 * np.sin(t * 0.9 + u * 5.0)
        rings.append(
            _ring_x(builder, x, radius, ring_count, scalar=stress, phase=t * 0.7)
        )

    for ring in rings:
        builder.ring_edges(ring)
    for first, second in zip(rings, rings[1:]):
        builder.bridge(first, second)

    rear_center = builder.point((rear_x - 0.14, 0.0, 0.0), 0.22)
    nose_tip = builder.point((3.25, 0.0, 0.0), 0.52)
    builder.fan(rear_center, rings[0])
    builder.fan(nose_tip, rings[-1])

    # A dorsal spine ties the fuselage rings together along the top.
    spine = [
        builder.point(
            (
                rear_x + (front_x - rear_x) * (0.08 + 0.90 * i / (sections - 1)),
                0.64 * np.sin(np.pi * (0.08 + 0.90 * i / (sections - 1))) ** 0.45 + 0.02,
                0.0,
            ),
            0.30,
        )
        for i in range(sections)
    ]
    for first, second in zip(spine, spine[1:]):
        builder.edge(first, second)
    return rear_center, rings


def _add_wing(
    builder: _Builder,
    resolution: float,
    t: float,
    side: int,
    *,
    root_x: float,
    root_z: float,
    tip_z: float,
    root_chord: float,
    sweep: float,
    dihedral: float,
    base_y: float,
    scalar_base: float,
    sample_scale: float,
    tip_fin: bool,
    part: int,
) -> None:
    span_count = max(2, int(round(5.0 * resolution * sample_scale)))
    chord_count = max(2, int(round(4.0 * resolution * sample_scale)))
    grid: list[list[int]] = []
    coords: list[list[tuple[float, float, float]]] = []

    for span_index in range(span_count):
        s = span_index / (span_count - 1)
        z = side * (root_z + (tip_z - root_z) * s)
        y = (
            base_y
            + dihedral * s**1.5
            + 0.018 * np.sin(t * 1.7 + s * 3.0 + (0.0 if side < 0 else 1.1)) * s
        )
        x_center = root_x - sweep * s**1.45
        chord = root_chord * (1.0 - 0.68 * s)
        row: list[int] = []
        row_coords: list[tuple[float, float, float]] = []
        for chord_index in range(chord_count):
            c = chord_index / (chord_count - 1)
            x = x_center + chord * (0.55 - c)
            camber = 0.045 * np.sin(np.pi * c) * (1.0 - 0.35 * s)
            point = (x, y + camber, z)
            row_coords.append(point)
            row.append(
                builder.point(
                    point,
                    scalar_base + 0.16 * s + 0.05 * abs(c - 0.5) + 0.02 * np.sin(t + s * 4.0),
                    part=part,
                )
            )
        grid.append(row)
        coords.append(row_coords)

    for span_index in range(span_count):
        for chord_index in range(chord_count - 1):
            builder.edge(grid[span_index][chord_index], grid[span_index][chord_index + 1])
    for span_index in range(span_count - 1):
        for chord_index in range(chord_count):
            builder.edge(grid[span_index][chord_index], grid[span_index + 1][chord_index])
        # Internal diagonal struts across every other wing bay.
        if span_index % 2 == 0:
            builder.edge(grid[span_index][0], grid[span_index + 1][-1])
            builder.edge(grid[span_index + 1][0], grid[span_index][-1])

    if tip_fin:
        tip_lead = coords[-1][0]
        tip_trail = coords[-1][-1]
        front = builder.point(
            (tip_lead[0] - 0.10, tip_lead[1] + 0.38, tip_lead[2]), 0.46, part=part
        )
        top = builder.point(
            (tip_lead[0] - 0.34, tip_lead[1] + 0.55, tip_lead[2]), 0.48, part=part
        )
        back = builder.point(
            (tip_trail[0] - 0.12, tip_trail[1] + 0.24, tip_trail[2]), 0.42, part=part
        )
        builder.edge(grid[-1][0], front)
        builder.edge(front, top)
        builder.edge(top, back)
        builder.edge(back, grid[-1][-1])
        builder.edge(front, back)

    # A short root fairing connects the wing to the hull visually.
    root_lead = grid[0][0]
    root_trail = grid[0][-1]
    root_x_pos = coords[0][0][0]
    fairing = builder.point(
        (root_x_pos - 0.05, base_y - 0.06, side * root_z * 0.92),
        0.34,
        part=part,
    )
    builder.edge(root_lead, fairing)
    builder.edge(root_trail, fairing)


def _add_vertical_tail(builder: _Builder, resolution: float, part: int) -> None:
    rows = max(2, int(round(4.0 * resolution)))
    columns = max(2, int(round(3.0 * resolution)))
    grid: list[list[int]] = []
    for row_index in range(rows):
        s = row_index / (rows - 1)
        row: list[int] = []
        for column_index in range(columns):
            c = column_index / (columns - 1)
            x = -1.30 - 0.58 * s - 0.55 * c
            y = 0.06 + 0.92 * s - 0.04 * c
            row.append(builder.point((x, y, 0.0), 0.30 + 0.12 * s, part=part))
        grid.append(row)
    for row_index in range(rows):
        for column_index in range(columns - 1):
            builder.edge(grid[row_index][column_index], grid[row_index][column_index + 1])
    for row_index in range(rows - 1):
        for column_index in range(columns):
            builder.edge(grid[row_index][column_index], grid[row_index + 1][column_index])


def _add_engine(
    builder: _Builder,
    resolution: float,
    t: float,
    side: int,
    *,
    tail_center: int,
    part: int,
) -> None:
    ring_count = max(3, int(round(5.0 * resolution)))
    point_count = max(4, int(round(8.0 * resolution)))
    throat_x, exit_x = -2.12, -3.02
    center_y, center_z = -0.03, side * 0.34
    phase = 0.0 if side < 0 else 1.3
    tilt = 0.065 * np.sin(t * 1.8 + phase)
    cos_tilt, sin_tilt = np.cos(tilt), np.sin(tilt)

    rings: list[list[int]] = []
    exit_radius = 0.0
    for ring_index in range(ring_count):
        u = ring_index / (ring_count - 1)
        local_x = throat_x + (exit_x - throat_x) * u
        radius = 0.10 + 0.17 * u**1.25
        exit_radius = radius
        ring: list[int] = []
        for point_index in range(point_count):
            angle = TAU * point_index / point_count
            dx = local_x - throat_x
            dy = radius * np.cos(angle)
            x = throat_x + dx * cos_tilt - dy * sin_tilt
            y = center_y + dx * sin_tilt + dy * cos_tilt
            z = center_z + radius * np.sin(angle)
            heat = 0.64 + 0.22 * u + 0.04 * np.sin(angle * 2.0 + t * 3.0 + phase)
            ring.append(builder.point((x, y, z), heat, part=part))
        rings.append(ring)
        builder.ring_edges(ring)
    for first, second in zip(rings, rings[1:]):
        builder.bridge(first, second)

    mount = builder.point((throat_x, center_y, center_z), 0.50, part=part)
    builder.fan(mount, rings[0])
    builder.edge(tail_center, mount)

    # Pulsing exhaust rings.  The pulse changes radii and heat, never topology.
    plume_rings = max(2, int(round(4.0 * resolution)))
    plume_points = max(4, int(round(6.0 * resolution)))
    pulse = 0.5 + 0.5 * np.sin(t * 4.2 + phase)
    previous = rings[-1]
    plume_ring_ids: list[list[int]] = []
    for plume_index in range(plume_rings):
        u = (plume_index + 1) / plume_rings
        x = exit_x - 0.18 - 0.22 * u
        radius = exit_radius * (0.36 + 0.42 * u) * (0.86 + 0.22 * pulse)
        ring = _ring_x(
            builder,
            x,
            radius,
            plume_points,
            center_y=center_y,
            center_z=center_z,
            scalar=0.82 + 0.16 * pulse,
            phase=t * 2.4,
            part=part,
        )
        builder.ring_edges(ring)
        builder.bridge(previous, ring)
        previous = ring
        plume_ring_ids.append(ring)

    # Keep the plume length fixed as resolution adds intermediate rings.
    plume_tip = builder.point(
        (exit_x - 0.62, center_y, center_z), 0.92, part=part
    )
    builder.fan(plume_tip, plume_ring_ids[-1])


def spacecraft_model(resolution: float, t: float) -> dict[str, np.ndarray]:
    """Build a recognizable procedural spacecraft as connected points/edges."""

    resolution = max(0.05, float(resolution))
    builder = _Builder()
    tail_center, _rings = _add_fuselage(builder, resolution, t)

    # Main swept wings.
    for side in (-1, 1):
        _add_wing(
            builder,
            resolution,
            t,
            side,
            root_x=0.55,
            root_z=0.36,
            tip_z=2.35,
            root_chord=1.75,
            sweep=1.05,
            dihedral=0.20,
            base_y=-0.08,
            scalar_base=0.28,
            sample_scale=1.0,
            tip_fin=True,
            part=1 if side < 0 else 2,
        )
        # Smaller rear stabilizers.
        _add_wing(
            builder,
            resolution,
            t,
            side,
            root_x=-1.62,
            root_z=0.22,
            tip_z=1.15,
            root_chord=0.82,
            sweep=0.50,
            dihedral=0.06,
            base_y=0.01,
            scalar_base=0.30,
            sample_scale=0.72,
            tip_fin=False,
            part=3,
        )

    _add_vertical_tail(builder, resolution, part=3)
    for side in (-1, 1):
        _add_engine(
            builder,
            resolution,
            t,
            side,
            tail_center=tail_center,
            part=4 if side < 0 else 5,
        )

    return builder.result()


def validate_geometry(
    resolutions: tuple[float, ...] = (0.25, 1.0, 2.0, 4.0),
) -> dict[float, tuple[int, int]]:
    """Run structural and scaling assertions; return point/edge counts."""

    counts: dict[float, tuple[int, int]] = {}
    for resolution in resolutions:
        data = spacecraft_model(resolution, 0.65)
        points = data["points"]
        edges = data["edges"]
        scalars = data["scalars"]
        parts = data["part_ids"]

        assert isinstance(points, np.ndarray) and points.ndim == 2 and points.shape[1] == 3
        assert isinstance(edges, np.ndarray) and edges.ndim == 2 and edges.shape[1] == 2
        assert points.shape[0] > 0, "spacecraft must contain points"
        assert edges.shape[0] > 0, "spacecraft must contain edges"
        assert points.dtype == np.float32
        assert edges.dtype in (np.uint32, np.int32)
        assert scalars.shape == (points.shape[0],)
        assert parts.shape == (points.shape[0],)
        assert np.array_equal(np.unique(parts), np.arange(6, dtype=parts.dtype))
        assert np.isfinite(points).all()
        assert np.isfinite(scalars).all()
        assert np.all((scalars >= 0.0) & (scalars <= 1.0))
        assert 0 <= int(edges.min()) and int(edges.max()) < points.shape[0]
        assert not np.any(edges[:, 0] == edges[:, 1]), "no self-loop edges"
        counts[resolution] = (points.shape[0], edges.shape[0])

    ordered = [counts[value] for value in resolutions]
    assert all(
        previous[0] < current[0] for previous, current in zip(ordered, ordered[1:])
    ), f"point scaling is not smooth: {counts}"
    assert all(
        previous[1] < current[1] for previous, current in zip(ordered, ordered[1:])
    ), f"edge scaling is not smooth: {counts}"

    # Animation must move vertices without changing edge connectivity.
    first = spacecraft_model(1.0, 0.0)
    second = spacecraft_model(1.0, 1.3)
    assert np.array_equal(first["edges"], second["edges"]), "animation changed edge topology"
    assert not np.allclose(first["points"], second["points"]), "animation did not move geometry"

    return counts


def build_model(frame_count: int = 90) -> ConnectedModel:
    """Create the animated model used by both live and standalone modes."""

    return ConnectedModel.from_callback(
        spacecraft_model,
        resolution=1.0,
        frame_count=frame_count,
        fps=30.0,
        name="Procedural spacecraft",
        max_points=40_000,
        max_edges=80_000,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-live",
        action="store_true",
        help="validate and export only; do not start the live viewer",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="do not launch a browser",
    )
    parser.add_argument(
        "--live-seconds",
        type=float,
        default=0.0,
        help="run the live server for N seconds, then exit (0 = block until Ctrl+C)",
    )
    parser.add_argument(
        "--frames", type=int, default=90, help="animation frame count (default: 90)"
    )
    parser.add_argument(
        "--quality",
        choices=("medium", "high"),
        default=None,
        help="geometry profile (default: THREEDDOTS_QUALITY or medium)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("spacecraft_preview.html"),
        help="standalone preview path",
    )
    args = parser.parse_args(argv)
    if args.quality:
        os.environ["THREEDDOTS_QUALITY"] = args.quality

    counts = validate_geometry()
    print("validated spacecraft geometry:")
    for resolution, (point_count, edge_count) in counts.items():
        print(f"  {resolution:>4.2f}x: {point_count:5d} points, {edge_count:5d} edges")

    model = build_model(frame_count=max(2, int(args.frames)))
    preview = export_html(
        model,
        args.output,
        title="Procedural spacecraft · preview",
    )
    print(f"standalone preview: {preview} ({preview.stat().st_size:,} bytes)")
    print(
        f"model: {model.frame_count} frames, {model.point_count} points, "
        f"{model.edge_count} edges at 1x | {model.quality} quality | "
        f"{model.part_count} parts"
    )

    if args.no_live:
        return 0

    if args.live_seconds > 0:
        viewer = show(
            model,
            save=False,
            block=False,
            open_browser=not args.no_open,
            title="Procedural spacecraft · live",
        )
        try:
            time.sleep(max(0.1, args.live_seconds))
        finally:
            viewer.shutdown()
        return 0

    show(
        model,
        save=False,
        block=True,
        open_browser=not args.no_open,
        title="Procedural spacecraft · live",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
