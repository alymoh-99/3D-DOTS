"""Pressurised habitat torus, radial spokes, and window bands."""

from __future__ import annotations

import numpy as np

from ..config import HABITAT_MAJOR_RADIUS, HABITAT_TUBE_RADIUS
from ..mathutils import TAU, Vec3, normalize, vec3
from ..mesh import MeshBuilder
from ..parts import Part
from ..thermal import heat_scalar
from .base import BuildContext


class HabitatSubsystem:
    """A rotating torus with visible window/rib structure."""

    name = "habitat"

    def __init__(self) -> None:
        self.major_radius = HABITAT_MAJOR_RADIUS
        self.tube_radius = HABITAT_TUBE_RADIUS
        self.center_y = 1.45

    def _torus_point(self, u: float, v: float, radius_offset: float = 0.0) -> Vec3:
        radial = self.major_radius + (self.tube_radius + radius_offset) * np.cos(v)
        return vec3(
            radial * np.cos(u),
            self.center_y + (self.tube_radius + radius_offset) * np.sin(v),
            radial * np.sin(u),
        )

    def build(self, builder: MeshBuilder, context: BuildContext) -> None:
        detail = context.detail
        major_count = detail.count(30, 14)
        tube_count = detail.count(10, 6)
        phase = context.habitat.angle(context.time)
        radius_offset = context.habitat.radius_offset(context.time)
        temperature = context.temperature("habitat")
        habitat_scalar = heat_scalar(temperature)

        rings: list[list[int]] = []
        for major in range(major_count):
            u = TAU * major / major_count + phase
            ring: list[int] = []
            for tube in range(tube_count):
                v = TAU * tube / tube_count
                point = self._torus_point(u, v, radius_offset)
                # Window bands alternate around the outer hull.
                window = 0.12 * max(0.0, np.cos(v)) * (1 if major % 3 == 0 else 0)
                scalar = habitat_scalar + 0.05 * np.sin(u * 3.0 + v * 2.0) + window
                ring.append(builder.add_point(point, part=Part.HABITAT, scalar=scalar))
            builder.add_ring_ids(ring)
            rings.append(ring)
        for first, second in zip(rings, rings[1:]):
            builder.bridge(first, second)
        builder.bridge(rings[-1], rings[0])

        # Radial ribs: one slightly raised tube around every quarter.
        rib_count = detail.count(8, 4)
        for index in range(rib_count):
            u = TAU * index / rib_count + phase
            path = [
                self._torus_point(u, TAU * j / detail.count(24, 12), 0.055)
                for j in range(detail.count(24, 12))
            ]
            builder.add_tube(
                path,
                0.025,
                3,
                part=Part.HABITAT,
                scalar=habitat_scalar + 0.08,
                close_path=True,
            )

        # Spokes tie the torus to the central spine.
        spokes = detail.count(8, 4)
        for index in range(spokes):
            angle = TAU * index / spokes + phase
            inner_radius = 0.76
            outer_radius = self.major_radius - self.tube_radius * 0.85
            path = [
                vec3(
                    inner_radius * np.cos(angle),
                    self.center_y,
                    inner_radius * np.sin(angle),
                ),
                vec3(
                    0.5 * (inner_radius + outer_radius) * np.cos(angle),
                    self.center_y,
                    0.5 * (inner_radius + outer_radius) * np.sin(angle),
                ),
                vec3(
                    outer_radius * np.cos(angle),
                    self.center_y,
                    outer_radius * np.sin(angle),
                ),
            ]
            builder.add_tube(
                path,
                0.055,
                detail.count(5, 3),
                part=Part.HABITAT,
                scalar=habitat_scalar + 0.04,
            )

        # A thin equatorial handrail makes the rotation visually legible.
        rail_count = detail.count(36, 18)
        path = [
            self._torus_point(TAU * index / rail_count + phase, 0.0, 0.04)
            for index in range(rail_count)
        ]
        builder.add_tube(
            path,
            0.018,
            3,
            part=Part.HABITAT,
            scalar=habitat_scalar + 0.12,
            close_path=True,
        )

        if not context.config.include_micro_details:
            return

        # External window frames: small quads at selected major angles.
        window_count = detail.count(10, 6)
        rows = max(2, detail.count(3, 2))
        columns = max(2, detail.count(3, 2))
        for index in range(window_count):
            u = TAU * index / window_count + phase
            center_radius = self.major_radius + self.tube_radius * 1.012
            center = vec3(center_radius * np.cos(u), self.center_y, center_radius * np.sin(u))
            side = normalize(vec3(-np.sin(u), 0.0, np.cos(u)))
            up = vec3(0.0, 1.0, 0.0)
            builder.add_panel(
                center,
                side,
                up,
                0.55,
                0.42,
                rows,
                columns,
                part=Part.HABITAT,
                scalar=habitat_scalar + 0.25,
                diagonals=False,
            )

        # Small ladders / maintenance walkway around the inner rim.
        for index in range(detail.count(6, 3)):
            u = TAU * index / detail.count(6, 3) + phase
            for step in range(max(2, detail.count(4, 2))):
                v = -0.85 + 0.5 * step
                point = self._torus_point(u, v, 0.08)
                ring = builder.add_ring(
                    point,
                    0.055,
                    4,
                    part=Part.HABITAT,
                    scalar=habitat_scalar + 0.18,
                    axis=normalize(vec3(-np.sin(u), 0.0, np.cos(u))),
                )
                builder.add_ring_ids(ring)
