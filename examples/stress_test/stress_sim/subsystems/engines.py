"""Gimballed engine cluster and pulsing exhaust plumes."""

from __future__ import annotations

import numpy as np

from ..mathutils import TAU, rotate_x, rotate_z, vec3
from ..mesh import MeshBuilder
from ..parts import Part
from ..thermal import heat_scalar
from .base import BuildContext


class EngineSubsystem:
    """Four throttleable engines mounted under the core."""

    name = "engines"

    def __init__(self) -> None:
        self.centers = (
            vec3(-1.15, -7.55, -0.9),
            vec3(1.15, -7.55, -0.9),
            vec3(-1.15, -7.55, 0.9),
            vec3(1.15, -7.55, 0.9),
        )

    def build(self, builder: MeshBuilder, context: BuildContext) -> None:
        detail = context.detail
        heat = min(
            1.0,
            heat_scalar(context.temperature("engine"), cold=260.0, hot=760.0)
            + 0.05 * context.engines.throttle(context.time),
        )
        nozzle_rings = detail.count(5, 3)
        ring_points = detail.count(10, 5)
        plume_rings = detail.count(4, 2)
        plume_points = ring_points

        for index, center in enumerate(self.centers):
            gimbal_x, gimbal_z = context.engines.gimbal(index, context.time)
            rings: list[list[int]] = []
            exit_radius = 0.26
            for ring_index in range(nozzle_rings):
                u = ring_index / max(1, nozzle_rings - 1)
                local_y = -0.32 * u
                radius = 0.10 + 0.18 * u**1.25
                exit_radius = radius
                ring_ids: list[int] = []
                for point_index in range(ring_points):
                    angle = TAU * point_index / ring_points
                    local = vec3(
                        radius * np.cos(angle),
                        local_y,
                        radius * np.sin(angle),
                    )
                    local = rotate_x(local, gimbal_x)
                    local = rotate_z(local, gimbal_z)
                    scalar = min(1.0, heat + 0.08 * np.cos(angle + context.time))
                    ring_ids.append(
                        builder.add_point(center + local, part=Part.ENGINES, scalar=scalar)
                    )
                builder.add_ring_ids(ring_ids)
                rings.append(ring_ids)
            for first, second in zip(rings, rings[1:]):
                builder.bridge(first, second)
            builder.add_fan(
                rings[0],
                center=center,
                part=Part.ENGINES,
                scalar=heat,
            )

            # Gimbal mount and thrust structure back to the core.
            mount = builder.add_ring(
                center + vec3(0.0, -0.04, 0.0),
                0.2,
                detail.count(8, 4),
                part=Part.ENGINES,
                scalar=heat,
                axis=(0.0, 1.0, 0.0),
            )
            builder.add_ring_ids(mount)
            builder.add_tube(
                [center + vec3(0.0, 0.0, 0.0), center + vec3(0.0, 0.65, 0.0)],
                0.045,
                3,
                part=Part.ENGINES,
                scalar=heat,
            )

            # Exhaust plume: rings expand and contract with the throttle pulse.
            previous = rings[-1]
            for plume_index in range(plume_rings):
                u = (plume_index + 1) / plume_rings
                radius = context.engines.plume_radius(index, exit_radius, u, context.time)
                y = -0.35 - 0.30 * u
                plume_ring: list[int] = []
                for point_index in range(plume_points):
                    angle = TAU * point_index / plume_points
                    local = vec3(radius * np.cos(angle), y, radius * np.sin(angle))
                    local = rotate_x(local, gimbal_x)
                    local = rotate_z(local, gimbal_z)
                    value = min(1.0, 0.82 + 0.12 * context.engines.pulse(index, context.time))
                    plume_ring.append(
                        builder.add_point(center + local, part=Part.ENGINES, scalar=value)
                    )
                builder.add_ring_ids(plume_ring)
                builder.bridge(previous, plume_ring)
                previous = plume_ring
            builder.add_fan(
                previous,
                center=center + vec3(0.0, -0.35 - 0.30 - 0.24, 0.0),
                part=Part.ENGINES,
                scalar=0.95,
            )

        # Cross-bracing between the four engine pylons.
        for first, second in zip(self.centers, self.centers[1:]):
            builder.add_tube(
                [first + vec3(0.0, 0.55, 0.0), second + vec3(0.0, 0.55, 0.0)],
                0.032,
                3,
                part=Part.ENGINES,
                scalar=heat,
            )
        # Engine thrust plate under the core.
        plate = builder.add_ring(
            vec3(0.0, -6.9, 0.0),
            2.0,
            detail.count(16, 8),
            part=Part.ENGINES,
            scalar=heat,
            axis=(0.0, 1.0, 0.0),
        )
        builder.add_ring_ids(plate)
        builder.add_fan(plate, center=vec3(0.0, -6.9, 0.0), part=Part.ENGINES, scalar=heat)
        for center in self.centers:
            builder.add_tube(
                [vec3(0.0, -6.9, 0.0), center + vec3(0.0, 0.65, 0.0)],
                0.03,
                3,
                part=Part.ENGINES,
                scalar=heat,
            )
