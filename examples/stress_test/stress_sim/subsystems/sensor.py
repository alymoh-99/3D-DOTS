"""Sensor mast, parabolic dish, and phased-array vanes."""

from __future__ import annotations

import numpy as np

from ..mathutils import TAU, Vec3, rotate_y, vec3
from ..mesh import MeshBuilder
from ..parts import Part
from ..thermal import heat_scalar
from .base import BuildContext


class SensorSubsystem:
    """Upper mast with a rotating dish and four phased-array panels."""

    name = "sensor_mast"

    def build(self, builder: MeshBuilder, context: BuildContext) -> None:
        detail = context.detail
        temperature = context.temperature("core")
        scalar = heat_scalar(temperature)
        mast_yaw = 0.18 * np.sin(context.time * 0.17)
        mast_tilt = 0.035 * np.sin(context.time * 0.31 + 0.8)

        def mast_transform(point: Vec3) -> Vec3:
            rotated = rotate_y(point, mast_yaw)
            # Small tilt about X, applied after yaw.
            c, s = np.cos(mast_tilt), np.sin(mast_tilt)
            return vec3(rotated[0], c * rotated[1] - s * rotated[2], s * rotated[1] + c * rotated[2])

        # Mast tube.
        mast_path = [
            mast_transform(vec3(0.0, 6.8 + 3.2 * u, 0.0))
            for u in np.linspace(0.0, 1.0, detail.count(8, 4))
        ]
        builder.add_tube(
            mast_path,
            0.09,
            detail.count(6, 4),
            part=Part.SENSOR_MAST,
            scalar=scalar,
            cap_start=True,
        )

        # Triangular stiffeners near the base.
        for index in range(detail.count(6, 3)):
            angle = TAU * index / detail.count(6, 3)
            start = mast_transform(vec3(0.16 * np.cos(angle), 7.0, 0.16 * np.sin(angle)))
            end = mast_transform(vec3(0.55 * np.cos(angle), 8.15, 0.55 * np.sin(angle)))
            builder.add_tube([start, end], 0.025, 3, part=Part.SENSOR_MAST, scalar=scalar)

        # Parabolic dish: concentric rings at rho^2 heights plus radial ribs.
        dish_center = mast_transform(vec3(0.0, 10.15, 0.0))
        dish_rings = detail.count(5, 3)
        dish_points = detail.count(24, 12)
        previous: list[int] | None = None
        for ring_index in range(1, dish_rings + 1):
            rho = ring_index / dish_rings
            radius = 1.45 * rho
            height = 0.42 * rho**2
            ring = [
                builder.add_point(
                    mast_transform(
                        vec3(radius * np.cos(TAU * index / dish_points), 10.15 + height, radius * np.sin(TAU * index / dish_points))
                    ),
                    part=Part.SENSOR_MAST,
                    scalar=scalar + 0.05 * rho,
                )
                for index in range(dish_points)
            ]
            builder.add_ring_ids(ring)
            if previous is not None:
                builder.bridge(previous, ring)
            else:
                builder.add_fan(
                    ring,
                    center=dish_center,
                    part=Part.SENSOR_MAST,
                    scalar=scalar + 0.1,
                )
            previous = ring
        # Dish rim and feed horn.
        builder.add_tube(
            [
                mast_transform(vec3(1.45 * np.cos(TAU * i / dish_points), 10.57, 1.45 * np.sin(TAU * i / dish_points)))
                for i in range(dish_points)
            ],
            0.025,
            3,
            part=Part.SENSOR_MAST,
            scalar=scalar + 0.15,
            close_path=True,
        )
        feed = [mast_transform(vec3(0.0, 10.15 + 0.2 * u, 0.0)) for u in np.linspace(0.0, 1.0, detail.count(5, 3))]
        builder.add_tube(feed, 0.04, 4, part=Part.SENSOR_MAST, scalar=scalar)

        # Phased-array vanes on the mast.
        vanes = detail.count(4, 2)
        for index in range(vanes):
            angle = TAU * index / vanes + mast_yaw
            center = mast_transform(vec3(0.42 * np.cos(angle), 8.65, 0.42 * np.sin(angle)))
            side = vec3(-np.sin(angle), 0.0, np.cos(angle))
            up = vec3(0.0, 1.0, 0.0)
            builder.add_panel(
                center,
                side,
                up,
                0.55,
                1.05,
                detail.count(4, 2),
                detail.count(3, 2),
                part=Part.SENSOR_MAST,
                scalar=scalar + 0.12,
                diagonals=True,
            )

        # A few star-tracker cans at the dish base.
        if context.config.include_micro_details:
            for index in range(detail.count(3, 2)):
                angle = TAU * index / 3.0 + 0.4
                can = mast_transform(vec3(0.75 * np.cos(angle), 9.55, 0.75 * np.sin(angle)))
                builder.add_box(can, vec3(0.16, 0.28, 0.16), part=Part.SENSOR_MAST, scalar=scalar + 0.18)
