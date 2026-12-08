"""Heat-rejection wings with flow channels and modal panel ripple."""

from __future__ import annotations

import numpy as np

from ..mathutils import TAU, Vec3, rotate_x, vec3
from ..mesh import MeshBuilder
from ..parts import Part
from ..thermal import heat_scalar
from .base import BuildContext


class RadiatorSubsystem:
    """One port/starboard radiator wing."""

    def __init__(self, side: int) -> None:
        if side not in (-1, 1):
            raise ValueError("side must be -1 or +1")
        self.side = side
        self.name = "radiator_port" if side < 0 else "radiator_starboard"
        self.part = Part.RADIATOR_LEFT if side < 0 else Part.RADIATOR_RIGHT

    def build(self, builder: MeshBuilder, context: BuildContext) -> None:
        detail = context.detail
        node = "radiator_port" if self.side < 0 else "radiator_starboard"
        temperature = context.temperature(node)
        hot_scalar = heat_scalar(temperature, cold=250.0, hot=390.0)
        sections = detail.count(2, 1)
        rows = detail.count(7, 4)
        columns = detail.count(4, 2)
        angle = context.orbital.radiator_angle * self.side

        for section in range(sections):
            z0 = 2.0 + section * 2.35
            z1 = z0 + 2.05
            positions: list[list[Vec3]] = []
            scalar_grid: list[list[float]] = []
            for row in range(rows):
                u = row / max(1, rows - 1)
                z = self.side * (z0 + (z1 - z0) * u)
                row_points: list[Vec3] = []
                row_scalars = []
                for column in range(columns):
                    v = column / max(1, columns - 1)
                    y = 1.1 + 2.5 * v
                    membrane = context.membrane.displacement(u, v, context.time) * 1.4
                    local = vec3(0.28 + membrane, y - 2.0, z)
                    point = rotate_x(local, angle)
                    point[1] += 2.0
                    row_points.append(point)
                    row_scalars.append(hot_scalar + 0.06 * np.sin(TAU * u + v * 3.0))
                positions.append(row_points)
                scalar_grid.append(row_scalars)
            builder.add_grid(
                positions,
                part=self.part,
                scalar_grid=scalar_grid,
                diagonals=True,
            )

            # Coolant channels run along the long axis of each radiator panel.
            for channel in range(detail.count(3, 2)):
                v = (channel + 1) / (detail.count(3, 2) + 1)
                path = [
                    rotate_x(
                        vec3(
                            0.3
                            + 0.04
                            * np.sin(TAU * u + channel)
                            + context.membrane.displacement(u, v, context.time),
                            1.1 + 2.5 * v - 2.0,
                            self.side * (z0 + (z1 - z0) * u),
                        ),
                        angle,
                    )
                    + vec3(0.0, 2.0, 0.0)
                    for u in np.linspace(0.0, 1.0, detail.count(8, 4))
                ]
                builder.add_tube(
                    path,
                    0.02,
                    3,
                    part=self.part,
                    scalar=hot_scalar,
                )

        # Root hinge, header manifold, and structural clamps.
        root = vec3(0.0, 1.9, self.side * 1.5)
        hinge = builder.add_ring(
            root,
            0.34,
            detail.count(10, 6),
            part=self.part,
            scalar=hot_scalar,
            axis=(0.0, 0.0, 1.0),
        )
        builder.add_ring_ids(hinge)
        manifold_path = [
            vec3(0.25, 0.9 + 2.9 * u, self.side * 1.55)
            for u in np.linspace(0.0, 1.0, detail.count(8, 4))
        ]
        builder.add_tube(manifold_path, 0.07, detail.count(5, 3), part=self.part, scalar=hot_scalar)
        for u in (0.0, 1.0):
            builder.add_tube(
                [
                    vec3(0.25, 0.95 + 2.8 * u, self.side * 1.55),
                    vec3(0.28, 0.95 + 2.8 * u, self.side * 4.1),
                    vec3(0.28, 0.95 + 2.8 * u, self.side * 7.0),
                ],
                0.025,
                3,
                part=self.part,
                scalar=hot_scalar,
            )
