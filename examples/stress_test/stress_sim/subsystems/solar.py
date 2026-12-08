"""Port/starboard solar booms and photovoltaic wing grids."""

from __future__ import annotations

import numpy as np

from ..mathutils import TAU, Vec3, normalize, rotate_x, vec3
from ..mesh import MeshBuilder
from ..parts import Part
from ..thermal import heat_scalar
from .base import BuildContext


class SolarSubsystem:
    """One solar wing; construct two instances for port/starboard."""

    def __init__(self, side: int) -> None:
        if side not in (-1, 1):
            raise ValueError("side must be -1 or +1")
        self.side = side
        self.name = "solar_port" if side < 0 else "solar_starboard"
        self.part = Part.SOLAR_LEFT if side < 0 else Part.SOLAR_RIGHT
        self.root = vec3(1.25 * side, 1.55, 0.0)
        self.boom_end = vec3(9.5 * side, 1.55, 0.0)

    def build(self, builder: MeshBuilder, context: BuildContext) -> None:
        detail = context.detail
        temperature = context.temperature(f"solar_{'port' if self.side < 0 else 'starboard'}")
        flux_scalar = heat_scalar(temperature)
        tracking = context.orbital.array_angle + 0.24 * np.sin(context.time * 0.21 + self.side)
        sun_alignment = abs(float(normalize(context.orbital.sun) @ vec3(0.0, 1.0, 0.0)))
        panel_scalar = min(1.0, 0.32 + 0.45 * sun_alignment + 0.08 * np.sin(context.time * 0.5))

        # Boom: a tapered structural tube from the core to the wing root.
        boom_points = [
            vec3(
                self.root[0] + (self.boom_end[0] - self.root[0]) * u,
                self.root[1] + 0.04 * np.sin(TAU * u + context.time * 0.1),
                self.side * 0.02 * np.sin(TAU * u * 1.7),
            )
            for u in np.linspace(0.0, 1.0, detail.count(10, 4))
        ]
        builder.add_tube(
            boom_points,
            0.11,
            detail.count(6, 4),
            part=self.part,
            scalar=flux_scalar,
            cap_start=True,
            cap_end=True,
        )
        hinge = builder.add_ring(
            self.root,
            0.28,
            detail.count(10, 6),
            part=self.part,
            scalar=flux_scalar + 0.1,
            axis=(1.0, 0.0, 0.0),
        )
        builder.add_ring_ids(hinge)

        sections = detail.count(3, 2)
        rows = detail.count(6, 3)
        columns = detail.count(6, 3)
        panel_length = 2.15
        panel_width = 2.0
        for section in range(sections):
            center_x = (4.0 + section * 2.15) * self.side
            # Rotate each wing section around the boom's X axis.  The small
            # section-to-section phase adds a visible flex ripple.
            section_phase = 0.06 * np.sin(context.time * 0.9 + section * 0.8)
            angle = tracking + section_phase
            positions: list[list[Vec3]] = []
            scalar_grid: list[list[float]] = []
            for row in range(rows):
                u = row / max(1, rows - 1)
                row_positions: list[Vec3] = []
                row_scalars: list[float] = []
                for column in range(columns):
                    v = column / max(1, columns - 1)
                    local = vec3(
                        center_x + (v - 0.5) * panel_length,
                        0.0,
                        (u - 0.5) * panel_width,
                    )
                    point = self.root + rotate_x(local, angle)
                    row_positions.append(point)
                    cell = 0.18 * ((row + column) % 4 == 0)
                    row_scalars.append(min(1.0, panel_scalar + cell))
                positions.append(row_positions)
                scalar_grid.append(row_scalars)
            builder.add_grid(
                positions,
                part=self.part,
                scalar_grid=scalar_grid,
                diagonals=True,
            )
            # A central spar emphasizes the long axis of the panel.
            builder.add_tube(
                [
                    self.root + rotate_x(vec3(center_x, 0.0, z), angle)
                    for z in np.linspace(-panel_width / 2, panel_width / 2, detail.count(5, 3))
                ],
                0.022,
                3,
                part=self.part,
                scalar=panel_scalar,
            )

        # A short outboard cap/fin at the boom end.
        cap = builder.add_ring(
            self.boom_end,
            0.3,
            detail.count(8, 4),
            part=self.part,
            scalar=flux_scalar,
            axis=(1.0, 0.0, 0.0),
        )
        builder.add_ring_ids(cap)
        builder.add_fan(cap, center=self.boom_end, part=self.part, scalar=flux_scalar)

        # Port/starboard wing root connectors back to the core.
        for offset in (-0.45, 0.45):
            builder.add_tube(
                [
                    self.root,
                    self.root + vec3(0.0, offset, self.side * 0.12),
                    self.root + vec3(0.6 * self.side, offset * 0.3, 0.0),
                ],
                0.035,
                3,
                part=self.part,
                scalar=flux_scalar,
            )
