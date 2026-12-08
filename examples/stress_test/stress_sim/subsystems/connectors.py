"""Inter-module trusses and utility bridges.

These are optional structural details controlled by
``SceneConfig.include_connectors``.  They make the assembly read as one station
rather than a pile of independently floating parts.
"""

from __future__ import annotations

import numpy as np

from ..mathutils import TAU, vec3
from ..mesh import MeshBuilder
from ..parts import Part
from .base import BuildContext


class ConnectorSubsystem:
    """Cross-bracing between habitat, power, thermal, and propulsion modules."""

    name = "connectors"

    def build(self, builder: MeshBuilder, context: BuildContext) -> None:
        if not context.config.include_connectors:
            return
        detail = context.detail
        scalar = 0.32 + 0.04 * np.sin(context.time * 0.5)

        # Four long stand-off trusses between the habitat plane and the spine.
        for index in range(detail.count(4, 2)):
            angle = TAU * index / detail.count(4, 2) + context.habitat.angle(context.time)
            upper = vec3(
                0.95 * np.cos(angle),
                2.15,
                0.95 * np.sin(angle),
            )
            lower = vec3(
                0.95 * np.cos(angle + 0.35),
                0.55,
                0.95 * np.sin(angle + 0.35),
            )
            outer = vec3(
                3.6 * np.cos(angle),
                2.15,
                3.6 * np.sin(angle),
            )
            builder.add_tube(
                [upper, outer, lower],
                0.035,
                detail.count(4, 3),
                part=Part.HABITAT,
                scalar=scalar + 0.08,
            )

        # Diagonal braces from the core top to the shield support ring.
        for index in range(detail.count(4, 2)):
            angle = TAU * index / detail.count(4, 2) + np.pi / 4
            builder.add_tube(
                [
                    vec3(0.7 * np.cos(angle), 6.5, 0.7 * np.sin(angle)),
                    vec3(2.8 * np.cos(angle), 6.8, 2.8 * np.sin(angle)),
                    vec3(5.4 * np.cos(angle), 7.3, 5.4 * np.sin(angle)),
                ],
                0.032,
                detail.count(4, 3),
                part=Part.SHIELD,
                scalar=scalar + 0.1,
            )

        # Solar-boom stabilizers down to the core.
        for side in (-1, 1):
            root = vec3(1.25 * side, 1.55, 0.0)
            builder.add_tube(
                [
                    vec3(0.72 * side, 2.3, 0.0),
                    root + vec3(0.0, 0.45, 0.55),
                    vec3(4.8 * side, 1.55, 0.0),
                ],
                0.03,
                3,
                part=Part.SOLAR_LEFT if side < 0 else Part.SOLAR_RIGHT,
                scalar=scalar,
            )
            builder.add_tube(
                [
                    vec3(0.72 * side, 0.8, 0.0),
                    root + vec3(0.0, -0.45, -0.55),
                    vec3(4.8 * side, 1.55, 0.0),
                ],
                0.03,
                3,
                part=Part.SOLAR_LEFT if side < 0 else Part.SOLAR_RIGHT,
                scalar=scalar,
            )
            # Radiator root brace.
            builder.add_tube(
                [
                    vec3(0.5 * side, 0.9, 1.2 * side),
                    vec3(0.3 * side, 2.9, 3.1 * side),
                ],
                0.032,
                3,
                part=Part.RADIATOR_LEFT if side < 0 else Part.RADIATOR_RIGHT,
                scalar=scalar + 0.05,
            )

        # Engine thrust-frame diagonals.
        for x in (-1.15, 1.15):
            for z in (-0.9, 0.9):
                builder.add_tube(
                    [vec3(x, -6.9, z), vec3(x * 1.8, -7.4, z * 1.8), vec3(x, -6.95, z)],
                    0.028,
                    3,
                    part=Part.ENGINES,
                    scalar=scalar + 0.12,
                )
