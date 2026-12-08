"""Deployable debris shield with modal ripple and support struts."""

from __future__ import annotations

import numpy as np

from ..mathutils import TAU, vec3
from ..mesh import MeshBuilder
from ..parts import Part
from ..thermal import stress_scalar
from .base import BuildContext


class ShieldSubsystem:
    """A conical/parabolic umbrella above the habitat ring."""

    name = "shield"

    def build(self, builder: MeshBuilder, context: BuildContext) -> None:
        detail = context.detail
        sectors = detail.count(24, 12)
        rings_count = detail.count(5, 3)
        inner_radius = 0.75
        outer_radius = 5.6
        base_y = 6.4
        scalar = stress_scalar(0.42 + 0.12 * np.sin(context.time * 0.7), reference=1.0)

        ring_ids: list[list[int]] = []
        for ring_index in range(rings_count):
            rho = (ring_index + 1) / rings_count
            radius = inner_radius + (outer_radius - inner_radius) * rho
            ring: list[int] = []
            for sector in range(sectors):
                u = sector / sectors
                v = rho
                ripple = context.ripple.at(u, v, context.time) * 1.8
                y = base_y + 0.9 * rho**1.6 + ripple
                point = vec3(radius * np.cos(TAU * u), y, radius * np.sin(TAU * u))
                ring.append(
                    builder.add_point(
                        point,
                        part=Part.SHIELD,
                        scalar=scalar + 0.12 * rho + 0.05 * np.sin(TAU * u * 3.0),
                    )
                )
            builder.add_ring_ids(ring)
            ring_ids.append(ring)

        for first, second in zip(ring_ids, ring_ids[1:]):
            builder.bridge(first, second)

        # Radial ribs divide the umbrella into panels.
        rib_count = detail.count(8, 4)
        for index in range(rib_count):
            sector = int(round(index * sectors / rib_count)) % sectors
            path = [
                builder.point_at(ring_ids[ring_index][sector])
                for ring_index in range(rings_count)
            ]
            builder.add_tube(path, 0.035, 3, part=Part.SHIELD, scalar=scalar + 0.1)

        # Perimeter hoop and support struts down to the core.
        perimeter = ring_ids[-1]
        builder.add_tube(
            [builder.point_at(index) for index in perimeter],
            0.045,
            4,
            part=Part.SHIELD,
            scalar=scalar + 0.15,
            close_path=True,
        )
        for index in range(detail.count(6, 3)):
            sector = int(round(index * sectors / detail.count(6, 3))) % sectors
            outer = builder.point_at(perimeter[sector])
            inner = builder.point_at(ring_ids[0][sector])
            builder.add_tube(
                [
                    vec3(0.78 * np.cos(TAU * sector / sectors), 6.9, 0.78 * np.sin(TAU * sector / sectors)),
                    inner,
                    outer,
                ],
                0.04,
                3,
                part=Part.SHIELD,
                scalar=scalar,
            )
            # Inward compression strut.
            builder.add_tube(
                [inner, vec3(0.72 * np.cos(TAU * sector / sectors), 7.2, 0.72 * np.sin(TAU * sector / sectors))],
                0.026,
                3,
                part=Part.SHIELD,
                scalar=scalar,
            )
