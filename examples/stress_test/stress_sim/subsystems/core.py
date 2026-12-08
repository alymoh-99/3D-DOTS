"""Central spine, collars, and utility truss."""

from __future__ import annotations

import numpy as np

from ..mathutils import TAU, vec3
from ..mesh import MeshBuilder
from ..parts import Part
from ..thermal import heat_scalar
from .base import BuildContext


class CoreSubsystem:
    """The structural spine that every other subsystem attaches to."""

    name = "core"

    def __init__(self) -> None:
        self.bottom = -7.0
        self.top = 7.0
        self.radius = 0.62

    def build(self, builder: MeshBuilder, context: BuildContext) -> None:
        detail = context.detail
        sections = detail.count(16, 6)
        ring_count = detail.count(12, 6)
        temperature = context.temperature("core")
        core_scalar = heat_scalar(temperature)

        rings: list[list[int]] = []
        for index in range(sections):
            u = index / max(1, sections - 1)
            y = self.bottom + (self.top - self.bottom) * u
            # Four longitudinal utility conduits make the spine read as a
            # service truss rather than a bare cylinder.
            bulge = 0.06 * np.sin(u * TAU * 3.0 + context.time * 0.2)
            ring = builder.add_ring(
                vec3(0.0, y, 0.0),
                self.radius + bulge,
                ring_count,
                part=Part.CORE,
                scalar=core_scalar + 0.06 * np.cos(u * TAU),
                axis=(0.0, 1.0, 0.0),
                scalar_fn=lambda angle, u=u: core_scalar + 0.05 * np.sin(angle * 3.0 + u * 5.0),
            )
            rings.append(ring)
        for first, second in zip(rings, rings[1:]):
            builder.bridge(first, second)

        # Internal X-bracing between every other ring pair.
        for index in range(0, len(rings) - 2, 2):
            first = rings[index]
            second = rings[index + 2]
            for step in range(0, ring_count, max(1, ring_count // 4)):
                end = (step + ring_count // 2) % ring_count
                builder.add_edge(first[step], second[end])

        # Collars at the habitat plane and at both docking ends.
        for y, radius, hatch in ((3.1, 0.95, True), (-2.9, 0.95, True), (6.6, 0.85, False), (-6.55, 0.85, False)):
            collar = builder.add_ring(
                vec3(0.0, y, 0.0),
                radius,
                detail.count(16, 8),
                part=Part.CORE,
                scalar=core_scalar + 0.12,
                axis=(0.0, 1.0, 0.0),
            )
            builder.add_ring_ids(collar)
            if hatch:
                inner = builder.add_ring(
                    vec3(0.0, y + 0.08, 0.0),
                    radius * 0.62,
                    detail.count(16, 8),
                    part=Part.CORE,
                    scalar=core_scalar + 0.18,
                    axis=(0.0, 1.0, 0.0),
                )
                builder.bridge(collar, inner)
                builder.add_fan(inner, center=vec3(0.0, y + 0.08, 0.0), part=Part.CORE, scalar=core_scalar)

        # Utility conduits running around the spine.
        conduit_count = detail.count(8, 4)
        for index in range(conduit_count):
            angle = TAU * index / conduit_count
            path = [
                vec3(
                    0.88 * np.cos(angle),
                    self.bottom + 0.15 + (self.top - self.bottom - 0.3) * u,
                    0.88 * np.sin(angle),
                )
                for u in np.linspace(0.0, 1.0, detail.count(12, 4))
            ]
            builder.add_tube(
                path,
                0.045,
                detail.count(4, 3),
                part=Part.CORE,
                scalar=core_scalar + 0.08,
            )

        # A ring of exterior longerons.
        for index in range(detail.count(6, 3)):
            angle = TAU * index / max(1, detail.count(6, 3))
            path = [
                vec3(
                    0.72 * np.cos(angle),
                    self.bottom + (self.top - self.bottom) * u,
                    0.72 * np.sin(angle),
                )
                for u in np.linspace(0.0, 1.0, max(2, sections // 2))
            ]
            builder.add_tube(path, 0.035, 3, part=Part.CORE, scalar=core_scalar)

        builder.label("core_bottom", rings[0][0])
        builder.label("core_top", rings[-1][0])
        builder.label("core_mid", rings[len(rings) // 2][0])
