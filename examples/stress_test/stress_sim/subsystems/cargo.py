"""Cargo carousel: rotating pods, clamps, and transfer rails."""

from __future__ import annotations

import numpy as np

from ..mathutils import TAU, Vec3, vec3
from ..mesh import MeshBuilder
from ..parts import Part
from ..thermal import stress_scalar
from .base import BuildContext


class CargoSubsystem:
    """Four cargo pods on a circumferential rail."""

    name = "cargo"

    def build(self, builder: MeshBuilder, context: BuildContext) -> None:
        detail = context.detail
        count = context.cargo.count
        scalar = stress_scalar(0.38 + 0.1 * np.sin(context.time * 0.4), reference=1.0)

        # Circular rail ring around the habitat plane.
        rail_radius = context.cargo.radius + 0.25
        rail = builder.add_ring(
            vec3(0.0, 1.55, 0.0),
            rail_radius,
            detail.count(40, 18),
            part=Part.CARGO,
            scalar=scalar,
            axis=(0.0, 1.0, 0.0),
        )
        builder.add_ring_ids(rail)
        # Rail standoffs to the core.
        for index in range(detail.count(4, 2)):
            angle = TAU * index / detail.count(4, 2)
            builder.add_tube(
                [
                    vec3(0.82 * np.cos(angle), 1.55, 0.82 * np.sin(angle)),
                    vec3(rail_radius * np.cos(angle), 1.55, rail_radius * np.sin(angle)),
                ],
                0.03,
                3,
                part=Part.CARGO,
                scalar=scalar,
            )

        for index in range(count):
            center = context.cargo.position(index, context.time)
            angle = context.cargo.angle(index, context.time)
            forward = vec3(np.cos(angle), 0.0, np.sin(angle))
            side = vec3(-np.sin(angle), 0.0, np.cos(angle))

            # Clamp arms from rail to pod.
            clamp = center - forward * 0.4
            for offset in (-0.28, 0.28):
                builder.add_tube(
                    [
                        vec3(rail_radius * np.cos(angle) + side[0] * offset, 1.55, rail_radius * np.sin(angle) + side[2] * offset),
                        clamp + side * offset * 0.7,
                        center + side * offset * 0.4,
                    ],
                    0.03,
                    3,
                    part=Part.CARGO,
                    scalar=scalar + 0.08,
                )

            # Pod body: a short capsule built from rings and longitudinal ribs.
            body_rings = detail.count(4, 2)
            body_points = detail.count(9, 5)
            rings: list[list[int]] = []
            for ring_index in range(body_rings):
                u = ring_index / max(1, body_rings - 1)
                radius = 0.28 * np.sin(np.pi * (0.18 + 0.64 * u)) + 0.12
                y = center[1] + 0.35 * (u - 0.5)
                ring = []
                for point_index in range(body_points):
                    a = TAU * point_index / body_points
                    point = center + side * (radius * np.cos(a)) + forward * 0.45 * (u - 0.5)
                    point = point + vec3(0.0, y - center[1], 0.0) + vec3(0.0, radius * np.sin(a) * 0.35, 0.0)
                    ring.append(builder.add_point(point, part=Part.CARGO, scalar=scalar + 0.04 * u))
                builder.add_ring_ids(ring)
                rings.append(ring)
            for first, second in zip(rings, rings[1:]):
                builder.bridge(first, second)

            # Pod end caps and hazard stripe bands.
            builder.add_fan(rings[0], center=rings_center(builder, rings[0]), part=Part.CARGO, scalar=scalar)
            builder.add_fan(rings[-1], center=rings_center(builder, rings[-1]), part=Part.CARGO, scalar=scalar + 0.12)


def rings_center(builder: MeshBuilder, ring: list[int]) -> Vec3:
    # MeshBuilder intentionally offers no random lookup; derive the centre from
    # the ring's public frozen points through a small debug-friendly accessor.
    return np.mean([builder.point_at(index) for index in ring], axis=0)
