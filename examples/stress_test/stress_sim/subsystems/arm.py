"""Articulated capture arm with joint rings and gripper jaws."""

from __future__ import annotations

import numpy as np

from ..mathutils import normalize, vec3
from ..mesh import MeshBuilder
from ..parts import Part
from ..thermal import stress_scalar
from .base import BuildContext


class DockingArmSubsystem:
    """Three-link arm; geometry is generated from forward kinematics."""

    name = "docking_arm"

    def build(self, builder: MeshBuilder, context: BuildContext) -> None:
        detail = context.detail
        points = context.arm.points(context.time)
        scalar = stress_scalar(0.55 + 0.12 * np.sin(context.time * 1.3), reference=1.0)

        # Primary links are tapered tubes.
        for index in range(len(points) - 2):
            segment = points[index + 1] - points[index]
            samples = max(2, detail.count(6, 3))
            path = [
                points[index] + segment * (sample / (samples - 1))
                for sample in range(samples)
            ]
            radius = 0.13 if index == 0 else (0.105 if index == 1 else 0.075)
            builder.add_tube(
                path,
                radius,
                detail.count(7, 4),
                part=Part.DOCKING_ARM,
                scalar=scalar,
                cap_start=True,
                cap_end=True,
            )
            # Joint bearings at the far end of each link.
            builder.add_ring(
                points[index + 1],
                radius * 2.0,
                detail.count(10, 6),
                part=Part.DOCKING_ARM,
                scalar=scalar + 0.08,
                axis=segment,
            )

        # Shoulder housing bolted into the spine.
        builder.add_ring(
            points[0],
            0.32,
            detail.count(12, 6),
            part=Part.DOCKING_ARM,
            scalar=scalar,
            axis=(0.0, 1.0, 0.0),
        )
        builder.add_ring(
            points[0] + vec3(0.0, -0.12, 0.0),
            0.22,
            detail.count(10, 5),
            part=Part.DOCKING_ARM,
            scalar=scalar,
            axis=(0.0, 1.0, 0.0),
        )

        # End effector: hub, capture ring, and two gripper jaws.
        tip = points[-2]
        gripper = points[-1]
        builder.add_ring(
            tip,
            0.22,
            detail.count(10, 6),
            part=Part.DOCKING_ARM,
            scalar=scalar + 0.1,
            axis=normalize(gripper - tip),
        )
        capture = builder.add_ring(
            gripper,
            0.18,
            detail.count(10, 6),
            part=Part.DOCKING_ARM,
            scalar=scalar + 0.17,
            axis=normalize(gripper - tip),
        )
        builder.add_ring_ids(capture)
        for side in (-1.0, 1.0):
            jaw_center = gripper + normalize(gripper - tip) * 0.08 + vec3(side * 0.16, 0.0, 0.0)
            builder.add_box(
                jaw_center,
                vec3(0.10, 0.05, 0.18),
                part=Part.DOCKING_ARM,
                scalar=scalar + 0.2,
            )

        # A small wrist camera/light ring.
        camera = gripper + normalize(gripper - tip) * 0.15
        camera_ring = builder.add_ring(
            camera,
            0.075,
            detail.count(6, 4),
            part=Part.DOCKING_ARM,
            scalar=scalar + 0.25,
            axis=normalize(gripper - tip),
        )
        builder.add_ring_ids(camera_ring)
