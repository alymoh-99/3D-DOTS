"""Station scene orchestration and per-frame geometry assembly."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from .config import QUALITY_SCALES, SceneConfig, SceneStats
from .dynamics import (
    ArticulatedArm,
    CargoCarousel,
    EnginePulse,
    HabitatRotation,
    MembraneSolver,
    ModalRipple,
)
from .mesh import MeshBuilder, MeshData
from .orbital import OrbitalPropagator, OrbitalState
from .parts import PART_NAMES
from .subsystems.arm import DockingArmSubsystem
from .subsystems.base import BuildContext
from .subsystems.cargo import CargoSubsystem
from .subsystems.connectors import ConnectorSubsystem
from .subsystems.core import CoreSubsystem
from .subsystems.engines import EngineSubsystem
from .subsystems.habitat import HabitatSubsystem
from .subsystems.radiators import RadiatorSubsystem
from .subsystems.sensor import SensorSubsystem
from .subsystems.shield import ShieldSubsystem
from .subsystems.solar import SolarSubsystem
from .thermal import ThermalModel, ThermalState


@dataclass(frozen=True, slots=True)
class SceneGeometry:
    """A complete wireframe and the physical state that produced it."""

    mesh: MeshData
    config: SceneConfig
    time: float
    orbital: OrbitalState
    thermal: ThermalState
    stats: SceneStats
    part_counts: dict[int, int]
    metadata: dict[str, Any]

    def as_callback_dict(self) -> dict[str, np.ndarray]:
        return self.mesh.as_callback_dict()

    def summary(self) -> dict[str, Any]:
        return {
            "time": round(self.time, 5),
            "points": self.mesh.point_count,
            "edges": self.mesh.edge_count,
            "parts": self.mesh.part_count,
            "quality": self.config.quality,
            "resolution": self.config.resolution,
            "altitude_km": round(self.orbital.altitude_km, 3),
            "eclipse": round(self.orbital.eclipse, 3),
            "peak_temperature": round(self.thermal.peak_temperature, 2),
            "build_ms": round(self.stats.build_ms, 3),
            "part_counts": {PART_NAMES[part]: count for part, count in self.part_counts.items()},
        }


class StationScene:
    """The full multi-subsystem stress-test scene."""

    def __init__(self, config: SceneConfig | None = None) -> None:
        self.config = config or SceneConfig()
        self.propagator = OrbitalPropagator()
        self.thermal_model = ThermalModel()
        self.arm = ArticulatedArm()
        self.membrane = MembraneSolver()
        self.ripple = ModalRipple()
        self.engines = EnginePulse()
        self.cargo = CargoCarousel()
        self.habitat = HabitatRotation()
        self.subsystems = (
            CoreSubsystem(),
            HabitatSubsystem(),
            SolarSubsystem(-1),
            SolarSubsystem(1),
            RadiatorSubsystem(-1),
            RadiatorSubsystem(1),
            DockingArmSubsystem(),
            CargoSubsystem(),
            EngineSubsystem(),
            SensorSubsystem(),
            ShieldSubsystem(),
            ConnectorSubsystem(),
        )

    def state(self, t: float) -> tuple[OrbitalState, ThermalState]:
        orbital = self.propagator.sample(t)
        thermal = self.thermal_model.sample(t, orbital)
        return orbital, thermal

    def generate(
        self,
        resolution: float | None = None,
        t: float = 0.0,
        *,
        quality: str | None = None,
    ) -> SceneGeometry:
        """Build a frame.

        ``threeddots`` already scales callback resolution by the selected
        quality, so the callback path omits ``quality``.  Direct benchmark
        calls pass it explicitly.
        """

        start = time.perf_counter()
        base_resolution = float(
            resolution if resolution is not None else self.config.resolution
        )
        if quality is not None:
            effective = base_resolution * QUALITY_SCALES[quality]
        else:
            # ConnectedModel.from_callback already applied the quality scale.
            effective = base_resolution
        render_config = self.config.with_resolution(effective)
        # Counts are always derived at full quality after the quality multiplier
        # has been folded into ``effective``; this avoids double-scaling.
        detail = render_config.with_quality("high").detail
        simulation_time = float(t) if self.config.animate else 0.0
        orbital, thermal = self.state(simulation_time)
        context = BuildContext(
            config=render_config,
            detail=detail,
            time=simulation_time,
            orbital=orbital,
            thermal=thermal,
            arm=self.arm,
            membrane=self.membrane,
            ripple=self.ripple,
            engines=self.engines,
            cargo=self.cargo,
            habitat=self.habitat,
        )
        builder = MeshBuilder()
        for subsystem in self.subsystems:
            subsystem.build(builder, context)
        mesh = builder.finish()
        build_ms = (time.perf_counter() - start) * 1000.0
        part_counts = builder.part_counts()
        stats = SceneStats(
            points=mesh.point_count,
            edges=mesh.edge_count,
            parts=mesh.part_count,
            triangles=builder.triangle_count,
            quads=builder.quad_count,
            build_ms=build_ms,
            estimated_bytes=mesh.estimated_bytes,
        )
        metadata = {
            "subsystems": [subsystem.name for subsystem in self.subsystems],
            "part_names": list(PART_NAMES),
            "orbital": {
                "altitude_km": orbital.altitude_km,
                "velocity_kms": orbital.velocity_kms,
                "solar_flux": orbital.solar_flux,
                "eclipse": orbital.eclipse,
            },
            "thermal": {
                "peak": thermal.peak_temperature,
                "average": thermal.average_temperature,
            },
        }
        return SceneGeometry(
            mesh=mesh,
            config=context.config,
            time=simulation_time,
            orbital=orbital,
            thermal=thermal,
            stats=stats,
            part_counts=part_counts,
            metadata=metadata,
        )

    def model_fn(self, resolution: float, t: float) -> dict[str, np.ndarray]:
        """Callback compatible with ``ConnectedModel.from_callback``."""

        return self.generate(resolution=resolution, t=t).as_callback_dict()

    def frame_times(self) -> list[float]:
        return [self.config.frame_time(index) for index in range(self.config.frame_count)]

    def part_names(self) -> list[str]:
        return list(PART_NAMES)

    def validate(self, resolution: float = 1.0, t: float = 0.0) -> list[str]:
        geometry = self.generate(resolution=resolution, t=t)
        mesh = geometry.mesh
        issues: list[str] = []
        if mesh.point_count == 0:
            issues.append("scene has no points")
        if mesh.edge_count == 0:
            issues.append("scene has no edges")
        if len(mesh.edges) and int(mesh.edges.max()) >= mesh.point_count:
            issues.append("edge index outside point range")
        if len(mesh.edges) and np.any(mesh.edges[:, 0] == mesh.edges[:, 1]):
            issues.append("self-loop edges present")
        if not np.isfinite(mesh.points).all():
            issues.append("non-finite point coordinates")
        if not np.isfinite(mesh.scalars).all():
            issues.append("non-finite scalar values")
        if mesh.part_count != len(PART_NAMES):
            issues.append(f"expected {len(PART_NAMES)} parts, got {mesh.part_count}")
        return issues
