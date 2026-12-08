"""Subsystem protocol and shared build context."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..config import Detail, SceneConfig
from ..dynamics import (
    ArticulatedArm,
    CargoCarousel,
    EnginePulse,
    HabitatRotation,
    MembraneSolver,
    ModalRipple,
)
from ..mesh import MeshBuilder
from ..orbital import OrbitalState
from ..thermal import ThermalState


@dataclass(frozen=True, slots=True)
class BuildContext:
    """Everything a subsystem needs to produce one animation frame."""

    config: SceneConfig
    detail: Detail
    time: float
    orbital: OrbitalState
    thermal: ThermalState
    arm: ArticulatedArm
    membrane: MembraneSolver
    ripple: ModalRipple
    engines: EnginePulse
    cargo: CargoCarousel
    habitat: HabitatRotation

    @property
    def temperature_peak(self) -> float:
        return self.thermal.peak_temperature

    def temperature(self, node: str) -> float:
        return self.thermal.temperatures.get(node, 293.15)

    def heat_load(self, node: str) -> float:
        return self.thermal.heat_loads.get(node, 0.0)

    def sun_alignment(self, normal: tuple[float, float, float] | None = None) -> float:
        from ..mathutils import normalize, vec3

        axis = normalize(vec3(*(normal or (1.0, 0.0, 0.0))), fallback=vec3(1.0, 0.0, 0.0))
        return float(abs(axis @ self.orbital.sun))


class Subsystem(Protocol):
    """Protocol implemented by every station subsystem."""

    name: str

    def build(self, builder: MeshBuilder, context: BuildContext) -> None:
        ...
