"""Lumped thermal model and heat/stress scalar fields.

The viewer accepts a per-vertex ``scalars`` array.  This module maps physical
temperatures and loads into a normalized [0, 1] heat/stress range so the part
palette remains readable under any quality profile.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from .mathutils import clamp, saturate, smoothstep
from .orbital import OrbitalState


@dataclass(frozen=True, slots=True)
class ThermalNode:
    """One thermal lump: area, absorptivity, emissivity, and capacity."""

    name: str
    area_m2: float
    absorptivity: float
    emissivity: float
    capacity: float
    base_temperature: float = 293.15
    engine_heating: float = 0.0
    radiator_efficiency: float = 0.0


@dataclass(frozen=True, slots=True)
class ThermalState:
    temperatures: Mapping[str, float]
    heat_loads: Mapping[str, float]
    radiator_flux: Mapping[str, float]
    peak_temperature: float
    average_temperature: float


DEFAULT_NODES: tuple[ThermalNode, ...] = (
    ThermalNode("habitat", 95.0, 0.22, 0.86, 40_000.0, 295.0),
    ThermalNode("core", 48.0, 0.18, 0.82, 18_000.0, 288.0),
    ThermalNode("solar_port", 20.0, 0.92, 0.55, 4_000.0, 310.0),
    ThermalNode("solar_starboard", 20.0, 0.92, 0.55, 4_000.0, 310.0),
    ThermalNode("radiator_port", 16.0, 0.06, 0.94, 3_000.0, 315.0, radiator_efficiency=0.86),
    ThermalNode("radiator_starboard", 16.0, 0.06, 0.94, 3_000.0, 315.0, radiator_efficiency=0.86),
    ThermalNode("engine", 8.0, 0.12, 0.90, 6_000.0, 520.0, engine_heating=0.78),
    ThermalNode("shield", 30.0, 0.10, 0.91, 8_000.0, 276.0, radiator_efficiency=0.28),
)


class ThermalModel:
    """Evaluate a quasi-steady thermal state at time ``t``."""

    def __init__(self, nodes: tuple[ThermalNode, ...] | None = None) -> None:
        self.nodes = nodes or DEFAULT_NODES
        self._by_name = {node.name: node for node in self.nodes}

    def sample(self, t: float, state: OrbitalState) -> ThermalState:
        temperatures: dict[str, float] = {}
        heat_loads: dict[str, float] = {}
        radiator_flux: dict[str, float] = {}
        for index, node in enumerate(self.nodes):
            solar = state.solar_flux * node.absorptivity * node.area_m2 / max(node.capacity, 1.0)
            engine = node.engine_heating * (700.0 + 180.0 * np.sin(t * 1.9 + index))
            cooling = node.radiator_efficiency * (node.base_temperature - 260.0) * 0.12
            transient = 7.0 * np.sin(t * 0.18 + index * 0.73) + 2.5 * np.cos(t * 0.47 - index)
            temperature = node.base_temperature + solar * 10.0 + engine + transient - cooling
            temperatures[node.name] = float(temperature)
            heat_loads[node.name] = float(solar + engine + transient)
            radiator_flux[node.name] = float(cooling)
        values = np.fromiter(temperatures.values(), dtype=np.float64)
        return ThermalState(
            temperatures=temperatures,
            heat_loads=heat_loads,
            radiator_flux=radiator_flux,
            peak_temperature=float(values.max()),
            average_temperature=float(values.mean()),
        )

    def temperature(self, node: str, t: float, state: OrbitalState) -> float:
        return self.sample(t, state).temperatures[node]

    def normalized(self, temperature: float, *, cold: float = 250.0, hot: float = 560.0) -> float:
        return saturate((float(temperature) - cold) / max(1.0, hot - cold))


@dataclass(slots=True)
class ThermalBudget:
    """Accumulate per-part heat-load stats for the benchmark/overlay."""

    values: dict[str, list[float]] = field(default_factory=dict)

    def add(self, key: str, value: float) -> None:
        self.values.setdefault(key, []).append(float(value))

    def summary(self) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}
        for key, samples in self.values.items():
            if not samples:
                continue
            arr = np.asarray(samples, dtype=np.float64)
            result[key] = {
                "min": float(arr.min()),
                "max": float(arr.max()),
                "mean": float(arr.mean()),
            }
        return result


def heat_scalar(
    temperature: float,
    *,
    cold: float = 250.0,
    hot: float = 560.0,
    floor: float = 0.05,
    ceiling: float = 1.0,
) -> float:
    return clamp(
        floor + (ceiling - floor) * smoothstep(cold, hot, temperature),
        floor,
        ceiling,
    )


def stress_scalar(
    load: float,
    *,
    reference: float = 1.0,
    floor: float = 0.03,
    ceiling: float = 1.0,
) -> float:
    magnitude = abs(float(load)) / max(reference, 1e-9)
    return clamp(floor + ceiling * (1.0 - np.exp(-magnitude)), floor, ceiling)
