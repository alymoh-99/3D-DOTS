"""Station subsystems, each responsible for one or more structural parts."""

from __future__ import annotations

from .cargo import CargoSubsystem
from .core import CoreSubsystem
from .engines import EngineSubsystem
from .habitat import HabitatSubsystem
from .radiators import RadiatorSubsystem
from .sensor import SensorSubsystem
from .shield import ShieldSubsystem
from .solar import SolarSubsystem

__all__ = [
    "CargoSubsystem",
    "CoreSubsystem",
    "EngineSubsystem",
    "HabitatSubsystem",
    "RadiatorSubsystem",
    "SensorSubsystem",
    "ShieldSubsystem",
    "SolarSubsystem",
]
