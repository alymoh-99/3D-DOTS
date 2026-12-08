"""Stable part ids shared by every subsystem.

Ten distinct parts exercise the 3D DOTS part-color panel and seam blending
without assuming any fixed count inside the library itself.
"""

from __future__ import annotations

from enum import IntEnum


class Part(IntEnum):
    CORE = 0
    HABITAT = 1
    SOLAR_LEFT = 2
    SOLAR_RIGHT = 3
    RADIATOR_LEFT = 4
    RADIATOR_RIGHT = 5
    DOCKING_ARM = 6
    ENGINES = 7
    SENSOR_MAST = 8
    CARGO = 9
    SHIELD = 10


PART_NAMES: tuple[str, ...] = tuple(part.name.title().replace("_", " ") for part in Part)

PART_DESCRIPTIONS: dict[Part, str] = {
    Part.CORE: "central spine, collars, and utility truss",
    Part.HABITAT: "rotating torus, spokes, and window bands",
    Part.SOLAR_LEFT: "port solar boom and photovoltaic wings",
    Part.SOLAR_RIGHT: "starboard solar boom and photovoltaic wings",
    Part.RADIATOR_LEFT: "port heat-rejection panels and coolant loops",
    Part.RADIATOR_RIGHT: "starboard heat-rejection panels and coolant loops",
    Part.DOCKING_ARM: "three-link articulated capture arm",
    Part.ENGINES: "gimballed engine cluster and exhaust plumes",
    Part.SENSOR_MAST: "mast, dish, and phased-array vanes",
    Part.CARGO: "carousel pods and rail clamps",
    Part.SHIELD: "deployable debris shield with modal ripple",
}

PART_COLORS: tuple[str, ...] = (
    "#d7dde7",  # core: structural silver
    "#5eead4",  # habitat: cyan
    "#60a5fa",  # port solar: blue
    "#38bdf8",  # starboard solar: lighter blue
    "#fb923c",  # port radiator: orange
    "#f97316",  # starboard radiator: deep orange
    "#c084fc",  # arm: violet
    "#f43f5e",  # engines: red
    "#facc15",  # sensor: yellow
    "#34d399",  # cargo: green
    "#e879f9",  # shield: magenta
)

PART_MATERIALS: dict[Part, str] = {
    Part.CORE: "titanium / utility",
    Part.HABITAT: "pressurised habitat",
    Part.SOLAR_LEFT: "photovoltaic",
    Part.SOLAR_RIGHT: "photovoltaic",
    Part.RADIATOR_LEFT: "coolant radiator",
    Part.RADIATOR_RIGHT: "coolant radiator",
    Part.DOCKING_ARM: "articulated servicer",
    Part.ENGINES: "propulsion / high heat",
    Part.SENSOR_MAST: "sensor suite",
    Part.CARGO: "cargo carrier",
    Part.SHIELD: "deployable shield",
}


def part_names() -> tuple[str, ...]:
    return tuple(part.name for part in Part)


def describe_parts() -> list[dict[str, str | int]]:
    return [
        {
            "id": int(part),
            "name": part.name,
            "label": PART_NAMES[int(part)],
            "material": PART_MATERIALS[part],
            "description": PART_DESCRIPTIONS[part],
        }
        for part in Part
    ]
