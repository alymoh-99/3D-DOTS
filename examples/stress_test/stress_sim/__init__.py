"""Orbital Assembly stress-test scene for the :mod:`threeddots` library.

The package is intentionally not imported by ``threeddots`` itself.  It lives
under ``examples/stress_test`` so it adds no weight to the installable wheel.
"""

from __future__ import annotations

from .adapter import StressModel, build_model, build_geometry
from .config import (
    DEFAULT_FPS,
    DEFAULT_FRAMES,
    QUALITY_SCALES,
    SceneConfig,
    resolve_quality,
)
from .parts import PART_DESCRIPTIONS, PART_NAMES, Part
from .scene import StationScene, SceneGeometry

__all__ = [
    "DEFAULT_FPS",
    "DEFAULT_FRAMES",
    "QUALITY_SCALES",
    "PART_DESCRIPTIONS",
    "PART_NAMES",
    "Part",
    "SceneConfig",
    "SceneGeometry",
    "StationScene",
    "StressModel",
    "build_geometry",
    "build_model",
    "resolve_quality",
]
