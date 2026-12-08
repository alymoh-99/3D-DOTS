"""Adapter between the simulation and the ``threeddots`` library."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from threeddots import ConnectedModel

from .config import SceneConfig
from .parts import PART_COLORS, PART_NAMES, Part
from .scene import SceneGeometry, StationScene


@dataclass(frozen=True, slots=True)
class StressModel:
    """A library model plus the scene that generated it."""

    model: ConnectedModel
    scene: StationScene
    config: SceneConfig

    @property
    def frame_count(self) -> int:
        return self.model.frame_count

    @property
    def point_count(self) -> int:
        return self.model.point_count

    @property
    def edge_count(self) -> int:
        return self.model.edge_count

    @property
    def part_count(self) -> int:
        return self.model.part_count

    def summary(self) -> dict[str, Any]:
        return {
            "frames": self.frame_count,
            "points": self.point_count,
            "edges": self.edge_count,
            "parts": self.part_count,
            "quality": self.model.quality,
            "density_options": list(self.model.density_options),
            "part_names": list(PART_NAMES),
            "warnings": list(self.model.warnings),
        }

    def export(self, path: str | None = None, **kwargs: Any) -> Any:
        return self.model.export(path, **kwargs)

    def show(self, **kwargs: Any) -> Any:
        return self.model.show(**kwargs)


def build_geometry(
    scene: StationScene,
    resolution: float = 1.0,
    t: float = 0.0,
    *,
    quality: str | None = None,
) -> SceneGeometry:
    """Generate one validated frame directly from the scene."""

    return scene.generate(resolution=resolution, t=t, quality=quality)


def validate_geometry(scene: StationScene | None = None) -> dict[str, Any]:
    """Run structural assertions at 1x and return a small report."""

    scene = scene or StationScene(SceneConfig())
    issues = scene.validate(resolution=1.0, t=0.0)
    if issues:
        raise AssertionError("; ".join(issues))
    low = scene.generate(resolution=0.55, t=0.0, quality="high")
    mid = scene.generate(resolution=1.0, t=0.0, quality="high")
    high = scene.generate(resolution=2.0, t=0.0, quality="high")
    dense = scene.generate(resolution=1.0, t=0.0, quality="max")
    if not (low.mesh.point_count < mid.mesh.point_count < high.mesh.point_count):
        raise AssertionError("point counts do not scale monotonically")
    if not (low.mesh.edge_count < mid.mesh.edge_count < high.mesh.edge_count):
        raise AssertionError("edge counts do not scale monotonically")
    # `max` must out-resolve `high` at the same resolution multiplier.
    if not (mid.mesh.point_count < dense.mesh.point_count):
        raise AssertionError("max quality does not exceed high quality")
    if not (mid.mesh.edge_count < dense.mesh.edge_count):
        raise AssertionError("max quality does not densify edges")
    first = scene.generate(resolution=1.0, t=0.0)
    second = scene.generate(resolution=1.0, t=1.7)
    if not np.array_equal(first.mesh.edges, second.mesh.edges):
        raise AssertionError("animation changed edge topology")
    if np.allclose(first.mesh.points, second.mesh.points):
        raise AssertionError("animation did not move geometry")
    return {
        "issues": [],
        "low": low.summary(),
        "mid": mid.summary(),
        "high": high.summary(),
        "max": dense.summary(),
        "parts": [part.name for part in Part],
    }


def build_model(
    config: SceneConfig | None = None,
    *,
    quality: str | None = None,
) -> StressModel:
    """Build the ``threeddots`` model for the station.

    Only the base frame geometry is precomputed; the viewer's ``2x`` and ``4x``
    buttons perform client-side subdivision/surface fill.  Live mode can still
    request exact Python frames through ``/api/frame``.
    """

    cfg = config or SceneConfig()
    if quality is not None:
        cfg = cfg.with_quality(quality)
    scene = StationScene(cfg)
    model = ConnectedModel.from_callback(
        scene.model_fn,
        resolution=1.0,
        frame_count=cfg.frame_count,
        fps=cfg.fps,
        quality=cfg.quality,
        max_points=240_000,
        max_edges=480_000,
        part_colors=PART_COLORS,
        name="Orbital Assembly · stress test",
        metadata={
            "scene": "orbital_assembly",
            "subsystems": [subsystem.name for subsystem in scene.subsystems],
            "parts": [part.name for part in Part],
        },
    )
    return StressModel(model=model, scene=scene, config=cfg)
