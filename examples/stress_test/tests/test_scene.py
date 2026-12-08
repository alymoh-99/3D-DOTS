from __future__ import annotations

import numpy as np

from stress_sim.adapter import build_model, validate_geometry
from stress_sim.config import SceneConfig
from stress_sim.parts import PART_NAMES
from stress_sim.scene import StationScene


def test_scene_contains_all_parts_and_valid_indices() -> None:
    scene = StationScene(SceneConfig(frame_count=2, quality="high"))
    geometry = scene.generate(resolution=1.0, t=0.0, quality="high")
    mesh = geometry.mesh
    assert mesh.point_count > 1000
    assert mesh.edge_count > 2000
    assert mesh.part_count == len(PART_NAMES)
    assert set(np.unique(mesh.part_ids).tolist()) == set(range(len(PART_NAMES)))
    assert int(mesh.edges.min()) >= 0
    assert int(mesh.edges.max()) < mesh.point_count
    assert not np.any(mesh.edges[:, 0] == mesh.edges[:, 1])
    assert np.isfinite(mesh.points).all()
    assert np.isfinite(mesh.scalars).all()
    assert np.all((mesh.scalars >= 0) & (mesh.scalars <= 1))


def test_scene_animation_moves_geometry_but_preserves_topology() -> None:
    scene = StationScene(SceneConfig(frame_count=30, quality="high"))
    first = scene.generate(1.0, 0.0, quality="high")
    second = scene.generate(1.0, 1.2, quality="high")
    assert np.array_equal(first.mesh.edges, second.mesh.edges)
    assert not np.allclose(first.mesh.points, second.mesh.points)
    assert first.orbital.altitude_km != second.orbital.altitude_km
    assert first.thermal.peak_temperature != second.thermal.peak_temperature


def test_resolution_and_quality_scale_monotonically() -> None:
    scene = StationScene(SceneConfig(frame_count=2, quality="high"))
    low = scene.generate(0.55, 0.0, quality="medium")
    normal = scene.generate(1.0, 0.0, quality="high")
    high = scene.generate(2.0, 0.0, quality="high")
    assert low.stats.points < normal.stats.points < high.stats.points
    assert low.stats.edges < normal.stats.edges < high.stats.edges
    assert high.stats.parts == len(PART_NAMES)


def test_static_mode_disables_time_changes() -> None:
    scene = StationScene(SceneConfig(frame_count=2, quality="high", animate=False))
    first = scene.generate(1.0, 0.0)
    second = scene.generate(1.0, 5.0)
    assert np.allclose(first.mesh.points, second.mesh.points)
    assert first.time == second.time == 0.0


def test_validate_geometry_report() -> None:
    report = validate_geometry(StationScene(SceneConfig(frame_count=2)))
    assert report["issues"] == []
    assert report["low"]["points"] < report["mid"]["points"] < report["high"]["points"]
    assert len(report["parts"]) == len(PART_NAMES)


def test_model_adapter_dtypes_and_payload() -> None:
    stress = build_model(SceneConfig(frame_count=2, quality="high"), quality="high")
    assert stress.frame_count == 2
    assert stress.point_count > 1000
    assert stress.edge_count > 2000
    assert stress.part_count == len(PART_NAMES)
    assert stress.model.quality == "high"
    payload = stress.model.to_payload(include_all_levels=False)
    assert payload["partCount"] == len(PART_NAMES)
    assert payload["densityOptions"] == [1.0, 2.0, 4.0]
    frame = payload["levels"][0]["frames"][0]
    assert frame["pointCount"] == stress.point_count
    assert "parts" in frame
    assert len(payload["partColors"]) == len(PART_NAMES)
    assert stress.model.evaluate(2.0, 0.5).point_count > stress.point_count


def test_part_count_is_not_hardcoded_in_library_usage() -> None:
    # The station defines 11 parts, but the adapter must accept whatever the
    # callback returns; this guards against accidentally hardcoding six.
    assert len(PART_NAMES) == 11
    assert len(set(PART_NAMES)) == 11
    report = validate_geometry(StationScene(SceneConfig(frame_count=1, quality="high")))
    assert len(report["parts"]) == len(PART_NAMES)
