"""Stress matrix and lightweight model benchmark for 3D DOTS."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Iterable

from .adapter import build_model
from .config import Budget, SceneConfig, resolve_quality
from .scene import StationScene


@dataclass(frozen=True, slots=True)
class BenchmarkRow:
    quality: str
    resolution: float
    points: int
    edges: int
    parts: int
    build_ms: float
    estimated_kib: float
    triangles: int
    quads: int

    def as_dict(self) -> dict[str, int | float | str]:
        return {
            "quality": self.quality,
            "resolution": self.resolution,
            "points": self.points,
            "edges": self.edges,
            "parts": self.parts,
            "build_ms": round(self.build_ms, 2),
            "estimated_kib": round(self.estimated_kib, 1),
            "triangles": self.triangles,
            "quads": self.quads,
        }


@dataclass(frozen=True, slots=True)
class ModelBenchmark:
    frames: int
    base_points: int
    base_edges: int
    parts: int
    quality: str
    base_estimated_mib: float
    model_seconds: float
    warnings: tuple[str, ...]

    def as_dict(self) -> dict[str, int | float | str | list[str]]:
        return {
            "frames": self.frames,
            "base_points": self.base_points,
            "base_edges": self.base_edges,
            "parts": self.parts,
            "quality": self.quality,
            "base_estimated_mib": round(self.base_estimated_mib, 2),
            "model_seconds": round(self.model_seconds, 3),
            "warnings": list(self.warnings),
        }


def measure_scene(
    scene: StationScene,
    *,
    resolution: float,
    quality: str,
    t: float = 0.0,
) -> BenchmarkRow:
    start = time.perf_counter()
    geometry = scene.generate(resolution=resolution, t=t, quality=quality)
    elapsed = (time.perf_counter() - start) * 1000.0
    stats = geometry.stats
    return BenchmarkRow(
        quality=quality,
        resolution=resolution,
        points=stats.points,
        edges=stats.edges,
        parts=stats.parts,
        build_ms=elapsed,
        estimated_kib=stats.estimated_bytes / 1024.0,
        triangles=stats.triangles,
        quads=stats.quads,
    )


def benchmark_matrix(
    *,
    resolutions: Iterable[float] = (0.5, 1.0, 2.0, 4.0),
    qualities: Iterable[str] = ("medium", "high"),
    frames: int = 1,
) -> list[BenchmarkRow]:
    """Generate a matrix of quality/resolution rows without building a model."""

    scene = StationScene(SceneConfig(frame_count=max(1, frames), quality="high"))
    rows: list[BenchmarkRow] = []
    for quality in qualities:
        resolved = resolve_quality(quality)
        for resolution in resolutions:
            rows.append(measure_scene(scene, resolution=float(resolution), quality=resolved))
    return rows


def benchmark_model(
    config: SceneConfig | None = None,
    *,
    quality: str | None = None,
) -> ModelBenchmark:
    """Build a full ``ConnectedModel`` and report base-frame memory/time."""

    cfg = config or SceneConfig(frame_count=12, quality=quality or "high")
    if quality is not None:
        cfg = cfg.with_quality(quality)
    start = time.perf_counter()
    stress = build_model(cfg, quality=cfg.quality)
    elapsed = time.perf_counter() - start
    geometry = stress.scene.generate(
        resolution=1.0,
        t=0.0,
        quality=stress.model.quality,
    )
    base_bytes = geometry.stats.estimated_bytes * stress.frame_count
    return ModelBenchmark(
        frames=stress.frame_count,
        base_points=stress.point_count,
        base_edges=stress.edge_count,
        parts=stress.part_count,
        quality=stress.model.quality,
        base_estimated_mib=base_bytes / (1024.0 * 1024.0),
        model_seconds=elapsed,
        warnings=stress.model.warnings,
    )


def format_table(rows: list[BenchmarkRow]) -> str:
    header = (
        f"{'quality':<8} {'res':>5} {'points':>9} {'edges':>9} {'parts':>5} "
        f"{'build ms':>9} {'KiB':>9} {'tris':>8} {'quads':>8}"
    )
    lines = [header, "-" * len(header)]
    for row in rows:
        lines.append(
            f"{row.quality:<8} {row.resolution:>5.2f} {row.points:>9,} "
            f"{row.edges:>9,} {row.parts:>5} {row.build_ms:>9.1f} "
            f"{row.estimated_kib:>9.1f} {row.triangles:>8,} {row.quads:>8,}"
        )
    return "\n".join(lines)


def check_budget(
    rows: list[BenchmarkRow],
    budget: Budget | None = None,
) -> list[str]:
    budget = budget or Budget()
    issues: list[str] = []
    for row in rows:
        if row.points > budget.max_points:
            issues.append(f"{row.quality}/{row.resolution}x: {row.points} points")
        if row.edges > budget.max_edges:
            issues.append(f"{row.quality}/{row.resolution}x: {row.edges} edges")
        if row.build_ms > budget.max_build_ms:
            issues.append(f"{row.quality}/{row.resolution}x: {row.build_ms:.1f} ms")
    return issues


def quality_ratio(rows: list[BenchmarkRow], resolution: float = 4.0) -> float:
    """Return high/medium point ratio at a given resolution."""

    by_quality = {
        row.quality: row.points for row in rows if abs(row.resolution - resolution) < 1e-9
    }
    if "medium" not in by_quality or "high" not in by_quality:
        return float("nan")
    return by_quality["high"] / max(1, by_quality["medium"])



