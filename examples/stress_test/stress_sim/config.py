"""Configuration and quality/resolution detail helpers.

Every subsystem asks :class:`Detail` for a count (rings, blades, rivets, ...).
That keeps the density policy in one place and makes ``high``/``max`` a
single multiplier rather than a pile of conditionals spread through geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

DEFAULT_FRAMES = 90
DEFAULT_FPS = 30.0

# ``high`` is the full-resolution everyday profile.  ``max`` asks every
# subsystem for 35% more segments so the viewer's solid-fill pass has real
# geometry to tessellate into a dense, gap-free form.
QUALITY_SCALES: Mapping[str, float] = {"high": 1.0, "max": 1.35}
QUALITY_CHOICES: tuple[str, ...] = ("high", "max")
DEFAULT_QUALITY = "high"

# Scene units are metres.  The station is deliberately around 25 m across so
# depth-camera fitting and line-width decisions stay in a predictable range.
STATION_RADIUS = 12.0
CORE_RADIUS = 0.62
HABITAT_MAJOR_RADIUS = 4.4
HABITAT_TUBE_RADIUS = 0.58


def resolve_quality(quality: str | None) -> str:
    """Normalize a quality name, defaulting to ``high``."""

    value = (quality or DEFAULT_QUALITY).strip().lower()
    if value not in QUALITY_SCALES:
        if value == "medium":
            raise ValueError(
                "quality 'medium' was replaced by 'high' and 'max'; use "
                "'high' or 'max'"
            )
        raise ValueError(
            f"quality must be one of {tuple(QUALITY_SCALES)}, got {quality!r}"
        )
    return value


@dataclass(frozen=True, slots=True)
class Detail:
    """Resolution/quality-aware segment counts.

    ``base`` is the standard-detail count at ``resolution=1`` and
    ``quality=high``.  Counts never fall below ``minimum`` so tiny remote
    decimation still produces a readable wireframe.
    """

    resolution: float
    quality: str = "high"

    def __post_init__(self) -> None:
        if self.resolution <= 0:
            raise ValueError("resolution must be positive")
        object.__setattr__(self, "quality", resolve_quality(self.quality))

    @property
    def scale(self) -> float:
        return float(self.resolution) * QUALITY_SCALES[self.quality]

    def count(self, base: int, minimum: int = 2, *, exponent: float = 1.0) -> int:
        if base < 1:
            raise ValueError("base count must be positive")
        if minimum < 1:
            raise ValueError("minimum count must be positive")
        value = base * self.scale**exponent
        return max(minimum, int(round(value)))

    def even(self, base: int, minimum: int = 2) -> int:
        """Return an even count (useful for rings with paired segments)."""

        value = self.count(base, minimum)
        return value if value % 2 == 0 else value + 1

    def sample(self, count: int) -> range:
        return range(max(1, int(count)))


@dataclass(frozen=True, slots=True)
class SceneConfig:
    """Tunable parameters for the stress-test station."""

    frame_count: int = DEFAULT_FRAMES
    fps: float = DEFAULT_FPS
    quality: str = "high"
    resolution: float = 1.0
    seed: int = 20261208
    animate: bool = True
    include_connectors: bool = True
    include_micro_details: bool = True

    def __post_init__(self) -> None:
        if self.frame_count < 1:
            raise ValueError("frame_count must be at least 1")
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        if self.resolution <= 0:
            raise ValueError("resolution must be positive")
        object.__setattr__(self, "quality", resolve_quality(self.quality))

    @property
    def detail(self) -> Detail:
        return Detail(self.resolution, self.quality)

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps

    def frame_time(self, index: int) -> float:
        if not 0 <= index < self.frame_count:
            raise IndexError("frame index outside scene")
        return index / self.fps

    def with_resolution(self, resolution: float) -> SceneConfig:
        return SceneConfig(
            frame_count=self.frame_count,
            fps=self.fps,
            quality=self.quality,
            resolution=resolution,
            seed=self.seed,
            animate=self.animate,
            include_connectors=self.include_connectors,
            include_micro_details=self.include_micro_details,
        )

    def with_quality(self, quality: str) -> SceneConfig:
        return SceneConfig(
            frame_count=self.frame_count,
            fps=self.fps,
            quality=resolve_quality(quality),
            resolution=self.resolution,
            seed=self.seed,
            animate=self.animate,
            include_connectors=self.include_connectors,
            include_micro_details=self.include_micro_details,
        )


@dataclass(frozen=True, slots=True)
class SceneStats:
    """Counts and budgets captured after a geometry build."""

    points: int
    edges: int
    parts: int
    triangles: int = 0
    quads: int = 0
    build_ms: float = 0.0
    estimated_bytes: int = 0

    def as_dict(self) -> dict[str, int | float]:
        return {
            "points": self.points,
            "edges": self.edges,
            "parts": self.parts,
            "triangles": self.triangles,
            "quads": self.quads,
            "build_ms": round(self.build_ms, 3),
            "estimated_bytes": self.estimated_bytes,
        }


@dataclass(frozen=True, slots=True)
class Budget:
    """Safety limits used by the stress harness/benchmark.

    The ceilings match what the viewer itself allows for the ``max`` profile
    (600k points / 1.2M edges), so a benchmark row only reports an issue when
    the *generator* has outgrown the renderer's own allowance.
    """

    max_points: int = 600_000
    max_edges: int = 1_200_000
    max_build_ms: float = 12_000.0

    def check(self, stats: SceneStats) -> list[str]:
        issues: list[str] = []
        if stats.points > self.max_points:
            issues.append(f"points {stats.points} exceed {self.max_points}")
        if stats.edges > self.max_edges:
            issues.append(f"edges {stats.edges} exceed {self.max_edges}")
        if stats.build_ms > self.max_build_ms:
            issues.append(f"build {stats.build_ms:.1f} ms exceeds {self.max_build_ms:.1f} ms")
        return issues
