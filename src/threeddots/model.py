"""High-level geometry container shared by the viewer and exporters.

Models normally store only their base geometry.  ``density_options`` advertises
the multipliers offered by the UI: standalone pages derive them in JavaScript,
while the live server calls the original callback.  Passing ``densities=(...)``
precomputes extra levels in Python for programmatic use.
"""

from __future__ import annotations

import base64
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .data import (
    FloatArray,
    IntArray,
    normalize_colors,
    normalize_edges,
    normalize_points,
    scalar_colors,
)
from .edges import connect_adjacent, decimate_graph
from .subdivision import subdivide_edges_with_attributes

DEFAULT_DENSITIES: tuple[float, ...] = (1.0, 2.0, 4.0)

# ``high`` samples generators at full resolution.  ``max`` additionally asks
# the generator for 35% more geometry along every parametric axis, then the
# viewer's solid-fill pass turns the extra resolution into a dense, gap-free
# surface instead of a longer sparse wireframe.
QUALITY_SCALES: Mapping[str, float] = {"high": 1.0, "max": 1.35}
QUALITY_CHOICES: tuple[str, ...] = ("high", "max")
DEFAULT_QUALITY = "high"

# Per-profile hard budgets.  ``max`` is meant for mid-range GPUs (a 4 GB
# GTX 960 handles the 900k-edge ceiling at 60 FPS), so it gets a larger but
# still bounded ceiling than ``high``.
QUALITY_POINT_BUDGETS: Mapping[str, int] = {"high": 120_000, "max": 240_000}
QUALITY_EDGE_BUDGETS: Mapping[str, int] = {"high": 240_000, "max": 480_000}

# Distinct, dark-background-safe part colors.  None is pure black.
DEFAULT_PART_COLORS: tuple[str, ...] = (
    "#5eead4",
    "#60a5fa",
    "#f59e0b",
    "#f472b6",
    "#a78bfa",
    "#34d399",
    "#fb7185",
    "#22d3ee",
    "#facc15",
    "#818cf8",
    "#fb923c",
    "#4ade80",
)

ModelCallback = Callable[[float, float], Any]


def resolve_quality(quality: str | None = None) -> str:
    """Resolve a quality profile from an argument, environment, or default."""

    value = quality or os.environ.get("THREEDDOTS_QUALITY") or DEFAULT_QUALITY
    value = str(value).strip().lower()
    if value not in QUALITY_SCALES:
        if value == "medium":
            raise ValueError(
                "quality 'medium' was replaced by 'high' and 'max'; use "
                "'high' for the everyday profile or 'max' for dense "
                "near-solid geometry"
            )
        raise ValueError(
            f"quality must be 'high' or 'max', got {quality!r}"
        )
    return value


def quality_scale(quality: str) -> float:
    return QUALITY_SCALES[resolve_quality(quality)]


def quality_budgets(quality: str | None = None) -> tuple[int, int]:
    """Return the ``(max_points, max_edges)`` defaults for a quality profile."""

    resolved = resolve_quality(quality)
    return (
        QUALITY_POINT_BUDGETS[resolved],
        QUALITY_EDGE_BUDGETS[resolved],
    )


def _sanitize_part_color(value: str) -> str:
    """Validate a ``#rrggbb`` color and nudge near-black values upward."""

    text = str(value).strip().lower()
    if not text.startswith("#"):
        text = "#" + text
    if len(text) != 7:
        raise ValueError(f"part color must be #rrggbb, got {value!r}")
    try:
        channels = [int(text[i : i + 2], 16) for i in (1, 3, 5)]
    except ValueError as exc:
        raise ValueError(f"part color must be #rrggbb, got {value!r}") from exc
    if max(channels) < 72:
        channels = [min(255, channel + 72) for channel in channels]
    return "#" + "".join(f"{channel:02x}" for channel in channels)


def _part_palette(colors: Sequence[str] | None, count: int) -> tuple[str, ...]:
    if not colors:
        source = DEFAULT_PART_COLORS
    else:
        source = tuple(_sanitize_part_color(color) for color in colors)
    return tuple(source[i % len(source)] for i in range(max(1, count)))


@dataclass(frozen=True, slots=True)
class Frame:
    """Points, edges, and optional per-point colors for one animation frame."""

    points: FloatArray
    edges: IntArray
    colors: FloatArray | None = None
    part_ids: IntArray | None = None

    def __post_init__(self) -> None:
        pts = normalize_points(self.points)
        edges = normalize_edges(self.edges, node_count=len(pts))
        colors = normalize_colors(self.colors, node_count=len(pts))
        parts = None
        if self.part_ids is not None:
            parts = np.asarray(self.part_ids, dtype=np.int64).reshape(-1)
            if parts.shape != (len(pts),):
                raise ValueError(
                    f"part_ids must have shape ({len(pts)},), got {parts.shape}"
                )
            if len(parts) and int(parts.min()) < 0:
                raise ValueError("part_ids must be non-negative")
            parts = parts.copy()
        object.__setattr__(self, "points", pts)
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "colors", colors)
        object.__setattr__(self, "part_ids", parts)

    @property
    def point_count(self) -> int:
        return int(len(self.points))

    @property
    def edge_count(self) -> int:
        return int(len(self.edges))

    def to_payload(self, *, include_colors: bool = True) -> dict[str, Any]:
        """Encode geometry as compact little-endian base64 typed arrays.

        JSON number arrays are roughly 4-5x larger than the binary payload, and
        an animated model repeats its geometry per frame.  The browser decodes
        these strings with ``atob`` into ``Float32Array``/``Uint32Array`` and
        feeds them straight to WebGL buffers.
        """

        payload: dict[str, Any] = {
            "pointCount": self.point_count,
            "edgeCount": self.edge_count,
            "points": _encode_array(self.points, np.dtype("<f4")),
            "edges": _encode_array(self.edges, np.dtype("<u4")),
        }
        if include_colors and self.colors is not None:
            payload["colors"] = _encode_array(self.colors, np.dtype("<f4"))
        if self.part_ids is not None:
            payload["parts"] = _encode_array(self.part_ids, np.dtype("<u2"))
        return payload


@dataclass(frozen=True, slots=True)
class DensityLevel:
    """All frames at one density multiplier (``1.0`` is the base model)."""

    value: float
    frames: tuple[Frame, ...]

    def __post_init__(self) -> None:
        if not np.isfinite(self.value) or self.value <= 0:
            raise ValueError("density level must be positive and finite")
        if not self.frames:
            raise ValueError("density level must contain at least one frame")

    @property
    def frame_count(self) -> int:
        return len(self.frames)


@dataclass(frozen=True, slots=True)
class ConnectedModel:
    """A static or animated 3D DOTS model with parts and density variants."""

    levels: tuple[DensityLevel, ...]
    fps: float = 30.0
    name: str = "3D DOTS"
    t_start: float = 0.0
    resolution: float | None = None
    source: str = "arrays"
    metadata: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    density_options: tuple[float, ...] = DEFAULT_DENSITIES
    quality: str = DEFAULT_QUALITY
    part_count: int = 1
    part_colors: tuple[str, ...] = DEFAULT_PART_COLORS
    part_labels: tuple[int, ...] = ()
    max_points: int | None = None
    max_edges: int | None = None
    model_fn: ModelCallback | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not self.levels:
            raise ValueError("model must contain at least one density level")
        values = [level.value for level in self.levels]
        if len(set(values)) != len(values):
            raise ValueError("density levels must be unique")
        frame_counts = {level.frame_count for level in self.levels}
        if len(frame_counts) != 1:
            raise ValueError("every density level must have the same frame count")
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("fps must be positive and finite")
        if not np.isfinite(self.t_start):
            raise ValueError("t_start must be finite")
        object.__setattr__(self, "fps", float(self.fps))
        object.__setattr__(self, "t_start", float(self.t_start))
        object.__setattr__(
            self, "density_options", _validate_densities(self.density_options)
        )
        object.__setattr__(self, "quality", resolve_quality(self.quality))
        budget_points, budget_edges = quality_budgets(self.quality)
        resolved_points = (
            budget_points if self.max_points is None else int(self.max_points)
        )
        resolved_edges = (
            budget_edges if self.max_edges is None else int(self.max_edges)
        )
        _validate_budget(resolved_points, resolved_edges)
        object.__setattr__(self, "max_points", resolved_points)
        object.__setattr__(self, "max_edges", resolved_edges)
        if int(self.part_count) < 1:
            raise ValueError("part_count must be at least 1")
        object.__setattr__(self, "part_count", int(self.part_count))
        object.__setattr__(
            self,
            "part_colors",
            _part_palette(self.part_colors, int(self.part_count)),
        )
        object.__setattr__(self, "metadata", dict(self.metadata))
        object.__setattr__(
            self, "warnings", tuple(str(w) for w in self.warnings)
        )

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_arrays(
        cls,
        points: Any,
        edges: Any = None,
        *,
        colors: Any = None,
        scalars: Any = None,
        part_ids: Any = None,
        fps: float = 30.0,
        densities: Sequence[float] = (1.0,),
        density_options: Sequence[float] = DEFAULT_DENSITIES,
        quality: str | None = None,
        part_colors: Sequence[str] | None = None,
        max_points: int | None = None,
        max_edges: int | None = None,
        name: str = "3D DOTS",
        metadata: Mapping[str, Any] | None = None,
    ) -> ConnectedModel:
        """Build a model from static ``(N, 3)`` or animated ``(T, N, 3)`` data.

        ``edges`` may be ``(M, 2)`` (shared across frames) or ``(T, M, 2)``.
        When omitted, adjacent points are connected as a polyline.  ``colors``
        may be ``(N, 3)`` or ``(T, N, 3)``; ``scalars`` may be ``(N,)`` or
        ``(T, N)`` and is converted to colors unless ``colors`` is supplied.
        Only the base level is precomputed unless extra ``densities`` are
        requested; ``density_options`` controls the UI multiplier buttons.
        """

        frames_points = _as_point_frames(points)
        frame_count = len(frames_points)
        edge_frames = _as_edge_frames(edges, frame_count, frames_points)
        color_frames = _as_color_frames(
            colors, frame_count, frames_points
        )
        if colors is None and scalars is not None:
            color_frames = _as_scalar_frames(
                scalars, frame_count, frames_points
            )
        part_frames = _as_part_frames(part_ids, frame_count, frames_points)
        density_values = _validate_densities(densities)
        options = _validate_densities(density_options)
        resolved_quality = resolve_quality(quality)
        max_points, max_edges = _resolve_budget(
            max_points, max_edges, resolved_quality
        )

        levels: list[DensityLevel] = []
        warnings: list[str] = []
        for density in density_values:
            frames: list[Frame] = []
            for index in range(frame_count):
                frames.append(
                    _transform_frame(
                        frames_points[index],
                        edge_frames[index],
                        color_frames[index],
                        part_frames[index],
                        density,
                        max_points=max_points,
                        max_edges=max_edges,
                        warnings=warnings,
                    )
                )
            levels.append(DensityLevel(density, tuple(frames)))

        levels, part_count, part_labels = _remap_part_ids(levels)
        palette = part_colors
        if palette is None and part_count == 1:
            seed = _average_color(levels)
            palette = (seed,) if seed is not None else None
        return cls(
            tuple(levels),
            fps=fps,
            name=name,
            resolution=None,
            source="arrays",
            metadata=dict(metadata or {}),
            warnings=tuple(dict.fromkeys(warnings)),
            density_options=options,
            quality=resolved_quality,
            part_count=part_count,
            part_colors=_part_palette(palette, part_count),
            max_points=int(max_points),
            max_edges=int(max_edges),
            part_labels=part_labels,
        )

    @classmethod
    def from_callback(
        cls,
        model_fn: ModelCallback,
        *,
        resolution: float = 1.0,
        frame_count: int = 1,
        fps: float = 30.0,
        t_start: float = 0.0,
        densities: Sequence[float] = (1.0,),
        density_options: Sequence[float] = DEFAULT_DENSITIES,
        quality: str | None = None,
        part_colors: Sequence[str] | None = None,
        max_points: int | None = None,
        max_edges: int | None = None,
        name: str = "3D DOTS",
        metadata: Mapping[str, Any] | None = None,
    ) -> ConnectedModel:
        """Evaluate ``model_fn(resolution * density, t)`` into a model.

        ``model_fn`` may return a mapping with ``points`` plus optional
        ``edges``, ``colors`` or ``scalars``; a ``(points, edges)`` tuple; or a
        bare points array.  Frames are sampled at ``t_start + i / fps``.  The
        callback runs once per frame by default; pass extra ``densities`` to
        precompute them.  ``density_options`` only advertises UI multipliers.
        """

        if not callable(model_fn):
            raise TypeError("model_fn must be callable")
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError("resolution must be positive and finite")
        if not isinstance(frame_count, (int, np.integer)) or frame_count < 1:
            raise ValueError("frame_count must be a positive integer")
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be positive and finite")
        if not np.isfinite(t_start):
            raise ValueError("t_start must be finite")
        density_values = _validate_densities(densities)
        options = _validate_densities(density_options)
        resolved_quality = resolve_quality(quality)
        max_points, max_edges = _resolve_budget(
            max_points, max_edges, resolved_quality
        )
        scale = quality_scale(resolved_quality)

        levels: list[DensityLevel] = []
        warnings: list[str] = []
        for density in density_values:
            frames = []
            for index in range(int(frame_count)):
                t = float(t_start) + index / float(fps)
                result = model_fn(float(resolution) * scale * density, t)
                pts, ed, col, parts = _parse_callback_result(result)
                frames.append(
                    _make_frame(
                        pts,
                        ed,
                        col,
                        parts,
                        max_points=max_points,
                        max_edges=max_edges,
                        warnings=warnings,
                    )
                )
            levels.append(DensityLevel(density, tuple(frames)))

        levels, part_count, part_labels = _remap_part_ids(levels)
        palette = part_colors
        if palette is None and part_count == 1:
            seed = _average_color(levels)
            palette = (seed,) if seed is not None else None
        return cls(
            tuple(levels),
            fps=fps,
            name=name,
            t_start=float(t_start),
            resolution=float(resolution),
            source="callback",
            metadata=dict(metadata or {}),
            warnings=tuple(dict.fromkeys(warnings)),
            density_options=options,
            quality=resolved_quality,
            part_count=part_count,
            part_colors=_part_palette(palette, part_count),
            max_points=int(max_points),
            max_edges=int(max_edges),
            model_fn=model_fn,
            part_labels=part_labels,
        )

    # ------------------------------------------------------------------
    # Introspection / export
    # ------------------------------------------------------------------
    @property
    def frame_count(self) -> int:
        return self.levels[0].frame_count

    @property
    def density_values(self) -> tuple[float, ...]:
        return tuple(level.value for level in self.levels)

    @property
    def has_animation(self) -> bool:
        return self.frame_count > 1

    @property
    def default_density(self) -> float:
        if 1.0 in self.density_options:
            return 1.0
        return min(self.density_options, key=lambda value: abs(value - 1.0))

    @property
    def base_density(self) -> float:
        """Density actually embedded in standalone HTML."""

        if 1.0 in self.density_values:
            return 1.0
        return min(self.density_values, key=lambda value: abs(value - 1.0))

    @property
    def base_level(self) -> DensityLevel:
        return self.level(self.base_density)

    @property
    def point_count(self) -> int:
        """Point count of the embedded base geometry, first frame."""

        return self.base_level.frames[0].point_count

    @property
    def edge_count(self) -> int:
        return self.base_level.frames[0].edge_count

    @property
    def bounds(self) -> dict[str, list[float] | float]:
        """Combined bounds across every density level and frame."""

        low: np.ndarray | None = None
        high: np.ndarray | None = None
        for level in self.levels:
            for frame in level.frames:
                if not frame.point_count:
                    continue
                frame_low = frame.points.min(axis=0)
                frame_high = frame.points.max(axis=0)
                low = frame_low if low is None else np.minimum(low, frame_low)
                high = frame_high if high is None else np.maximum(high, frame_high)
        if low is None or high is None:
            return {"center": [0.0, 0.0, 0.0], "radius": 1.0}
        center = (low + high) / 2.0
        radius = float(np.linalg.norm(high - low) / 2.0)
        if not np.isfinite(radius) or radius <= 0:
            radius = 1.0
        return {"center": center.tolist(), "radius": radius}

    def level(self, value: float) -> DensityLevel:
        for level in self.levels:
            if np.isclose(level.value, value):
                return level
        raise KeyError(f"density level {value!r} is not available")

    def frame(self, value: float, frame: int) -> Frame:
        return self.level(value).frames[frame]

    def to_payload(self, *, include_all_levels: bool = True) -> dict[str, Any]:
        """Convert to the JSON-compatible payload consumed by the viewer.

        Standalone viewers pass ``include_all_levels=False``: only the base
        geometry is embedded, and the browser subdivides or decimates it for
        other density multipliers.
        """

        levels = self.levels if include_all_levels else (self.base_level,)
        payload: dict[str, Any] = {
            "name": self.name,
            "fps": float(self.fps),
            "tStart": float(self.t_start),
            "frameCount": self.frame_count,
            "defaultDensity": self.default_density,
            "baseDensity": self.base_density,
            "densityOptions": list(self.density_options),
            "quality": self.quality,
            "qualityScale": quality_scale(self.quality),
            "partCount": self.part_count,
            "partColors": list(self.part_colors),
            "source": self.source,
            "resolution": self.resolution,
            "bounds": self.bounds,
            "metadata": dict(self.metadata),
            "warnings": list(self.warnings),
            "levels": [
                {
                    "value": float(level.value),
                    "frames": [
                        frame.to_payload(include_colors=False)
                        for frame in level.frames
                    ],
                }
                for level in levels
            ],
        }
        return payload

    def evaluate(self, density: float, t: float) -> Frame:
        """Re-run the callback once at *density* and time *t*.

        Used by the optional live server endpoint so a browser density change
        can trigger a fresh Python computation instead of relying only on the
        precomputed pyramid.
        """

        if self.model_fn is None:
            raise TypeError("this model was built from arrays; no callback to evaluate")
        if not np.isfinite(density) or density <= 0:
            raise ValueError("density must be positive and finite")
        if not np.isfinite(t):
            raise ValueError("t must be finite")
        if self.resolution is None:
            raise ValueError("callback model is missing its base resolution")
        result = self.model_fn(
            float(self.resolution) * quality_scale(self.quality) * float(density),
            float(t),
        )
        points, edges, colors, parts = _parse_callback_result(result)
        frame = _make_frame(
            points,
            edges,
            colors,
            parts,
            max_points=self.max_points,
            max_edges=self.max_edges,
            warnings=[],
        )
        if frame.part_ids is not None:
            mapping = {label: index for index, label in enumerate(self.part_labels)}
            remapped = np.asarray(
                [mapping.get(int(value), 0) for value in frame.part_ids],
                dtype=np.int64,
            )
            if self.part_count == 1:
                remapped = None
            frame = Frame(frame.points, frame.edges, frame.colors, remapped)
        return frame

    def export(self, path: str | None = None, **kwargs: Any) -> Any:
        """Write a standalone viewer HTML file (see :func:`export_html`)."""

        from .viewer import export_html

        return export_html(self, path, **kwargs)

    def serve(self, **kwargs: Any) -> Any:
        """Serve the viewer from Python (see :func:`serve_html`)."""

        from .viewer import serve_html

        return serve_html(self, **kwargs)

    def show(self, path: str | None = None, **kwargs: Any) -> Any:
        """Live mode: save a fallback HTML file, serve, and open a browser."""

        from .viewer import show

        return show(self, path, **kwargs)


# ----------------------------------------------------------------------
# Internal normalization helpers
# ----------------------------------------------------------------------
def _encode_array(array: np.ndarray, dtype: np.dtype[Any]) -> str:
    contiguous = np.ascontiguousarray(array.astype(dtype, copy=False))
    return base64.b64encode(contiguous.tobytes()).decode("ascii")


def _validate_densities(densities: Sequence[float]) -> tuple[float, ...]:
    values = tuple(float(v) for v in densities)
    if not values:
        raise ValueError("densities must not be empty")
    if any(not np.isfinite(v) or v <= 0 for v in values):
        raise ValueError("density values must be positive and finite")
    values = tuple(sorted(set(values)))
    return values


def _validate_budget(max_points: int, max_edges: int) -> None:
    if not isinstance(max_points, (int, np.integer)) or max_points < 1:
        raise ValueError("max_points must be a positive integer")
    if not isinstance(max_edges, (int, np.integer)) or max_edges < 0:
        raise ValueError("max_edges must be a non-negative integer")


def _resolve_budget(
    max_points: int | None, max_edges: int | None, quality: str
) -> tuple[int, int]:
    """Fill omitted budgets from the selected quality profile."""

    points, edges = quality_budgets(quality)
    if max_points is not None:
        points = int(max_points)
    if max_edges is not None:
        edges = int(max_edges)
    _validate_budget(points, edges)
    return points, edges


def _as_point_frames(points: Any) -> list[FloatArray]:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape[1] != 3:
            raise ValueError(f"points must have shape (N, 3), got {arr.shape}")
        return [normalize_points(arr)]
    if arr.ndim == 3:
        if arr.shape[2] != 3:
            raise ValueError(
                f"animated points must have shape (T, N, 3), got {arr.shape}"
            )
        if arr.shape[0] == 0:
            raise ValueError("animated points must contain at least one frame")
        return [normalize_points(frame) for frame in arr]
    if arr.ndim == 1 and arr.size == 0:
        return [np.empty((0, 3), dtype=np.float64)]
    raise ValueError(
        f"points must have shape (N, 3) or (T, N, 3), got {arr.shape}"
    )


def _as_edge_frames(
    edges: Any, frame_count: int, frames_points: list[FloatArray]
) -> list[IntArray | None]:
    if edges is None:
        return [None] * frame_count
    arr = np.asarray(edges)
    if arr.size == 0:
        return [np.empty((0, 2), dtype=np.int64)] * frame_count
    if arr.ndim == 2:
        return [normalize_edges(arr, node_count=len(pt)) for pt in frames_points]
    if arr.ndim == 3:
        if arr.shape[2] != 2:
            raise ValueError(
                f"animated edges must have shape (T, M, 2), got {arr.shape}"
            )
        if arr.shape[0] != frame_count:
            raise ValueError(
                f"edge frame count {arr.shape[0]} does not match points "
                f"frame count {frame_count}"
            )
        return [
            normalize_edges(arr[i], node_count=len(frames_points[i]))
            for i in range(frame_count)
        ]
    raise ValueError(
        f"edges must have shape (M, 2) or (T, M, 2), got {arr.shape}"
    )


def _as_color_frames(
    colors: Any, frame_count: int, frames_points: list[FloatArray]
) -> list[FloatArray | None]:
    if colors is None:
        return [None] * frame_count
    arr = np.asarray(colors, dtype=np.float64)
    if arr.size == 0:
        return [None] * frame_count
    if arr.ndim == 2:
        return [
            normalize_colors(arr, node_count=len(pt)) for pt in frames_points
        ]
    if arr.ndim == 3:
        if arr.shape[0] != frame_count:
            raise ValueError(
                f"color frame count {arr.shape[0]} does not match points "
                f"frame count {frame_count}"
            )
        return [
            normalize_colors(arr[i], node_count=len(frames_points[i]))
            for i in range(frame_count)
        ]
    raise ValueError("colors must have shape (N, 3) or (T, N, 3)")


def _as_scalar_frames(
    scalars: Any, frame_count: int, frames_points: list[FloatArray]
) -> list[FloatArray]:
    arr = np.asarray(scalars, dtype=np.float64)
    if arr.ndim == 1:
        return [
            scalar_colors(arr, node_count=len(points))
            for points in frames_points
        ]
    if arr.ndim == 2:
        if arr.shape[0] != frame_count:
            raise ValueError(
                f"scalar frame count {arr.shape[0]} does not match points "
                f"frame count {frame_count}"
            )
        return [
            scalar_colors(arr[i], node_count=len(frames_points[i]))
            for i in range(frame_count)
        ]
    raise ValueError("scalars must have shape (N,) or (T, N)")


def _as_part_frames(
    part_ids: Any, frame_count: int, frames_points: list[FloatArray]
) -> list[IntArray | None]:
    if part_ids is None:
        return [None] * frame_count
    arr = np.asarray(part_ids)
    if arr.size == 0:
        return [np.empty(0, dtype=np.int64)] * frame_count
    if arr.ndim == 1:
        base = np.asarray(arr, dtype=np.int64).reshape(-1)
        return [
            base.copy() if base.shape == (len(points),) else _bad_parts(base, points)
            for points in frames_points
        ]
    if arr.ndim == 2:
        if arr.shape[0] != frame_count:
            raise ValueError(
                f"part frame count {arr.shape[0]} does not match points "
                f"frame count {frame_count}"
            )
        result = []
        for index in range(frame_count):
            row = np.asarray(arr[index], dtype=np.int64).reshape(-1)
            if row.shape != (len(frames_points[index]),):
                raise ValueError(
                    f"part_ids must have shape ({len(frames_points[index])},), "
                    f"got {row.shape}"
                )
            if len(row) and int(row.min()) < 0:
                raise ValueError("part_ids must be non-negative")
            result.append(row.copy())
        return result
    raise ValueError("part_ids must have shape (N,) or (T, N)")


def _bad_parts(base: np.ndarray, points: FloatArray) -> IntArray:
    raise ValueError(f"part_ids must have shape ({len(points)},), got {base.shape}")


def _parse_callback_result(
    result: Any,
) -> tuple[Any, Any, Any, Any]:
    if isinstance(result, Frame):
        return result.points, result.edges, result.colors, result.part_ids
    if isinstance(result, Mapping):
        if "points" not in result:
            raise ValueError("model_fn result must contain a 'points' key")
        points = result["points"]
        edges = result.get("edges")
        colors = result.get("colors")
        parts = result.get("part_ids", result.get("parts", result.get("groups")))
        if colors is None and result.get("scalars") is not None:
            scalars = np.asarray(result["scalars"], dtype=np.float64).reshape(-1)
            colors = scalar_colors(scalars, node_count=len(points))
        return points, edges, colors, parts
    if isinstance(result, (tuple, list)):
        if not result:
            raise ValueError("model_fn returned an empty tuple")
        if len(result) == 1:
            return result[0], None, None, None
        if len(result) == 2:
            return result[0], result[1], None, None
        if len(result) == 3:
            return result[0], result[1], result[2], None
        if len(result) == 4:
            return result[0], result[1], result[2], result[3]
        raise ValueError("model_fn tuple must have 1 to 4 items")
    return result, None, None, None


def _average_color(levels: list[DensityLevel]) -> str | None:
    """Derive one cohesive part color from optional per-vertex colors."""

    total = np.zeros(3, dtype=np.float64)
    count = 0
    for frame in levels[0].frames:
        if frame.colors is None or not frame.point_count:
            continue
        total += frame.colors.sum(axis=0)
        count += frame.point_count
    if count == 0:
        return None
    rgb = np.clip(total / count, 0.0, 1.0)
    return "#" + "".join(f"{int(round(channel * 255)):02x}" for channel in rgb)


def _remap_part_ids(
    levels: list[DensityLevel],
) -> tuple[list[DensityLevel], int, tuple[int, ...]]:
    values: set[int] = set()
    for level in levels:
        for frame in level.frames:
            if frame.part_ids is not None and len(frame.part_ids):
                values.update(int(v) for v in np.unique(frame.part_ids))
    if len(values) <= 1:
        rebuilt: list[DensityLevel] = []
        for level in levels:
            frames = tuple(
                Frame(frame.points, frame.edges, frame.colors, None)
                for frame in level.frames
            )
            rebuilt.append(DensityLevel(level.value, frames))
        return rebuilt, 1, tuple()
    labels = tuple(sorted(values))
    if len(labels) > 65535:
        raise ValueError("too many parts; Uint16 part ids support at most 65535")
    mapping = {value: index for index, value in enumerate(labels)}
    rebuilt = []
    for level in levels:
        frames = []
        for frame in level.frames:
            if frame.part_ids is None:
                parts = np.zeros(frame.point_count, dtype=np.int64)
            else:
                parts = np.asarray(
                    [mapping[int(value)] for value in frame.part_ids],
                    dtype=np.int64,
                )
            frames.append(Frame(frame.points, frame.edges, frame.colors, parts))
        rebuilt.append(DensityLevel(level.value, tuple(frames)))
    return rebuilt, len(labels), labels


def _make_frame(
    points: Any,
    edges: Any,
    colors: Any,
    part_ids: Any,
    *,
    max_points: int,
    max_edges: int,
    warnings: list[str],
) -> Frame:
    pts = normalize_points(points)
    col = normalize_colors(colors, node_count=len(pts))
    parts = None
    if part_ids is not None:
        parts = np.asarray(part_ids, dtype=np.int64).reshape(-1)
        if parts.shape != (len(pts),):
            raise ValueError(
                f"part_ids must have shape ({len(pts)},), got {parts.shape}"
            )
        if len(parts) and int(parts.min()) < 0:
            raise ValueError("part_ids must be non-negative")
        parts = parts.copy()
    if edges is None or np.asarray(edges).size == 0:
        ed = connect_adjacent(pts)
    else:
        ed = normalize_edges(edges, node_count=len(pts))
    return _cap_frame(
        pts,
        ed,
        col,
        parts,
        max_points=max_points,
        max_edges=max_edges,
        warnings=warnings,
    )


def _transform_frame(
    points: FloatArray,
    edges: IntArray | None,
    colors: FloatArray | None,
    part_ids: IntArray | None,
    density: float,
    *,
    max_points: int,
    max_edges: int,
    warnings: list[str],
) -> Frame:
    pts = points
    if density == 1.0:
        if edges is None or not len(edges):
            ed = connect_adjacent(pts)
        else:
            ed = edges
        return _cap_frame(
            pts,
            ed,
            colors,
            part_ids,
            max_points=max_points,
            max_edges=max_edges,
            warnings=warnings,
        )

    has_edges = edges is not None and len(edges) > 0
    if density < 1.0:
        if has_edges:
            new_pts, new_edges, keep = decimate_graph(pts, edges, density)
            new_colors = colors[keep] if colors is not None else None
            new_parts = part_ids[keep] if part_ids is not None else None
        else:
            target = max(1, int(round(len(pts) * density)))
            if target >= len(pts):
                keep = np.arange(len(pts), dtype=np.int64)
            else:
                keep = np.unique(
                    np.linspace(0, len(pts) - 1, target, dtype=np.int64)
                )
            new_pts = pts[keep]
            new_edges = connect_adjacent(new_pts)
            new_colors = colors[keep] if colors is not None else None
            new_parts = part_ids[keep] if part_ids is not None else None
        return _cap_frame(
            new_pts,
            new_edges,
            new_colors,
            new_parts,
            max_points=max_points,
            max_edges=max_edges,
            warnings=warnings,
        )

    # density > 1: subdivide the existing (or fallback) connectivity.
    base_edges = edges if has_edges else connect_adjacent(pts)
    levels = max(0, int(round(np.log2(density))))
    new_pts, new_edges, new_colors, new_parts = subdivide_edges_with_attributes(
        pts, base_edges, levels, colors=colors, part_ids=part_ids
    )
    return _cap_frame(
        new_pts,
        new_edges,
        new_colors,
        new_parts,
        max_points=max_points,
        max_edges=max_edges,
        warnings=warnings,
    )


def _cap_frame(
    points: FloatArray,
    edges: IntArray,
    colors: FloatArray | None,
    part_ids: IntArray | None,
    *,
    max_points: int,
    max_edges: int,
    warnings: list[str],
) -> Frame:
    pts = points
    ed = edges
    col = colors
    parts = part_ids

    if len(pts) > max_points:
        warnings.append(
            f"point cap {max_points} applied at density level"
        )
        keep = np.unique(
            np.linspace(0, len(pts) - 1, max_points, dtype=np.int64)
        )
        if len(ed):
            mapping = np.full(len(pts), -1, dtype=np.int64)
            mapping[keep] = np.arange(len(keep), dtype=np.int64)
            mask = (mapping[ed[:, 0]] >= 0) & (mapping[ed[:, 1]] >= 0)
            ed = mapping[ed[mask]]
            # Drop points that no surviving edge references only if that keeps
            # the graph useful; isolated points are still valid vertices.
            pts = pts[keep]
            col = col[keep] if col is not None else None
            parts = parts[keep] if parts is not None else None
        else:
            pts = pts[keep]
            col = col[keep] if col is not None else None
            parts = parts[keep] if parts is not None else None

    if len(ed) > max_edges:
        warnings.append(f"edge cap {max_edges} applied at density level")
        chosen = np.unique(
            np.linspace(0, len(ed) - 1, max_edges, dtype=np.int64)
        )
        ed = ed[chosen]
        if max_edges == 0:
            ed = np.empty((0, 2), dtype=np.int64)

    return Frame(pts, ed, col, parts)
