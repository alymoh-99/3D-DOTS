"""Registry of adapted upstream simulations.

Each port is an independent module exposing the same tiny contract, so the
runner and the tests can treat them uniformly without importing anything from
``src/threeddots`` itself.  A port that fails to import (or that was not
generated yet) is reported as unavailable instead of breaking the whole list.
"""

from __future__ import annotations

import importlib
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

PORT_MODULES: tuple[str, ...] = (
    "orbital_cluster",
    "constellation",
    "sph_fluid",
    "wave_tank",
    "rod_assembly",
    "lsystem_grove",
)

MAX_POINTS = 120_000
MAX_EDGES = 240_000


@dataclass(frozen=True, slots=True)
class Port:
    """Metadata + entry point for one adapted upstream project."""

    module: str
    name: str
    title: str
    upstream: str
    authors: str
    license: str
    license_file: str
    notes: str
    frame_count: int
    fps: float
    model_fn: Callable[[float, float], dict[str, Any]]
    warm: Callable[[float], None] | None = None

    def as_row(self) -> dict[str, Any]:
        return {
            "module": self.module,
            "title": self.title,
            "upstream": self.upstream,
            "license": self.license,
            "frames": self.frame_count,
            "fps": self.fps,
        }


def _required(module: Any, attribute: str) -> Any:
    value = getattr(module, attribute, None)
    if value is None:
        raise AttributeError(f"{module.__name__} is missing {attribute!r}")
    return value


def load_port(module_name: str) -> Port:
    """Import one port module and validate its public contract."""

    module = importlib.import_module(f"ports.{module_name}")
    if not callable(_required(module, "model_fn")):
        raise TypeError(f"ports.{module_name}.model_fn is not callable")
    warm = getattr(module, "warm", None)
    return Port(
        module=module_name,
        name=str(_required(module, "NAME")),
        title=str(_required(module, "TITLE")),
        upstream=str(_required(module, "UPSTREAM")),
        authors=str(_required(module, "UPSTREAM_AUTHORS")),
        license=str(_required(module, "UPSTREAM_LICENSE")),
        license_file=str(_required(module, "LICENSE_FILE")),
        notes=str(_required(module, "ADAPTED_NOTES")),
        frame_count=int(_required(module, "FRAME_COUNT")),
        fps=float(_required(module, "FPS")),
        model_fn=module.model_fn,
        warm=warm if callable(warm) else None,
    )


def load_ports() -> tuple[list[Port], dict[str, str]]:
    """Return the available ports and a mapping of module -> import error."""

    ports: list[Port] = []
    errors: dict[str, str] = {}
    for module_name in PORT_MODULES:
        try:
            ports.append(load_port(module_name))
        except Exception as exc:  # pragma: no cover - depends on generation
            errors[module_name] = f"{type(exc).__name__}: {exc}"
    return ports, errors


def check_frame(payload: dict[str, Any]) -> list[str]:
    """Return contract violations for one ``model_fn`` result."""

    issues: list[str] = []
    points = np.asarray(payload.get("points"), dtype=np.float64)
    edges = np.asarray(payload.get("edges"), dtype=np.int64)
    if points.ndim != 2 or points.shape[1] != 3:
        return [f"points shape {points.shape} is not (N, 3)"]
    if not np.isfinite(points).all():
        issues.append("points contain non-finite values")
    if edges.size:
        if edges.ndim != 2 or edges.shape[1] != 2:
            issues.append(f"edges shape {edges.shape} is not (M, 2)")
        else:
            if edges.min() < 0:
                issues.append("edges contain negative indices")
            if edges.max() >= len(points):
                issues.append(
                    f"edge index {int(edges.max())} outside {len(points)} points"
                )
            if np.any(edges[:, 0] == edges[:, 1]):
                issues.append("edges contain self-loops")
            canonical = np.sort(edges, axis=1)
            if len(np.unique(canonical, axis=0)) != len(canonical):
                issues.append("edges contain duplicates")
    parts = payload.get("part_ids")
    if parts is None:
        issues.append("part_ids missing")
    else:
        parts = np.asarray(parts, dtype=np.int64).reshape(-1)
        if len(parts) != len(points):
            issues.append(f"part_ids length {len(parts)} != {len(points)}")
        elif len(parts) and parts.min() < 0:
            issues.append("part_ids contain negative values")
    if len(points) > MAX_POINTS:
        issues.append(f"{len(points)} points exceed the {MAX_POINTS} cap")
    if len(edges) > MAX_EDGES:
        issues.append(f"{len(edges)} edges exceed the {MAX_EDGES} cap")
    return issues


def measure_port(
    port: Port,
    resolutions: tuple[float, ...] = (1.0, 2.0, 4.0),
    t: float = 0.0,
) -> list[dict[str, Any]]:
    """Run one port at several resolutions and report counts, time, issues."""

    if port.warm is not None:
        try:
            port.warm(max(resolutions))
        except Exception:  # pragma: no cover - a port may not need it
            pass
    rows: list[dict[str, Any]] = []
    for resolution in resolutions:
        started = time.perf_counter()
        payload = port.model_fn(resolution, t)
        elapsed = (time.perf_counter() - started) * 1000.0
        issues = check_frame(payload)
        points = np.asarray(payload["points"])
        edges = np.asarray(payload["edges"])
        parts = np.asarray(payload.get("part_ids"))
        rows.append(
            {
                "module": port.module,
                "resolution": resolution,
                "points": int(len(points)),
                "edges": int(len(edges)),
                "parts": int(len(np.unique(parts))) if len(parts) else 0,
                "ms": round(elapsed, 1),
                "issues": issues,
            }
        )
    return rows
