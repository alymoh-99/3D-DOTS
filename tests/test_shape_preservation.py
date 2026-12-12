"""Browser regression test: multiplying the point count must not move the model.

Only the ``1x`` geometry is embedded in the page; ``2x``/``4x`` are derived in
JavaScript.  That derivation may add vertices, but it must never move a
simulation vertex, wire a patch to an unrelated vertex, or draw outside the base
silhouette.  A 0.2.0 regression did exactly that -- solid-fill patches were
indexed relative to their own scratch buffer, so every patch line was attached
to the first vertices of the model and the dense frames looked shredded.

The check is a real headless-Chrome render (``tools/shape_probe.mjs``), so it is
skipped unless the environment opts in:

    THREEDDOTS_BROWSER_TESTS=1 pytest tests/test_shape_preservation.py -q

It needs Node, a Chrome/Edge binary, and network access for the Three.js CDN.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from threeddots import ConnectedModel, export_html

CHROME_CANDIDATES = (
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)

PROBE = Path(__file__).resolve().parents[1] / "tools" / "shape_probe.mjs"


def _chrome() -> str | None:
    for candidate in CHROME_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    return None


def _skip_reason() -> str | None:
    if os.environ.get("THREEDDOTS_BROWSER_TESTS") != "1":
        return "set THREEDDOTS_BROWSER_TESTS=1 to run the headless-Chrome render checks"
    if shutil.which("node") is None:
        return "node is required for the headless render check"
    if _chrome() is None:
        return "no Chrome/Edge binary found for the headless render check"
    return None


pytestmark = pytest.mark.skipif(_skip_reason() is not None, reason=str(_skip_reason()))


def _uv_sphere(rings: int = 24, segments: int = 48) -> ConnectedModel:
    """A closed lat/long grid: every cell is a real quad, so fill must show."""
    points: list[list[float]] = []
    rows: list[list[int]] = []
    for ring in range(rings + 1):
        theta = np.pi * ring / rings
        if ring in (0, rings):
            rows.append([len(points)])
            points.append([0.0, 0.0, float(np.cos(theta))])
            continue
        row = []
        for segment in range(segments):
            phi = 2.0 * np.pi * segment / segments
            row.append(len(points))
            points.append(
                [
                    float(np.sin(theta) * np.cos(phi)),
                    float(np.sin(theta) * np.sin(phi)),
                    float(np.cos(theta)),
                ]
            )
        rows.append(row)

    edges: list[list[int]] = []
    for ring in range(rings):
        lower, upper = rows[ring], rows[ring + 1]
        if len(lower) == 1:
            edges.extend([[lower[0], node] for node in upper])
        elif len(upper) == 1:
            edges.extend([[node, upper[0]] for node in lower])
        else:
            for segment in range(segments):
                nxt = (segment + 1) % segments
                edges.append([lower[segment], lower[nxt]])
                edges.append([lower[segment], upper[segment]])
    return ConnectedModel.from_arrays(
        np.array(points, dtype=float), np.array(edges, dtype=int), quality="max"
    )


def _scaffold() -> ConnectedModel:
    """Three disjoint polygon rings: three parts, and not one fillable cell.

    A 10/12/16-gon loop has no triangle or quad cycle, so the inference pass has
    nothing it may fill.  Any extra line, and any change of coverage, therefore
    comes from geometry the transform invented -- exactly the failure this test
    guards against.
    """
    points: list[list[float]] = []
    edges: list[list[int]] = []
    parts: list[int] = []
    layout = (
        ((-2.4, 0.0, 0.0), 16, 0),
        ((0.0, 0.0, 0.0), 12, 1),
        ((2.4, 0.0, 0.0), 10, 2),
    )
    for center, count, part in layout:
        start = len(points)
        for index in range(count):
            angle = 2.0 * np.pi * index / count
            points.append(
                [
                    center[0] + 0.85 * float(np.cos(angle)),
                    center[1] + 0.85 * float(np.sin(angle)),
                    center[2] + 0.12 * part,
                ]
            )
            parts.append(part)
        for index in range(count):
            edges.append([start + index, start + (index + 1) % count])
    return ConnectedModel.from_arrays(
        np.array(points, dtype=float),
        np.array(edges, dtype=int),
        part_ids=np.array(parts, dtype=int),
        quality="max",
    )


def _probe(html: Path, tmp_path: Path) -> dict:
    record = tmp_path / "shape-probe.json"
    completed = subprocess.run(
        [
            shutil.which("node") or "node",
            str(PROBE),
            "--url",
            html.resolve().as_uri(),
            "--densities",
            "1,2,4",
            "--width",
            "960",
            "--height",
            "640",
            "--settle",
            "250",
            "--json",
            str(record),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    text = completed.stdout.strip()
    if not text:
        raise AssertionError(f"shape probe produced no output: {completed.stderr.strip()[:800]}")
    metrics = json.loads(text)
    if not metrics.get("ok"):
        raise AssertionError(f"shape probe failed: {metrics.get('errors')}")
    return metrics


def test_density_never_changes_the_scaffold_shape(tmp_path: Path) -> None:
    html = export_html(_scaffold(), tmp_path / "scaffold.html")
    metrics = _probe(html, tmp_path)

    assert metrics["preservesShape"] is True, json.dumps(metrics, indent=2)[:4000]
    densities = metrics["densities"]
    assert densities["4"]["geom"]["pointCount"] > densities["2"]["geom"]["pointCount"] > metrics["base"]["pointCount"]
    for density in ("2", "4"):
        entry = densities[density]
        assert entry["bboxDevPct"] <= 1.5
        assert entry["strayEdges"] == 0
        assert entry["maxEdgeRatio"] <= 2.0
        assert entry["spillPct"] <= 1.0
        assert entry["missingPct"] <= 2.0
    # Nothing may be invented on a frame that has no cells to fill, so the
    # coverage of the model's screen box stays essentially at the 1x value.
    assert abs(densities["4"]["coveragePct"] - densities["1"]["coveragePct"]) <= 6.0


def test_surface_grid_fills_cells_without_moving_the_surface(tmp_path: Path) -> None:
    html = export_html(_uv_sphere(), tmp_path / "sphere.html")
    metrics = _probe(html, tmp_path)

    assert metrics["preservesShape"] is True, json.dumps(metrics, indent=2)[:4000]
    densities = metrics["densities"]
    # A real surface must actually become solid: cells are filled, so coverage
    # climbs hard and there is nothing left for the patch grid to tear.
    assert densities["2"]["coveragePct"] >= densities["1"]["coveragePct"] + 15.0
    assert densities["2"]["surface"]["patches"] > 0
    for density in ("2", "4"):
        assert densities[density]["strayEdges"] == 0
        assert densities[density]["spillPct"] <= 1.0
