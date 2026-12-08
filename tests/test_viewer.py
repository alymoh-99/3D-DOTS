from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

from threeddots import (
    ConnectedModel,
    ViewerConfig,
    default_output_path,
    export_html,
    render_html,
    serve_html,
    show,
    write_viewer_html,
)
from threeddots.demo import orbital_wave


def _model_points() -> np.ndarray:
    return np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float
    )


def _model() -> ConnectedModel:
    return ConnectedModel.from_arrays(
        _model_points(), np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    )


def _payload(html: str) -> dict:
    start = html.index("const DATA = ") + len("const DATA = ")
    end = html.index(";\nconst UI", start)
    return json.loads(html[start:end])


def test_render_html_contains_viewer_and_compact_payload() -> None:
    html = render_html(_model(), title="Test <viewer>")
    assert html.startswith("<!doctype html>")
    assert "cdn.jsdelivr.net/npm/three@0.161.0" in html
    assert "OrbitControls" in html
    assert "LineSegments" in html
    assert "Test &lt;viewer&gt;" in html
    assert "__PAYLOAD__" not in html
    assert "__VERSION__" not in html

    # The embedded payload must be valid JSON and use the compact encoding.
    start = html.index("const DATA = ") + len("const DATA = ")
    end = html.index(";\nconst UI", start)
    payload = json.loads(html[start:end])
    frame = payload["levels"][0]["frames"][0]
    assert frame["pointCount"] == 4
    assert frame["edgeCount"] == 4
    assert isinstance(frame["points"], str)


def test_density_options_and_client_side_transforms_are_embedded() -> None:
    model = _model()
    html = render_html(model)
    start = html.index("const DATA = ") + len("const DATA = ")
    end = html.index(";\nconst UI", start)
    payload = json.loads(html[start:end])
    # Only the base geometry is embedded; other densities are derived in JS.
    assert [level["value"] for level in payload["levels"]] == [1.0]
    assert payload["densityOptions"] == [1.0, 2.0, 4.0]
    assert "function subdivideFrame" in html
    assert "function decimateFrame" in html
    assert "frameCache" in html


def test_lean_html_uses_cdn_and_is_small() -> None:
    html = render_html(_model())
    assert "cdn.jsdelivr.net/npm/three@0.161.0" in html
    assert len(html) < 100_000
    assert "Resolution" in html
    assert "Animation" in html
    assert "Part colors" in html
    assert "Vertices" in html
    assert "ui-monospace" in html
    assert "--bg: #000000" in html
    start = html.index("const DATA = ") + len("const DATA = ")
    end = html.index(";\nconst UI", start)
    payload = json.loads(html[start:end])
    assert payload["partCount"] == 1
    assert payload["partColors"]
    assert payload["quality"] in ("high", "max")
    assert payload["ui"]["surfaceFill"] is True
    assert payload["ui"]["surfaceSmoothing"] is True
    assert payload["ui"]["surfaceMaxPoints"] > 0
    assert payload["ui"]["solidFill"] is True
    assert payload["ui"]["solidFillMaxK"] >= 2
    assert "findSurfaceFaces" in html
    assert "smoothPoints" in html
    assert "function solidifyFrame" in html
    assert "function fillSurfacePatches" in html
    assert "function buildCSR" in html


def test_max_profile_raises_browser_budget_and_embeds_solid_fill() -> None:
    high = ConnectedModel.from_arrays(_model_points(), quality="high")
    dense = ConnectedModel.from_arrays(_model_points(), quality="max")
    high_payload = _payload(render_html(high))
    max_payload = _payload(render_html(dense))
    assert high_payload["quality"] == "high"
    assert max_payload["quality"] == "max"
    assert max_payload["ui"]["surfaceMaxPoints"] > high_payload["ui"]["surfaceMaxPoints"]
    assert max_payload["ui"]["surfaceMaxEdges"] > high_payload["ui"]["surfaceMaxEdges"]
    assert max_payload["ui"]["solidFill"] is True


def test_part_colors_and_part_ids_are_embedded() -> None:
    model = ConnectedModel.from_arrays(
        _model_points(), part_ids=[0, 0, 1, 1]
    )
    assert model.part_count == 2
    html = render_html(model)
    start = html.index("const DATA = ") + len("const DATA = ")
    end = html.index(";\nconst UI", start)
    payload = json.loads(html[start:end])
    assert payload["partCount"] == 2
    assert len(payload["partColors"]) == 2
    frame = payload["levels"][0]["frames"][0]
    assert "parts" in frame
    assert "colors" not in frame  # multi-part colors are generated in JS


def test_render_empty_model() -> None:
    model = ConnectedModel.from_arrays(np.empty((0, 3)))
    html = render_html(model)
    assert "No geometry" in html
    assert "pointCount" in html


def test_export_html_writes_file(tmp_path: Path) -> None:
    destination = tmp_path / "nested" / "viewer.html"
    result = export_html(_model(), destination)
    assert result == destination.resolve()
    assert destination.exists()
    assert destination.read_text(encoding="utf-8").startswith("<!doctype html>")

    alias = write_viewer_html(tmp_path / "alias.html", _model())
    assert alias.exists()


def test_default_output_path_uses_running_script_stem(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    main = sys.modules["__main__"]
    monkeypatch.setattr(main, "__file__", str(tmp_path / "human_sim.py"), raising=False)
    assert default_output_path() == (tmp_path / "human_sim.html").resolve()
    assert default_output_path(stem="custom") == (tmp_path / "custom.html").resolve()
    assert default_output_path(output_dir=tmp_path / "out") == (
        tmp_path / "out" / "human_sim.html"
    ).resolve()


def test_export_html_default_path_and_output_dir(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    main = sys.modules["__main__"]
    monkeypatch.setattr(main, "__file__", str(tmp_path / "human_sim.py"), raising=False)
    path = export_html(_model())
    assert path == (tmp_path / "human_sim.html").resolve()
    assert path.exists()

    out = export_html(_model(), output_dir=tmp_path / "build")
    assert out == (tmp_path / "build" / "human_sim.html").resolve()
    assert out.exists()


def test_show_renders_html_once(monkeypatch, tmp_path: Path) -> None:
    import threeddots.viewer as viewer_module

    original = viewer_module.render_html
    calls = {"count": 0}

    def counting(*args, **kwargs):
        calls["count"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(viewer_module, "render_html", counting)
    viewer = viewer_module.show(
        _model(),
        output_dir=tmp_path,
        block=False,
        open_browser=False,
    )
    try:
        assert calls["count"] == 1
    finally:
        viewer.shutdown()


def test_show_saves_companion_file_and_serves(
    tmp_path: Path, monkeypatch
) -> None:
    main = sys.modules["__main__"]
    monkeypatch.setattr(main, "__file__", str(tmp_path / "human_sim.py"), raising=False)
    viewer = show(
        _model(),
        output_dir=tmp_path,
        block=False,
        open_browser=False,
    )
    try:
        assert viewer.saved_path == (tmp_path / "human_sim.html").resolve()
        assert viewer.saved_path.exists()
        with urllib.request.urlopen(viewer.url + "healthz", timeout=5) as response:
            assert response.read() == b"ok"
    finally:
        viewer.shutdown()


def test_show_callback_saves_and_serves_live_endpoint(tmp_path: Path) -> None:
    def callback(resolution: float, t: float) -> dict[str, object]:
        count = max(2, int(round(5 * resolution)))
        x = np.linspace(0.0, 1.0, count)
        return {"points": np.column_stack((x, np.full(count, t), np.zeros(count)))}

    model = ConnectedModel.from_callback(
        callback, frame_count=2, fps=10.0, quality="high"
    )
    viewer = show(
        model,
        output_dir=tmp_path,
        block=False,
        open_browser=False,
    )
    try:
        assert viewer.saved_path is not None
        assert viewer.saved_path.exists()
        with urllib.request.urlopen(
            viewer.url + "api/frame?density=4.0&t=0.1", timeout=5
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))
        assert payload["frame"]["pointCount"] == 20
    finally:
        viewer.shutdown()


def test_render_accepts_plain_arrays_and_colors() -> None:
    points = np.array([[0, 0, 0], [1, 0, 0]], dtype=float)
    html = render_html(points, edges=[[0, 1]], colors=[[0, 0, 1], [1, 0, 0]])
    assert "points" in html
    assert "colors" in html


def test_low_spec_config_is_embedded() -> None:
    html = render_html(_model(), config=ViewerConfig(low_spec=True))
    assert '"lowSpec":true' in html
    assert "Low-spec" in html


def test_payload_trimming_respects_budget() -> None:
    def callback(resolution: float, t: float) -> dict[str, object]:
        count = max(4, int(round(60 * resolution)))
        x = np.linspace(0, 1, count)
        return {"points": np.column_stack((x, np.zeros(count), np.zeros(count)))}

    model = ConnectedModel.from_callback(
        callback, frame_count=8, densities=(1.0, 2.0, 4.0)
    )
    config = ViewerConfig(max_payload_bytes=30_000)
    html = render_html(model, config=config)
    assert len(html.encode("utf-8")) < 1_000_000
    start = html.index("const DATA = ") + len("const DATA = ")
    end = html.index(";\nconst UI", start)
    payload = json.loads(html[start:end])
    assert payload["frameCount"] <= 8
    # Expensive levels are dropped before the base level is touched.
    assert len(payload["levels"]) < 3
    assert 1.0 in [level["value"] for level in payload["levels"]]

    # A tighter budget also samples animation frames and adjusts fps.
    tight = render_html(model, config=ViewerConfig(max_payload_bytes=5_000))
    start = tight.index("const DATA = ") + len("const DATA = ")
    end = tight.index(";\nconst UI", start)
    tight_payload = json.loads(tight[start:end])
    assert tight_payload["frameCount"] < 8
    assert tight_payload["fps"] < model.fps


def test_serve_html_roundtrip() -> None:
    viewer = serve_html(_model(), port=0)
    try:
        assert viewer.url.startswith("http://127.0.0.1:")
        with urllib.request.urlopen(viewer.url + "healthz", timeout=5) as response:
            assert response.status == 200
            assert response.read() == b"ok"
        with urllib.request.urlopen(viewer.url, timeout=5) as response:
            body = response.read().decode("utf-8")
            assert "<!doctype html>" in body
            assert "Three" in body or "three@" in body
    finally:
        viewer.shutdown()


def test_callback_model_dynamic_endpoint_reevaluates() -> None:
    def callback(resolution: float, t: float) -> dict[str, object]:
        count = max(2, int(round(5 * resolution)))
        x = np.linspace(0.0, 1.0, count)
        return {
            "points": np.column_stack((x, np.full(count, t), np.zeros(count))),
            "edges": np.array([[i, i + 1] for i in range(count - 1)], dtype=int),
        }

    model = ConnectedModel.from_callback(
        callback,
        frame_count=2,
        fps=10.0,
        densities=(0.5, 1.0, 2.0),
        quality="high",
    )
    assert model.model_fn is not None
    assert model.evaluate(2.0, 0.1).point_count == 10

    html = render_html(model, dynamic=True)
    assert '"dynamic":true' in html

    viewer = serve_html(model, port=0)
    try:
        url = viewer.url + "api/frame?density=2.0&t=0.1"
        with urllib.request.urlopen(url, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
        frame = payload["frame"]
        assert frame["pointCount"] == 10
        assert frame["edgeCount"] == 9
        assert payload["density"] == 2.0
        assert payload["t"] == 0.1
        start = html.index("const DATA = ") + len("const DATA = ")
        end = html.index(";\nconst UI", start)
        assert json.loads(html[start:end])["dynamic"] is True
    finally:
        viewer.shutdown()


def test_demo_model_exports() -> None:
    model = orbital_wave(frame_count=3)
    html = render_html(model)
    assert model.frame_count == 3
    assert "Orbital wave" in html
    assert len(html) > 10_000
