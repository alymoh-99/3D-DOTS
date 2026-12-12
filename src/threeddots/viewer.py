"""Standalone Three.js viewer generation, export, local serving, and live mode.

Two execution modes share one generated page:

* :func:`export_html` writes a fully self-contained HTML file.  It embeds only
  the base geometry; density changes subdivide/decimate points and edges in
  JavaScript.
* :func:`show` starts a local Python HTTP server and opens the live viewer.
  Callback models expose ``/api/frame`` so density changes and timeline scrubs
  trigger real Python re-evaluation, returning compact base64 typed arrays.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .model import ConnectedModel


@dataclass(frozen=True)
class ViewerConfig:
    """Rendering, interaction, and payload defaults."""

    title: str | None = None
    point_size: float = 0.017
    point_color: str = "#e5e7eb"
    edge_color: str = "#9ca3af"
    background: str = "#000000"
    accent: str = "#f5f5f5"
    initial_speed: float = 1.0
    low_spec: bool = False
    auto_low_spec: bool = True
    auto_rotate: bool = False
    loop: bool = True
    warn_points: int = 50_000
    warn_edges: int = 100_000
    cdn_version: str = "0.161.0"
    max_payload_bytes: int = 20_000_000
    surface_fill: bool = True
    surface_smoothing: bool = True
    surface_max_points: int = 180_000
    surface_max_edges: int = 360_000
    surface_seam_blend: bool = True
    # ``max`` profile only: area tessellation of inferred cells.  Each detected
    # triangle/quad becomes a dense sub-grid whose resolution follows the
    # requested density multiplier, so surfaces read as a continuous solid.
    solid_fill: bool = True
    solid_fill_max_k: int = 6
    solid_fill_smoothing_passes: int = 2
    max_surface_max_points: int = 600_000
    max_surface_max_edges: int = 1_200_000


def _as_model(model_or_points: Any, **array_kwargs: Any) -> ConnectedModel:
    if isinstance(model_or_points, ConnectedModel):
        return model_or_points
    return ConnectedModel.from_arrays(model_or_points, **array_kwargs)


def default_output_path(
    *, stem: str | None = None, output_dir: str | Path | None = None
) -> Path:
    """Return the automatic companion HTML path.

    With no *stem*, the running script's file name is used, so
    ``python human_sim.py`` writes ``human_sim.html`` in the current directory.
    In a notebook or ``python -c`` context the fallback is ``viewer.html``.
    """

    directory = (
        Path(output_dir).expanduser() if output_dir is not None else Path.cwd()
    )
    if stem:
        name = Path(stem).stem
    else:
        main = sys.modules.get("__main__")
        main_file = getattr(main, "__file__", None)
        if main_file and not str(main_file).startswith("<") and str(main_file) != "-":
            name = Path(main_file).stem
        elif sys.argv and sys.argv[0].endswith(".py"):
            name = Path(sys.argv[0]).stem
        else:
            name = "viewer"
    return (directory / f"{name}.html").resolve()


def render_html(
    model_or_points: Any,
    *,
    config: ViewerConfig | None = None,
    title: str | None = None,
    edges: Any = None,
    colors: Any = None,
    scalars: Any = None,
    part_ids: Any = None,
    dynamic: bool = False,
) -> str:
    """Return a complete HTML document for a model or point array.

    ``dynamic=True`` is used by :func:`serve_html` for callback models: the
    page may call ``/api/frame`` to re-run the Python callback.  Exported files
    always use embedded base geometry plus client-side density transforms.
    """

    cfg = config or ViewerConfig()
    model = _as_model(
        model_or_points,
        edges=edges,
        colors=colors,
        scalars=scalars,
        part_ids=part_ids,
    )

    payload = model.to_payload(include_all_levels=False)
    payload, trim_warnings = _fit_payload(payload, cfg.max_payload_bytes)
    payload["warnings"] = list(payload.get("warnings", [])) + trim_warnings
    payload["dynamic"] = bool(dynamic and model.model_fn is not None)
    surface_points = int(cfg.surface_max_points)
    surface_edges = int(cfg.surface_max_edges)
    if model.quality == "max":
        # The dense profile deliberately buys a larger -- but still bounded --
        # browser budget so 4x solid fill finishes instead of bailing out.
        surface_points = max(surface_points, int(cfg.max_surface_max_points))
        surface_edges = max(surface_edges, int(cfg.max_surface_max_edges))
    payload["ui"] = {
        "pointSize": float(cfg.point_size),
        "pointColor": cfg.point_color,
        "edgeColor": cfg.edge_color,
        "background": cfg.background,
        "accent": cfg.accent,
        "initialSpeed": float(cfg.initial_speed),
        "lowSpec": bool(cfg.low_spec),
        "autoLowSpec": bool(cfg.auto_low_spec),
        "autoRotate": bool(cfg.auto_rotate),
        "loop": bool(cfg.loop),
        "warnPoints": int(cfg.warn_points),
        "warnEdges": int(cfg.warn_edges),
        "surfaceFill": bool(cfg.surface_fill),
        "surfaceSmoothing": bool(cfg.surface_smoothing),
        "surfaceMaxPoints": surface_points,
        "surfaceMaxEdges": surface_edges,
        "surfaceSeamBlend": bool(cfg.surface_seam_blend),
        "solidFill": bool(cfg.solid_fill),
        "solidFillMaxK": int(cfg.solid_fill_max_k),
        "solidFillSmoothingPasses": int(cfg.solid_fill_smoothing_passes),
    }

    page_title = title or cfg.title or model.name
    data_json = json.dumps(
        payload, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    replacements = {
        "__PAGE_TITLE__": _html_escape(page_title),
        "__VERSION__": _html_escape(cfg.cdn_version),
        "__PAYLOAD__": data_json,
    }
    pattern = re.compile("|".join(map(re.escape, replacements)))
    return pattern.sub(lambda match: replacements[match.group(0)], _HTML_TEMPLATE)


def _html_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _encoded_size(payload: dict[str, Any]) -> int:
    return len(
        json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
    )


def _fit_payload(
    payload: dict[str, Any], max_bytes: int
) -> tuple[dict[str, Any], list[str]]:
    """Sample animation frames until the embedded base payload fits."""

    if max_bytes <= 0:
        return payload, []
    warnings: list[str] = []
    if _encoded_size(payload) <= max_bytes:
        return payload, warnings

    level = payload["levels"][0]
    original_frames = list(level["frames"])
    original_fps = float(payload["fps"])
    stride = 2
    while _encoded_size(payload) > max_bytes and len(level["frames"]) > 1:
        frames = original_frames[::stride]
        if not frames:
            frames = [original_frames[0]]
        level["frames"] = frames
        payload["frameCount"] = len(frames)
        payload["fps"] = original_fps / stride
        warnings.append(
            f"Timeline sampled every {stride} frames to respect "
            f"max_payload_bytes={max_bytes}."
        )
        if len(frames) <= 1:
            break
        stride *= 2

    if _encoded_size(payload) > max_bytes:
        raise ValueError(
            "Viewer payload exceeds max_payload_bytes even after trimming "
            "frames. Reduce frame_count, lower max_points/max_edges, or raise "
            "ViewerConfig.max_payload_bytes."
        )
    return payload, list(dict.fromkeys(warnings))


def export_html(
    model_or_points: Any,
    path: str | Path | None = None,
    *,
    output_dir: str | Path | None = None,
    config: ViewerConfig | None = None,
    title: str | None = None,
    open_browser: bool = False,
    edges: Any = None,
    colors: Any = None,
    scalars: Any = None,
    part_ids: Any = None,
) -> Path:
    """Write a standalone viewer and return its path.

    If *path* is omitted, the output is named after the running Python file
    (``human_sim.py`` -> ``human_sim.html``) in the current directory, or in
    *output_dir* when supplied.
    """

    destination = (
        Path(path).expanduser().resolve()
        if path is not None
        else default_output_path(output_dir=output_dir)
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    html = render_html(
        model_or_points,
        config=config,
        title=title,
        edges=edges,
        colors=colors,
        scalars=scalars,
        part_ids=part_ids,
    )
    destination.write_text(html, encoding="utf-8")
    if open_browser:
        webbrowser.open(destination.as_uri())
    return destination


def write_viewer_html(path: str | Path, model_or_points: Any, **kwargs: Any) -> Path:
    """Backwards-compatible alias with the path as the first argument."""

    return export_html(model_or_points, path, **kwargs)


@dataclass
class ViewerServer:
    """A running local viewer server; call :meth:`shutdown` when finished."""

    server: ThreadingHTTPServer
    thread: threading.Thread
    url: str
    html: str
    saved_path: Path | None = None
    _closed: bool = field(default=False, repr=False)

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3.0)

    def wait(self) -> None:
        self.thread.join()

    def __enter__(self) -> ViewerServer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.shutdown()


def serve_html(
    model_or_points: Any,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    config: ViewerConfig | None = None,
    title: str | None = None,
    open_browser: bool = False,
    edges: Any = None,
    colors: Any = None,
    scalars: Any = None,
    part_ids: Any = None,
    dynamic: bool | None = None,
    viewer_html: str | None = None,
) -> ViewerServer:
    """Serve a viewer from a background thread and return a server handle.

    ``port=0`` asks the OS for a free port.  For callback models ``dynamic``
    defaults to ``True``: the page can call ``/api/frame?density=â€¦&t=â€¦`` to
    re-run the Python callback.  Use as a context manager or call
    :meth:`ViewerServer.shutdown`.
    """

    model = _as_model(
        model_or_points,
        edges=edges,
        colors=colors,
        scalars=scalars,
        part_ids=part_ids,
    )
    if dynamic is None:
        dynamic = model.model_fn is not None
    dynamic = bool(dynamic and model.model_fn is not None)
    html = (
        viewer_html
        if viewer_html is not None
        else render_html(model, config=config, title=title, dynamic=dynamic)
    )
    body = html.encode()
    evaluation_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/healthz":
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(b"ok")
                return
            if path == "/api/frame" and dynamic:
                self._handle_frame(parsed.query)
                return
            self.send_response(404)
            self.end_headers()

        def _handle_frame(self, query: str) -> None:
            params = parse_qs(query)
            try:
                density = float(params["density"][0])
                t = float(params["t"][0])
                with evaluation_lock:
                    frame = model.evaluate(density, t)
                payload = json.dumps(
                    {
                        "frame": frame.to_payload(include_colors=False),
                        "density": density,
                        "t": t,
                    },
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode()
            except (KeyError, ValueError, TypeError) as exc:
                message = f"invalid evaluation request: {exc}".encode()
                self.send_response(400)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(message)))
                self.end_headers()
                self.wfile.write(message)
                return
            except Exception as exc:  # noqa: BLE001 - report callback failures
                message = f"callback evaluation failed: {exc}".encode()
                self.send_response(500)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(message)))
                self.end_headers()
                self.wfile.write(message)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, int(port)), Handler)
    thread = threading.Thread(
        target=server.serve_forever, name="3ddots-viewer", daemon=True
    )
    thread.start()
    actual_host, actual_port = server.server_address[:2]
    if actual_host in ("0.0.0.0", "::"):
        actual_host = "127.0.0.1"
    url = f"http://{actual_host}:{actual_port}/"
    viewer = ViewerServer(server, thread, url, html)
    if open_browser:
        webbrowser.open(url)
    return viewer


def show(
    model_or_points: Any,
    path: str | Path | None = None,
    *,
    output_dir: str | Path | None = None,
    save: bool = True,
    block: bool = True,
    open_browser: bool = True,
    config: ViewerConfig | None = None,
    title: str | None = None,
    host: str = "127.0.0.1",
    port: int = 0,
    edges: Any = None,
    colors: Any = None,
    scalars: Any = None,
    part_ids: Any = None,
    dynamic: bool = True,
) -> ViewerServer:
    """Live Python mode: save a fallback snapshot, serve, and open a browser.

    Callback models are re-evaluated by the local server when the browser
    changes density or scrubs the timeline.  With ``block=False`` the function
    returns the :class:`ViewerServer` immediately (useful for notebooks/tests);
    otherwise it blocks until Ctrl+C and shuts the server down.
    """

    model = _as_model(
        model_or_points,
        edges=edges,
        colors=colors,
        scalars=scalars,
        part_ids=part_ids,
    )
    # Render once: the same HTML is written as the fallback and served live.
    html = render_html(model, config=config, title=title, dynamic=dynamic)
    saved_path: Path | None = None
    if save:
        destination = (
            Path(path).expanduser().resolve()
            if path is not None
            else default_output_path(output_dir=output_dir)
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(html, encoding="utf-8")
        saved_path = destination
    viewer = serve_html(
        model,
        host=host,
        port=port,
        config=config,
        title=title,
        open_browser=open_browser,
        dynamic=dynamic,
        viewer_html=html,
    )
    viewer.saved_path = saved_path
    if saved_path is not None:
        print(f"[3D DOTS] saved standalone viewer: {saved_path}")
    print(f"[3D DOTS] live viewer: {viewer.url}")
    if block:
        try:
            viewer.wait()
        except KeyboardInterrupt:
            pass
        finally:
            viewer.shutdown()
    return viewer


def open_in_browser(
    model_or_points: Any,
    *,
    config: ViewerConfig | None = None,
    title: str | None = None,
    block: bool = False,
) -> ViewerServer:
    """Open the live viewer without writing a standalone snapshot."""

    return show(
        model_or_points,
        save=False,
        block=block,
        open_browser=True,
        config=config,
        title=title,
    )


# Historical names used by earlier revisions of the package.
serve_viewer = serve_html
generate_viewer_html = render_html


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: ``3ddots-demo`` opens an animated demo."""

    import argparse

    from .demo import orbital_wave

    parser = argparse.ArgumentParser(
        description="Open an interactive connected point-cloud demo."
    )
    parser.add_argument(
        "--no-open", action="store_true", help="do not launch a browser"
    )
    parser.add_argument(
        "--port", type=int, default=0, help="local HTTP port (0 = automatic)"
    )
    parser.add_argument(
        "--frames", type=int, default=36, help="number of animation frames"
    )
    parser.add_argument(
        "--quality",
        choices=("high", "max"),
        default=None,
        help="geometry detail profile",
    )
    parser.add_argument(
        "--low-spec",
        action="store_true",
        help="start with reduced pixel ratio and a smaller budget",
    )
    args = parser.parse_args(argv)
    if args.quality:
        import os

        os.environ["THREEDDOTS_QUALITY"] = args.quality

    model = orbital_wave(frame_count=args.frames)
    viewer = serve_html(
        model,
        port=args.port,
        open_browser=not args.no_open,
        config=ViewerConfig(
            low_spec=args.low_spec,
            title="3D DOTS Â· orbital wave",
        ),
    )
    print(f"Viewer running at {viewer.url}")
    print("Press Ctrl+C to stop.")
    try:
        viewer.wait()
    except KeyboardInterrupt:
        pass
    finally:
        viewer.shutdown()
    return 0


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__PAGE_TITLE__</title>
<style>
  :root {
    --bg: #000000;
    --panel: rgba(5, 5, 5, 0.92);
    --line: #262626;
    --text: #e5e5e5;
    --muted: #8a8a8a;
    --accent: #fafafa;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; height: 100%; overflow: hidden; background: var(--bg); color: var(--text);
    font-family: var(--mono); font-size: 12px; line-height: 1.45;
  }
  #app { position: fixed; inset: 0; }
  canvas { display: block; }
  .panel {
    position: fixed; z-index: 10; background: var(--panel); border: 1px solid var(--line);
    border-radius: 10px; box-shadow: 0 18px 50px rgba(0, 0, 0, .65);
    backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
  }
  #hud {
    top: 14px; left: 14px; width: 322px; max-width: calc(100vw - 28px);
    max-height: calc(100vh - 28px); overflow-y: auto; padding: 14px;
    scrollbar-width: thin; scrollbar-color: #333 #000;
  }
  #hud h1 { margin: 0 0 2px; font-size: 14px; font-weight: 600; letter-spacing: .02em; }
  #hud .sub { color: var(--muted); font-size: 10px; margin-bottom: 11px;
    display: flex; justify-content: space-between; gap: 8px; text-transform: uppercase; letter-spacing: .08em; }
  .stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin: 0 0 12px; }
  .stat { background: #0c0c0c; border: 1px solid #1d1d1d; border-radius: 7px; padding: 6px 7px; min-width: 0; }
  .stat b { display: block; font-size: 12px; font-weight: 600; font-variant-numeric: tabular-nums;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .stat span { color: var(--muted); font-size: 9px; text-transform: uppercase; letter-spacing: .08em; }
  .section-title { color: #a3a3a3; font-size: 10px; text-transform: uppercase; letter-spacing: .12em;
    margin: 14px 0 6px; padding-top: 10px; border-top: 1px solid #1c1c1c; }
  .section-title:first-of-type { border-top: 0; margin-top: 0; padding-top: 0; }
  .control { margin: 8px 0; }
  .control .row { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 4px; }
  .control label, .control .name { font-size: 10px; color: #b3b3b3; letter-spacing: .02em; }
  .control output { color: var(--accent); font-variant-numeric: tabular-nums; font-size: 10px; }
  input[type=range] { width: 100%; accent-color: #d4d4d4; height: 16px; margin: 0; }
  .buttons { display: flex; flex-wrap: wrap; gap: 6px; }
  button { font: inherit; color: var(--text); background: #0d0d0d;
    border: 1px solid #2a2a2a; border-radius: 7px; padding: 6px 10px;
    cursor: pointer; transition: background .15s, border-color .15s, transform .1s; }
  button:hover { background: #1a1a1a; border-color: #4a4a4a; }
  button:active { transform: translateY(1px); }
  button.primary { background: #161616; border-color: #3f3f3f; color: #fafafa; min-width: 82px; }
  button.active { background: #e5e5e5; border-color: #e5e5e5; color: #000; }
  button:disabled { opacity: .35; cursor: not-allowed; }
  .resolution { display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; }
  .resolution button { padding: 5px 0; font-size: 11px; }
  .toggle { display: flex; align-items: center; gap: 7px; color: var(--muted); font-size: 10px;
    cursor: pointer; user-select: none; }
  .toggle input { accent-color: #d4d4d4; }
  .parts { display: flex; flex-direction: column; gap: 4px; }
  .part-row { display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 3px 5px; border-radius: 6px; background: #0a0a0a; border: 1px solid #181818; }
  .part-row span { color: #c9c9c9; font-size: 10px; }
  .part-row input[type=color] { width: 34px; height: 22px; padding: 0; border: 1px solid #333;
    background: #000; border-radius: 4px; cursor: pointer; }
  #partNotice { min-height: 12px; color: #a3a3a3; font-size: 9px; margin-top: 4px; }
  #footer { left: 50%; bottom: 14px; transform: translateX(-50%); padding: 6px 12px;
    color: var(--muted); font-size: 10px; white-space: nowrap; max-width: calc(100vw - 28px);
    overflow: hidden; text-overflow: ellipsis; }
  #footer b { color: #d4d4d4; font-weight: 500; }
  #badges { top: 14px; right: 14px; padding: 7px 10px; display: flex; flex-direction: column;
    gap: 5px; align-items: flex-end; max-width: 300px; }
  .badge { font-size: 9px; border-radius: 999px; padding: 3px 8px;
    border: 1px solid #262626; color: #a3a3a3; background: #0a0a0a; }
  .badge.warn { color: #fbbf24; border-color: rgba(251, 191, 36, .28); background: rgba(251, 191, 36, .06); }
  #empty, #fallback { position: fixed; inset: 0; display: grid; place-items: center; z-index: 20;
    background: rgba(0, 0, 0, .94); text-align: center; padding: 24px; }
  #empty[hidden], #fallback[hidden] { display: none; }
  #empty h2, #fallback h2 { font-size: 15px; margin: 0 0 6px; }
  #empty p, #fallback p { color: var(--muted); margin: 0; max-width: 440px; }
  @media (max-width: 680px) {
    #hud { top: 8px; left: 8px; right: 8px; width: auto; max-height: calc(100vh - 16px); padding: 12px; }
    #badges { display: none; }
    #footer { display: none; }
  }
</style>
</head>
<body>
<div id="app"></div>

<section id="hud" class="panel" aria-label="Viewer controls">
  <h1>__PAGE_TITLE__</h1>
  <div class="sub"><span id="modeLabel">WebGL</span><span id="qualityLabel"></span></div>
  <div class="stats">
    <div class="stat"><b id="pointStat">0</b><span>points</span></div>
    <div class="stat"><b id="edgeStat">0</b><span>edges</span></div>
    <div class="stat"><b id="fpsStat">â€”</b><span>fps</span></div>
  </div>

  <div class="section-title">Resolution</div>
  <div class="control">
    <div class="row"><span class="name">Detail level</span><output id="densityOutput"></output></div>
    <div id="densityButtons" class="resolution"></div>
  </div>

  <div class="section-title">Animation</div>
  <div class="control">
    <div class="row"><span class="name">Timeline</span><output id="timeOutput">0 / 1</output></div>
    <input id="timeline" type="range" min="0" max="1000" step="1" value="0" aria-label="Timeline">
  </div>
  <div class="control">
    <div class="row"><span class="name">Playback speed</span><output id="speedOutput">1.00x</output></div>
    <input id="speed" type="range" min="0.1" max="4" step="0.05" value="1" aria-label="Playback speed">
  </div>
  <div class="buttons">
    <button id="playButton" class="primary" type="button">Pause</button>
    <button id="resetButton" type="button">Reset view</button>
    <button id="stepBack" type="button" title="Previous frame">â—€</button>
    <button id="stepForward" type="button" title="Next frame">â–¶</button>
  </div>
  <div class="row" style="margin-top:10px;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
    <label class="toggle"><input id="showVertices" type="checkbox" checked> Vertices</label>
    <label class="toggle"><input id="lowSpec" type="checkbox"> Low-spec</label>
    <label class="toggle"><input id="loopToggle" type="checkbox"> Loop</label>
  </div>

  <div class="section-title">Part colors</div>
  <div id="partList" class="parts" aria-label="Part colors"></div>
  <div id="partNotice" role="status"></div>
</section>

<aside id="badges" class="panel" aria-label="Performance notices"></aside>
<footer id="footer" class="panel"><b>Drag</b> orbit Â· <b>Scroll</b> zoom Â· <b>Right-drag</b> pan Â· <b>Space</b> play/pause Â· <b>R</b> reset</footer>

<div id="empty" hidden><div><h2>No geometry</h2><p>The model contained no points. Check the callback or input arrays.</p></div></div>
<div id="fallback" hidden><div><h2>Viewer failed to start</h2><p>Three.js could not be loaded from the CDN, or WebGL is unavailable. Check the network connection and browser WebGL support.</p></div></div>

<script type="importmap">
{
  "imports": {
    "three": "https://cdn.jsdelivr.net/npm/three@__VERSION__/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@__VERSION__/examples/jsm/"
  }
}
</script>
<script>
  window.__C3D_READY = false;
  setTimeout(function () {
    if (!window.__C3D_READY) {
      var el = document.getElementById('fallback');
      if (el) el.hidden = false;
    }
  }, 9000);
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const DATA = __PAYLOAD__;
const UI = DATA.ui;
const $ = (id) => document.getElementById(id);
const clamp = (value, lo, hi) => Math.min(hi, Math.max(lo, value));

const app = $('app');
const emptyOverlay = $('empty');
const frameCount = Math.max(1, DATA.frameCount || 1);
const embeddedLevels = Array.isArray(DATA.levels) ? DATA.levels : [];
if (!embeddedLevels.length || !Array.isArray(embeddedLevels[0].frames)) {
  emptyOverlay.hidden = false;
  throw new Error('Viewer payload has no embedded geometry');
}
const embeddedLevel = embeddedLevels[0];
const baseDensity = Number(embeddedLevel.value) || Number(DATA.baseDensity) || 1;
const densityOptions = (Array.isArray(DATA.densityOptions) ? DATA.densityOptions : [1, 2, 4])
  .map(Number)
  .filter((value) => Number.isFinite(value) && value > 0);
let density = Number(DATA.defaultDensity) || baseDensity;
if (!densityOptions.some((value) => Math.abs(value - density) < 1e-9)) density = baseDensity;
const fps = Number(DATA.fps) || 30;
const tStart = Number(DATA.tStart) || 0;
const quality = DATA.quality === 'max' ? 'max' : 'high';
const isMaxProfile = quality === 'max';
/* Budget ceilings for the browser-side density transforms. `max` carries a
   larger (but still finite) allowance so 4x solid fill completes. */
const capPoints = Math.max(4096, Number(UI.surfaceMaxPoints) || 180000);
const capEdges = Math.max(4096, Number(UI.surfaceMaxEdges) || 360000);
const solidFillMaxK = clamp(Number(UI.solidFillMaxK) || 6, 2, 10);
const solidSmoothingPasses = clamp(
  Number(UI.solidFillSmoothingPasses) || 2,
  0,
  4
);
const partCount = Math.max(1, Number(DATA.partCount) || 1);
const liveEnabled = Boolean(DATA.dynamic) && window.location.protocol !== 'file:';

let frameIndex = 0;
let playhead = 0;
let playing = frameCount > 1;
let speed = Number(UI.initialSpeed) || 1;
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
if (reduceMotion) playing = false;
const hardware = navigator.hardwareConcurrency || 8;
const shouldLowSpec = Boolean(UI.lowSpec) || (UI.autoLowSpec && hardware <= 4);

const bounds = DATA.bounds || { center: [0, 0, 0], radius: 1 };
const center = new THREE.Vector3(bounds.center[0], bounds.center[1], bounds.center[2]);
const radius = Math.max(Number(bounds.radius) || 1, 1e-6);

const scene = new THREE.Scene();
scene.background = new THREE.Color(UI.background);

const camera = new THREE.PerspectiveCamera(
  50,
  window.innerWidth / Math.max(1, window.innerHeight),
  radius / 1500,
  radius * 150
);

const renderer = new THREE.WebGLRenderer({
  antialias: !shouldLowSpec,
  powerPreference: 'high-performance',
  alpha: false
});
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, shouldLowSpec ? 1 : 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
app.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.075;
controls.rotateSpeed = 0.8;
controls.zoomSpeed = 0.9;
controls.panSpeed = 0.8;
controls.screenSpacePanning = true;
controls.autoRotate = Boolean(UI.autoRotate);
controls.autoRotateSpeed = 0.55;

const pointMaterial = new THREE.PointsMaterial({
  size: Number(UI.pointSize) * radius,
  sizeAttenuation: true,
  color: 0xffffff,
  vertexColors: true,
  transparent: true,
  opacity: 0.62,
  depthWrite: false
});
const lineMaterial = new THREE.LineBasicMaterial({
  color: 0xffffff,
  vertexColors: true,
  transparent: true,
  opacity: 0.52,
  depthWrite: false,
  blending: THREE.NormalBlending
});

/* One BufferGeometry is shared by both draw calls: positions are unique
   vertices and the index contains edge pairs (plus degenerate pairs for
   isolated vertices). No per-point or per-edge meshes are created. */
let sceneGeometry = new THREE.BufferGeometry();
const pointsObject = new THREE.Points(sceneGeometry, pointMaterial);
const linesObject = new THREE.LineSegments(sceneGeometry, lineMaterial);
pointsObject.frustumCulled = false;
linesObject.frustumCulled = false;
scene.add(linesObject, pointsObject);

const DEFAULT_PART_COLORS = [
  '#5eead4', '#60a5fa', '#f59e0b', '#f472b6', '#a78bfa', '#34d399',
  '#fb7185', '#22d3ee', '#facc15', '#818cf8', '#fb923c', '#4ade80'
];
let partColors = Array.from({ length: partCount }, (_, index) => {
  const fallback = DEFAULT_PART_COLORS[index % DEFAULT_PART_COLORS.length];
  return sanitizeHex((DATA.partColors && DATA.partColors[index]) || fallback, fallback);
});
let partRGB = partColors.map((hex) => new THREE.Color(hex).toArray());

function sanitizeHex(value, fallback) {
  const text = String(value || '').trim().toLowerCase();
  if (!/^#[0-9a-f]{6}$/.test(text)) return fallback;
  let r = parseInt(text.slice(1, 3), 16);
  let g = parseInt(text.slice(3, 5), 16);
  let b = parseInt(text.slice(5, 7), 16);
  if (Math.max(r, g, b) < 64) {
    // Pure/near black disappears against the background. Nudge every channel
    // upward while keeping the selected hue as closely as possible.
    r = Math.max(r, 64);
    g = Math.max(g, 64);
    b = Math.max(b, 64);
  }
  const hex = (n) => n.toString(16).padStart(2, '0');
  return `#${hex(r)}${hex(g)}${hex(b)}`;
}

function decodeBytes(base64) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes;
}
function decodeFloat32(base64, expectedLength) {
  const bytes = decodeBytes(base64);
  if (expectedLength !== undefined && bytes.byteLength !== expectedLength * 4) {
    throw new Error('Float32 payload length mismatch');
  }
  return new Float32Array(bytes.buffer, 0, bytes.byteLength / 4);
}
function decodeUint16(base64, expectedLength) {
  const bytes = decodeBytes(base64);
  if (expectedLength !== undefined && bytes.byteLength !== expectedLength * 2) {
    throw new Error('Uint16 payload length mismatch');
  }
  return new Uint16Array(bytes.buffer, 0, bytes.byteLength / 2);
}
function decodeUint32(base64, expectedLength) {
  const bytes = decodeBytes(base64);
  if (expectedLength !== undefined && bytes.byteLength !== expectedLength * 4) {
    throw new Error('Uint32 payload length mismatch');
  }
  return new Uint32Array(bytes.buffer, 0, bytes.byteLength / 4);
}

function decodeFrame(raw) {
  if (raw._decoded) return raw._decoded;
  const pointCount = Number(raw.pointCount) || 0;
  const edgeCount = Number(raw.edgeCount) || 0;
  const decoded = {
    pointCount,
    edgeCount,
    points: pointCount ? decodeFloat32(raw.points, pointCount * 3) : new Float32Array(0),
    edges: edgeCount ? decodeUint32(raw.edges, edgeCount * 2) : new Uint32Array(0),
    parts: raw.parts ? decodeUint16(raw.parts, pointCount) : null
  };
  raw._decoded = decoded;
  return decoded;
}

function partColorAt(index) {
  const rgb = partRGB[Math.max(0, Math.min(index, partRGB.length - 1))] || partRGB[0];
  return rgb;
}

function colorsForFrame(frame) {
  const count = frame.pointCount;
  const colors = new Float32Array(count * 3);
  const parts = frame.parts;
  for (let i = 0; i < count; i += 1) {
    const rgb = partColorAt(parts ? parts[i] : 0);
    colors[i * 3] = rgb[0];
    colors[i * 3 + 1] = rgb[1];
    colors[i * 3 + 2] = rgb[2];
  }
  // Soften color jumps across stitched part seams. The geometry stays
  // part-addressable; only boundary vertices receive a blended tint.
  const cross = frame.crossNeighbors;
  if (cross && UI.surfaceSeamBlend) {
    for (let i = 0; i < count; i += 1) {
      const neighbours = cross[i];
      if (!neighbours || !neighbours.length) continue;
      let r = 0;
      let g = 0;
      let b = 0;
      const take = Math.min(8, neighbours.length);
      for (let j = 0; j < take; j += 1) {
        const c = partColorAt(parts ? parts[neighbours[j]] : 0);
        r += c[0];
        g += c[1];
        b += c[2];
      }
      const blend = 0.38;
      colors[i * 3] = colors[i * 3] * (1 - blend) + (r / take) * blend;
      colors[i * 3 + 1] = colors[i * 3 + 1] * (1 - blend) + (g / take) * blend;
      colors[i * 3 + 2] = colors[i * 3 + 2] * (1 - blend) + (b / take) * blend;
    }
  }
  return colors;
}

function decimateFrame(frame, factor) {
  const pointCount = frame.pointCount;
  const edgeCount = frame.edgeCount;
  if (factor >= 1 || pointCount === 0) return frame;

  if (edgeCount === 0) {
    const count = Math.max(1, Math.round(pointCount * factor));
    const points = new Float32Array(count * 3);
    const pars = frame.parts ? new Uint16Array(count) : null;
    for (let i = 0; i < count; i += 1) {
      const source = count === 1 ? 0 : Math.round((i * (pointCount - 1)) / (count - 1));
      points.set(frame.points.subarray(source * 3, source * 3 + 3), i * 3);
      if (pars) pars[i] = frame.parts[source];
    }
    return { pointCount: count, edgeCount: 0, points, edges: new Uint32Array(0), parts: pars };
  }

  const target = Math.max(1, Math.round(edgeCount * factor));
  if (target >= edgeCount) return frame;
  const selected = [];
  for (let i = 0; i < target; i += 1) {
    const index = target === 1 ? 0 : Math.round((i * (edgeCount - 1)) / (target - 1));
    if (selected[selected.length - 1] !== index) selected.push(index);
  }
  const used = new Set();
  for (const edgeIndex of selected) {
    used.add(frame.edges[edgeIndex * 2]);
    used.add(frame.edges[edgeIndex * 2 + 1]);
  }
  const keep = Array.from(used).sort((a, b) => a - b);
  const map = new Map();
  keep.forEach((oldIndex, newIndex) => map.set(oldIndex, newIndex));
  const points = new Float32Array(keep.length * 3);
  const pars = frame.parts ? new Uint16Array(keep.length) : null;
  keep.forEach((oldIndex, newIndex) => {
    points.set(frame.points.subarray(oldIndex * 3, oldIndex * 3 + 3), newIndex * 3);
    if (pars) pars[newIndex] = frame.parts[oldIndex];
  });
  const edges = new Uint32Array(selected.length * 2);
  selected.forEach((edgeIndex, outIndex) => {
    edges[outIndex * 2] = map.get(frame.edges[edgeIndex * 2]);
    edges[outIndex * 2 + 1] = map.get(frame.edges[edgeIndex * 2 + 1]);
  });
  return { pointCount: keep.length, edgeCount: selected.length, points, edges, parts: pars };
}

function subdivideFrame(frame, factor) {
  const pointCount = frame.pointCount;
  const edgeCount = frame.edgeCount;
  if (factor <= 1 || edgeCount === 0 || pointCount === 0) return frame;
  /* One subdivision level per doubling of the requested multiplier: 2x splits
     every edge in two, 4x in four.  Nothing else is allowed to add levels --
     "4x" in the UI must mean exactly 4x, or the density buttons and the HUD
     stop describing the geometry that is on screen.  Every new vertex is an
     exact linear interpolation of an existing edge, so subdivision never moves
     the surface: it only samples the same polylines more finely. */
  let levels = Math.max(1, Math.round(Math.log2(factor)));
  const requestedLevels = levels;
  // Hard safety cap: never explode a low-spec browser with a huge 4x mesh.
  while (
    levels > 0 &&
    (pointCount + edgeCount * (2 ** levels - 1) > capPoints ||
      edgeCount * 2 ** levels > capEdges)
  ) {
    levels -= 1;
  }
  if (levels === 0) {
    return { ...frame, densityCapped: true };
  }
  const densityCapped = levels < requestedLevels;
  const segments = 2 ** levels;
  const maxPoints = pointCount + edgeCount * (segments - 1);
  const points = new Float32Array(maxPoints * 3);
  const parts = frame.parts ? new Uint16Array(maxPoints) : null;
  points.set(frame.points.subarray(0, pointCount * 3));
  if (parts) parts.set(frame.parts.subarray(0, pointCount));

  let nextPoint = pointCount;
  const edges = new Uint32Array(edgeCount * segments * 2);
  let cursor = 0;
  const midpointCache = new Map();

  for (let e = 0; e < edgeCount; e += 1) {
    const a = frame.edges[e * 2];
    const b = frame.edges[e * 2 + 1];
    let previous = a;
    for (let step = 1; step < segments; step += 1) {
      const lo = Math.min(a, b);
      const hi = Math.max(a, b);
      const canonicalStep = a <= b ? step : segments - step;
      const key = (lo * pointCount + hi) * segments + canonicalStep;
      let index = midpointCache.get(key);
      if (index === undefined) {
        index = nextPoint;
        nextPoint += 1;
        const t = canonicalStep / segments;
        const p0 = lo * 3;
        const p1 = hi * 3;
        points[index * 3] = frame.points[p0] * (1 - t) + frame.points[p1] * t;
        points[index * 3 + 1] = frame.points[p0 + 1] * (1 - t) + frame.points[p1 + 1] * t;
        points[index * 3 + 2] = frame.points[p0 + 2] * (1 - t) + frame.points[p1 + 2] * t;
        if (parts) parts[index] = frame.parts[lo];
        midpointCache.set(key, index);
      }
      edges[cursor++] = previous;
      edges[cursor++] = index;
      previous = index;
    }
    edges[cursor++] = previous;
    edges[cursor++] = b;
  }

  return {
    pointCount: nextPoint,
    edgeCount: edgeCount * segments,
    points: points.slice(0, nextPoint * 3),
    edges,
    parts: parts ? parts.slice(0, nextPoint) : null,
    originalCount: pointCount,
    densityCapped
  };
}

function buildAdjacency(pointCount, edges) {
  const adjacency = new Array(pointCount);
  for (let i = 0; i < pointCount; i += 1) adjacency[i] = [];
  for (let e = 0; e < edges.length; e += 2) {
    const a = edges[e];
    const b = edges[e + 1];
    adjacency[a].push(b);
    adjacency[b].push(a);
  }
  return adjacency;
}

/* Infer small polygon faces (triangles/quads) from the wireframe. This is a
   library-side topology pass: simulation scripts do not need to emit faces.

   Inference only accepts *proven* cells, because a wrongly inferred cell is
   filled with a flat patch and that patch is indistinguishable from real
   geometry once it is on screen:

   * a triangle needs all three edges (v-a, a-b, b-v) in the graph and a
     non-zero area -- three collinear points are a line, not a face;
   * a quad is the 4-cycle v-a-x-b-v, so all four sides must exist, and it is
     rejected when either diagonal (v-x or a-b) already exists. With a diagonal
     present the cell is two triangles and filling it as a quad would draw the
     patch on top of them;
   * the 4-cycle must be simple: bow-ties (whose opposite sides cross) come
     from pick-any-common-neighbour search and always produce a folded, ugly
     patch, so they are rejected by a turning test in the cell's own plane. */
function findSurfaceFaces(points, pointCount, edges, maxFaces) {
  const adjacency = buildAdjacency(pointCount, edges);
  const neighbourSets = adjacency.map((list) => new Set(list));
  const edgeKeys = new Set();
  for (let e = 0; e < edges.length; e += 2) {
    const a = edges[e];
    const b = edges[e + 1];
    edgeKeys.add(a < b ? a * pointCount + b : b * pointCount + a);
  }
  const hasEdge = (a, b) => edgeKeys.has(a < b ? a * pointCount + b : b * pointCount + a);
  const faces = [];
  const seen = new Set();
  const addFace = (ids) => {
    if (faces.length >= maxFaces) return;
    const key = ids.slice().sort((a, b) => a - b).join(',');
    if (seen.has(key)) return;
    seen.add(key);
    faces.push(ids);
  };

  const degenerate = (a, b, c) => {
    const ax = points[a * 3];
    const ay = points[a * 3 + 1];
    const az = points[a * 3 + 2];
    const ux = points[b * 3] - ax;
    const uy = points[b * 3 + 1] - ay;
    const uz = points[b * 3 + 2] - az;
    const vx = points[c * 3] - ax;
    const vy = points[c * 3 + 1] - ay;
    const vz = points[c * 3 + 2] - az;
    const cx = uy * vz - uz * vy;
    const cy = uz * vx - ux * vz;
    const cz = ux * vy - uy * vx;
    const scale = (ux * ux + uy * uy + uz * uz) * (vx * vx + vy * vy + vz * vz);
    // Area below ~0.1% of the edge lengths is a line, not a face.
    return cx * cx + cy * cy + cz * cz <= scale * 1e-6;
  };

  const qx = new Float64Array(4);
  const qy = new Float64Array(4);
  /* A 4-cycle is simple when the polygon it traces turns consistently in its
     own plane. A bow-tie reverses direction at least once, which no real cell
     does for the small, near-planar cells this pass is meant to fill. */
  const simpleQuad = (i0, i1, i2, i3) => {
    const ids = [i0, i1, i2, i3];
    let nx = 0;
    let ny = 0;
    let nz = 0;
    for (let k = 0; k < 4; k += 1) {
      const a = ids[k] * 3;
      const b = ids[(k + 1) % 4] * 3;
      const c = ids[(k + 2) % 4] * 3;
      const ux = points[b] - points[a];
      const uy = points[b + 1] - points[a + 1];
      const uz = points[b + 2] - points[a + 2];
      const vx = points[c] - points[a];
      const vy = points[c + 1] - points[a + 1];
      const vz = points[c + 2] - points[a + 2];
      nx += uy * vz - uz * vy;
      ny += uz * vx - ux * vz;
      nz += ux * vy - uy * vx;
    }
    const norm = Math.hypot(nx, ny, nz);
    if (!(norm > 1e-12)) return false;
    // Orthonormal in-plane basis: b = normalize(n x u), c = normalize(n x b).
    let ux = 0;
    let uy = 0;
    let uz = 0;
    const ax = Math.abs(nx);
    const ay = Math.abs(ny);
    const az = Math.abs(nz);
    if (ax <= ay && ax <= az) ux = 1;
    else if (ay <= az) uy = 1;
    else uz = 1;
    let bx = uy * nz - uz * ny;
    let by = uz * nx - ux * nz;
    let bz = ux * ny - uy * nx;
    const bl = Math.hypot(bx, by, bz) || 1;
    bx /= bl; by /= bl; bz /= bl;
    let cx = ny * bz - nz * by;
    let cy = nz * bx - nx * bz;
    let cz = nx * by - ny * bx;
    const cl = Math.hypot(cx, cy, cz) || 1;
    cx /= cl; cy /= cl; cz /= cl;
    for (let k = 0; k < 4; k += 1) {
      const o = ids[k] * 3;
      qx[k] = points[o] * bx + points[o + 1] * by + points[o + 2] * bz;
      qy[k] = points[o] * cx + points[o + 1] * cy + points[o + 2] * cz;
    }
    let area = 0;
    for (let k = 0; k < 4; k += 1) {
      const n = (k + 1) % 4;
      area += qx[k] * qy[n] - qx[n] * qy[k];
    }
    if (!(Math.abs(area) > 1e-12)) return false;
    const sign = area > 0 ? 1 : -1;
    const turn = (a, b, c) =>
      (qx[b] - qx[a]) * (qy[c] - qy[a]) - (qy[b] - qy[a]) * (qx[c] - qx[a]);
    let positive = 0;
    let negative = 0;
    for (let k = 0; k < 4; k += 1) {
      const value = turn(k, (k + 1) % 4, (k + 2) % 4);
      if (value > 0) positive += 1;
      else if (value < 0) negative += 1;
    }
    return sign > 0 ? negative === 0 : positive === 0;
  };

  for (let v = 0; v < pointCount && faces.length < maxFaces; v += 1) {
    const neighbours = adjacency[v];
    if (neighbours.length < 2 || neighbours.length > 10) continue;
    for (let i = 0; i < neighbours.length; i += 1) {
      const a = neighbours[i];
      for (let j = i + 1; j < neighbours.length; j += 1) {
        const b = neighbours[j];
        if (hasEdge(a, b)) {
          if (!degenerate(v, a, b)) addFace([v, a, b]);
          continue;
        }
        // A quad has an opposite corner x adjacent to both a and b, and the
        // cycle must not already carry a diagonal.
        let opposite = -1;
        const setA = neighbourSets[a];
        const setB = neighbourSets[b];
        const small = setA.size <= setB.size ? setA : setB;
        const large = small === setA ? setB : setA;
        for (const candidate of small) {
          if (candidate === v || !large.has(candidate)) continue;
          if (hasEdge(v, candidate)) continue;  // two triangles, not a quad
          opposite = candidate;
          break;
        }
        if (opposite < 0) continue;
        if (!simpleQuad(v, a, opposite, b)) continue;
        addFace([v, a, opposite, b]);
      }
    }
  }
  return { faces, adjacency };
}

function addFaceCentroids(frame, faces, maxPoints, maxEdges) {
  if (!faces.length) return frame;
  const extraPoints = [];
  const extraEdges = [];
  const extraParts = frame.parts ? [] : null;
  let pointCount = frame.pointCount;
  let edgeCount = frame.edgeCount;

  for (const face of faces) {
    if (pointCount + 1 > maxPoints || edgeCount + face.length > maxEdges) break;
    let x = 0;
    let y = 0;
    let z = 0;
    for (const corner of face) {
      x += frame.points[corner * 3];
      y += frame.points[corner * 3 + 1];
      z += frame.points[corner * 3 + 2];
    }
    const index = pointCount;
    extraPoints.push(x / face.length, y / face.length, z / face.length);
    if (extraParts) {
      let bestPart = 0;
      let bestCount = -1;
      for (const corner of face) {
        let count = 0;
        for (const other of face) if (frame.parts[other] === frame.parts[corner]) count += 1;
        if (count > bestCount) {
          bestCount = count;
          bestPart = frame.parts[corner];
        }
      }
      extraParts.push(bestPart);
    }
    for (const corner of face) extraEdges.push(corner, index);
    pointCount += 1;
    edgeCount += face.length;
  }
  if (pointCount === frame.pointCount) return frame;

  const points = new Float32Array(pointCount * 3);
  points.set(frame.points);
  points.set(extraPoints, frame.pointCount * 3);
  const edges = new Uint32Array(edgeCount * 2);
  edges.set(frame.edges);
  edges.set(extraEdges, frame.edgeCount * 2);
  let parts = null;
  if (frame.parts) {
    parts = new Uint16Array(pointCount);
    parts.set(frame.parts);
    parts.set(extraParts, frame.pointCount);
  }
  return {
    ...frame,
    pointCount,
    edgeCount,
    points,
    edges,
    parts
  };
}

/* Compact adjacency in flat typed arrays (CSR).  Array-of-arrays adjacency is
   comfortable for a few thousand vertices but allocates one JavaScript array
   per vertex, which turns a 300k-vertex `max` frame into hundreds of
   milliseconds of GC churn. */
function buildCSR(pointCount, edges) {
  const degree = new Int32Array(pointCount);
  for (let e = 0; e < edges.length; e += 2) {
    degree[edges[e]] += 1;
    degree[edges[e + 1]] += 1;
  }
  const offset = new Int32Array(pointCount + 1);
  for (let i = 0; i < pointCount; i += 1) offset[i + 1] = offset[i] + degree[i];
  const cursor = offset.slice(0, pointCount);
  const neighbours = new Int32Array(offset[pointCount]);
  for (let e = 0; e < edges.length; e += 2) {
    const a = edges[e];
    const b = edges[e + 1];
    neighbours[cursor[a]] = b;
    cursor[a] += 1;
    neighbours[cursor[b]] = a;
    cursor[b] += 1;
  }
  return { offset, neighbours };
}

/* Relax only the vertices this pass generated (patch interiors). Vertices that
   came from the simulation are copied verbatim: each one is a sample of the
   real surface, so moving it -- even by a few percent -- changes the model and
   makes the same scene look different at 2x/4x than at 1x. Subdivision
   vertices stay put too: they sit exactly on their source segment and their
   neighbours are collinear, so the Laplacian already leaves them where they
   are. */
function smoothPoints(points, edges, anchorCount, iterations) {
  const pointCount = points.length / 3;
  if (pointCount < 2 || iterations <= 0) return points;
  const anchored = Math.min(Math.max(Math.round(anchorCount) || 0, 0), pointCount);
  if (anchored >= pointCount) return points;
  const { offset, neighbours } = buildCSR(pointCount, edges);
  let current = points;
  for (let iteration = 0; iteration < iterations; iteration += 1) {
    const next = new Float32Array(current.length);
    if (anchored > 0) next.set(current.subarray(0, anchored * 3));
    for (let i = anchored; i < pointCount; i += 1) {
      const start = offset[i];
      const end = offset[i + 1];
      if (end <= start) {
        next[i * 3] = current[i * 3];
        next[i * 3 + 1] = current[i * 3 + 1];
        next[i * 3 + 2] = current[i * 3 + 2];
        continue;
      }
      let x = 0;
      let y = 0;
      let z = 0;
      for (let n = start; n < end; n += 1) {
        const j = neighbours[n];
        x += current[j * 3];
        y += current[j * 3 + 1];
        z += current[j * 3 + 2];
      }
      const inverse = 1 / (end - start);
      const factor = 0.34;
      next[i * 3] = current[i * 3] * (1 - factor) + x * inverse * factor;
      next[i * 3 + 1] = current[i * 3 + 1] * (1 - factor) + y * inverse * factor;
      next[i * 3 + 2] = current[i * 3 + 2] * (1 - factor) + z * inverse * factor;
    }
    current = next;
  }
  return current;
}

/* Hard safety net for the density passes. A generated vertex that leaves the
   base frame's bounding box cannot be a point the simulation produced, so it is
   clamped back into the box. Correct interpolation never trips this; it exists
   so a pathological cell cannot throw spikes far off the model. */
function baseBounds(points, pointCount) {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < pointCount; i += 1) {
    for (let axis = 0; axis < 3; axis += 1) {
      const value = points[i * 3 + axis];
      if (value < min[axis]) min[axis] = value;
      if (value > max[axis]) max[axis] = value;
    }
  }
  return { min, max };
}

function clampGenerated(points, start, bounds) {
  let clamped = 0;
  for (let i = start; i < points.length / 3; i += 1) {
    for (let axis = 0; axis < 3; axis += 1) {
      const value = points[i * 3 + axis];
      if (value < bounds.min[axis]) {
        points[i * 3 + axis] = bounds.min[axis];
        clamped += 1;
      } else if (value > bounds.max[axis]) {
        points[i * 3 + axis] = bounds.max[axis];
        clamped += 1;
      }
    }
  }
  return clamped;
}

/* Stitch nearby boundary vertices belonging to different parts. Part ids stay
   intact; the extra seam edges make the form read as one continuous body.

   A stitch edge is geometry that does not exist at `1x`, so it is only drawn
   where the parts are effectively touching: the gap must be smaller than the
   frame's own edge spacing. A radius-relative threshold would happily bridge a
   real hole between two separate parts and drape a web over the model, which is
   exactly the "shape broke when the point count went up" failure. Spatial cells
   use packed integer keys and only vertices that already touch a foreign part
   are candidates, so the pass stays affordable on dense `max` frames. */
const STITCH_BIAS = 65536;
const STITCH_BASE = 131072;
function stitchCellKey(x, y, z) {
  return ((x + STITCH_BIAS) * STITCH_BASE + (y + STITCH_BIAS)) * STITCH_BASE +
    (z + STITCH_BIAS);
}

function crossPartBoundary(pointCount, edges, parts) {
  const boundary = new Uint8Array(pointCount);
  for (let e = 0; e < edges.length; e += 2) {
    const a = edges[e];
    const b = edges[e + 1];
    if (parts[a] === parts[b]) continue;
    boundary[a] = 1;
    boundary[b] = 1;
  }
  return boundary;
}

function stitchPartSeams(frame, spacing, maxPoints, maxEdges) {
  if (partCount < 2 || !frame.parts) return frame;
  if (frame.pointCount > maxPoints || frame.edgeCount >= maxEdges) return frame;
  const local = Number(spacing);
  const threshold = local > 0 ? local * 0.75 : 1e-6;
  const cellSize = Math.max(threshold, 1e-6);
  const thresholdSq = threshold * threshold;
  /* Only vertices that already touch a foreign part can be stitched, so only
     they are hashed and compared. Hashing every vertex (and building an
     edge-key Set over every edge) made a 250k-vertex frame pay ~500 ms for a
     pass that usually finds nothing: on the reference station the seam search
     was the single most expensive step of the 2x switch. */
  const boundary = crossPartBoundary(frame.pointCount, frame.edges, frame.parts);
  const candidates = [];
  for (let i = 0; i < frame.pointCount; i += 1) {
    if (boundary[i]) candidates.push(i);
  }
  if (!candidates.length) return frame;
  const buckets = new Map();
  for (const i of candidates) {
    const key = stitchCellKey(
      Math.floor(frame.points[i * 3] / cellSize),
      Math.floor(frame.points[i * 3 + 1] / cellSize),
      Math.floor(frame.points[i * 3 + 2] / cellSize)
    );
    const bucket = buckets.get(key);
    if (bucket) bucket.push(i);
    else buckets.set(key, [i]);
  }
  // Duplicate detection only has to cover the edges this pass adds.
  const addedKeys = new Set();
  const extraEdges = [];
  for (const i of candidates) {
    if (frame.edgeCount * 2 + extraEdges.length >= maxEdges * 2) break;
    const px = frame.points[i * 3];
    const py = frame.points[i * 3 + 1];
    const pz = frame.points[i * 3 + 2];
    const cx = Math.floor(px / cellSize);
    const cy = Math.floor(py / cellSize);
    const cz = Math.floor(pz / cellSize);
    let best = -1;
    let bestDistance = thresholdSq;
    for (let dx = -1; dx <= 1; dx += 1) {
      for (let dy = -1; dy <= 1; dy += 1) {
        for (let dz = -1; dz <= 1; dz += 1) {
          const bucket = buckets.get(stitchCellKey(cx + dx, cy + dy, cz + dz));
          if (!bucket) continue;
          for (let k = 0; k < bucket.length; k += 1) {
            const j = bucket[k];
            if (frame.parts[j] === frame.parts[i]) continue;
            const ddx = px - frame.points[j * 3];
            const ddy = py - frame.points[j * 3 + 1];
            const ddz = pz - frame.points[j * 3 + 2];
            const distance = ddx * ddx + ddy * ddy + ddz * ddz;
            if (distance < bestDistance) {
              bestDistance = distance;
              best = j;
            }
          }
        }
      }
    }
    if (best < 0) continue;
    const key = i < best ? i * frame.pointCount + best : best * frame.pointCount + i;
    if (addedKeys.has(key)) continue;
    addedKeys.add(key);
    extraEdges.push(i, best);
  }
  if (!extraEdges.length) return frame;
  const edgeCount = frame.edgeCount + extraEdges.length / 2;
  const edges = new Uint32Array(edgeCount * 2);
  edges.set(frame.edges);
  edges.set(extraEdges, frame.edgeCount * 2);
  return { ...frame, edgeCount, edges };
}

function buildCrossNeighbours(pointCount, edges, parts) {
  if (!parts || partCount < 2) return null;
  const cross = new Array(pointCount).fill(null);
  let any = false;
  for (let e = 0; e < edges.length; e += 2) {
    const a = edges[e];
    const b = edges[e + 1];
    if (parts[a] === parts[b]) continue;
    (cross[a] || (cross[a] = [])).push(b);
    (cross[b] || (cross[b] = [])).push(a);
    any = true;
  }
  return any ? cross : null;
}

function needsSurfacePass(value) {
  if (!(UI.surfaceFill || UI.surfaceSmoothing || UI.solidFill)) return false;
  // `max` solidifies from 2x upwards; `high` keeps its lighter 4x-only pass.
  if (isMaxProfile) return value >= 2 - 1e-9;
  return value >= 4 - 1e-9;
}

/* ------------------------------------------------------------------ *
 * `max` profile: area-based solid surface fill
 *
 * The `high` pass inserts one centroid per inferred cell, which densifies the
 * *edges* but still leaves each cell interior empty.  `max` instead tessellates
 * every inferred triangle/quad into a k x k sub-grid whose spacing matches the
 * subdivided wireframe.  Each sub-cell is bounded on all sides and carries a
 * diagonal, so the surface reads as a continuous solid from any camera angle
 * and no view ray slips between lines.
 * ------------------------------------------------------------------ */

function medianEdgeLength(frame, samples = 4000) {
  const edgeCount = frame.edgeCount;
  if (!edgeCount) return 0;
  const step = Math.max(1, Math.floor(edgeCount / samples));
  const lengths = [];
  for (let e = 0; e < edgeCount; e += step) {
    const a = frame.edges[e * 2] * 3;
    const b = frame.edges[e * 2 + 1] * 3;
    const dx = frame.points[a] - frame.points[b];
    const dy = frame.points[a + 1] - frame.points[b + 1];
    const dz = frame.points[a + 2] - frame.points[b + 2];
    lengths.push(Math.sqrt(dx * dx + dy * dy + dz * dz));
  }
  if (!lengths.length) return 0;
  lengths.sort((x, y) => x - y);
  return lengths[Math.floor(lengths.length / 2)] || 0;
}

function faceEdgeLength(frame, face) {
  let longest = 0;
  for (let i = 0; i < face.length; i += 1) {
    const a = face[i] * 3;
    const b = face[(i + 1) % face.length] * 3;
    const dx = frame.points[a] - frame.points[b];
    const dy = frame.points[a + 1] - frame.points[b + 1];
    const dz = frame.points[a + 2] - frame.points[b + 2];
    const length = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (length > longest) longest = length;
  }
  return longest;
}

function emitQuadPatch(frame, face, k, sink) {
  const p = frame.points;
  const o0 = face[0] * 3;
  const o1 = face[1] * 3;
  const o2 = face[2] * 3;
  const o3 = face[3] * 3;
  const stride = k + 1;
  const ids = new Int32Array(stride * stride);
  /* Patch vertices are appended after the frame's own points, so their global
     index is `sink.base` (frame.pointCount) plus their position in the scratch
     buffer. Mixing the two spaces is what used to wire every patch to the
     first vertices of the model and shred the shape. */
  const pointsStart = sink.base + sink.points.length / 3;
  let added = 0;
  for (let j = 0; j <= k; j += 1) {
    const v = j / k;
    for (let i = 0; i <= k; i += 1) {
      const slot = i + j * stride;
      if (i === 0 && j === 0) { ids[slot] = face[0]; continue; }
      if (i === k && j === 0) { ids[slot] = face[1]; continue; }
      if (i === k && j === k) { ids[slot] = face[2]; continue; }
      if (i === 0 && j === k) { ids[slot] = face[3]; continue; }
      const u = i / k;
      const w0 = (1 - u) * (1 - v);
      const w1 = u * (1 - v);
      const w2 = u * v;
      const w3 = (1 - u) * v;
      sink.points.push(
        p[o0] * w0 + p[o1] * w1 + p[o2] * w2 + p[o3] * w3,
        p[o0 + 1] * w0 + p[o1 + 1] * w1 + p[o2 + 1] * w2 + p[o3 + 1] * w3,
        p[o0 + 2] * w0 + p[o1 + 2] * w1 + p[o2 + 2] * w2 + p[o3 + 2] * w3
      );
      ids[slot] = pointsStart + added;
      added += 1;
      if (sink.parts) sink.parts.push(sink.dominant);
    }
  }
  const e = sink.edges;
  for (let j = 0; j <= k; j += 1) {
    for (let i = 0; i < k; i += 1) {
      e.push(ids[i + j * stride], ids[i + 1 + j * stride]);
    }
  }
  for (let i = 0; i <= k; i += 1) {
    for (let j = 0; j < k; j += 1) {
      e.push(ids[i + j * stride], ids[i + (j + 1) * stride]);
    }
  }
  // One diagonal per sub-cell triangulates the patch so no quad-sized hole can
  // appear when the camera looks straight down a cell.
  for (let j = 0; j < k; j += 1) {
    for (let i = 0; i < k; i += 1) {
      e.push(ids[i + j * stride], ids[i + 1 + (j + 1) * stride]);
    }
  }
}

function emitTriPatch(frame, face, k, sink) {
  const p = frame.points;
  const oa = face[0] * 3;
  const ob = face[1] * 3;
  const oc = face[2] * 3;
  const stride = k + 1;
  const ids = new Int32Array(stride * stride).fill(-1);
  const pointsStart = sink.base + sink.points.length / 3;
  let added = 0;
  for (let j = 0; j <= k; j += 1) {
    for (let i = 0; i <= k - j; i += 1) {
      const slot = i + j * stride;
      if (i === k && j === 0) { ids[slot] = face[0]; continue; }
      if (i === 0 && j === k) { ids[slot] = face[1]; continue; }
      if (i === 0 && j === 0) { ids[slot] = face[2]; continue; }
      const wa = i / k;
      const wb = j / k;
      const wc = 1 - wa - wb;
      sink.points.push(
        p[oa] * wa + p[ob] * wb + p[oc] * wc,
        p[oa + 1] * wa + p[ob + 1] * wb + p[oc + 1] * wc,
        p[oa + 2] * wa + p[ob + 2] * wb + p[oc + 2] * wc
      );
      ids[slot] = pointsStart + added;
      added += 1;
      if (sink.parts) sink.parts.push(sink.dominant);
    }
  }
  const e = sink.edges;
  for (let j = 0; j <= k; j += 1) {
    for (let i = 0; i + j < k; i += 1) {
      e.push(ids[i + j * stride], ids[i + 1 + j * stride]);
    }
  }
  for (let j = 0; j + 0 < k; j += 1) {
    for (let i = 0; i + j < k; i += 1) {
      e.push(ids[i + j * stride], ids[i + (j + 1) * stride]);
    }
  }
}

function fillSurfacePatches(frame, faces, spacing, maxPoints, maxEdges) {
  if (!faces.length || !(spacing > 0) || frame.pointCount === 0) {
    return { frame, patches: 0, capped: false };
  }
  const sink = {
    points: [],
    edges: [],
    parts: frame.parts ? [] : null,
    /* New patch vertices land after the frame's own geometry; emitters need
       this base to emit global indices. */
    base: frame.pointCount,
    dominant: 0
  };
  let patches = 0;
  let capped = false;
  for (let f = 0; f < faces.length; f += 1) {
    const face = faces[f];
    if (face.length !== 3 && face.length !== 4) continue;
    const edgeLength = faceEdgeLength(frame, face);
    if (!(edgeLength > 0)) continue;
    const k = clamp(Math.round(edgeLength / spacing), 2, solidFillMaxK);
    const gridNodes = face.length === 4
      ? (k + 1) * (k + 1)
      : ((k + 1) * (k + 2)) / 2;
    const newPoints = gridNodes - face.length;
    const newEdges = face.length === 4
      ? 2 * k * (k + 1) + k * k
      : (3 * k * (k + 1)) / 2;
    if (frame.pointCount + sink.points.length / 3 + newPoints > maxPoints) {
      capped = true;
      break;
    }
    if (frame.edgeCount + sink.edges.length / 2 + newEdges > maxEdges) {
      capped = true;
      break;
    }
    sink.dominant = frame.parts ? frame.parts[face[0]] : 0;
    if (face.length === 4) emitQuadPatch(frame, face, k, sink);
    else emitTriPatch(frame, face, k, sink);
    patches += 1;
  }
  if (!patches) return { frame, patches: 0, capped };
  const extraPointCount = sink.points.length / 3;
  const pointCount = frame.pointCount + extraPointCount;
  const points = new Float32Array(pointCount * 3);
  points.set(frame.points);
  points.set(sink.points, frame.pointCount * 3);
  const edgeCount = frame.edgeCount + sink.edges.length / 2;
  const edges = new Uint32Array(edgeCount * 2);
  edges.set(frame.edges);
  edges.set(sink.edges, frame.edgeCount * 2);
  let parts = null;
  if (frame.parts) {
    parts = new Uint16Array(pointCount);
    parts.set(frame.parts);
    parts.set(sink.parts, frame.pointCount);
  }
  return {
    frame: { ...frame, pointCount, edgeCount, points, edges, parts },
    patches,
    capped
  };
}

/* Full `max` pipeline for one frame at `ratio` times the base density. */
function solidifyFrame(base, ratio) {
  // Face inference is a neighbourhood walk; it is affordable on a sparse base
  // frame but not on an already-dense live-Python frame. Above the threshold
  // the pass is skipped and the badge reports it, which keeps the UI honest
  // and prevents a multi-second stall after a live scrub.
  const inferenceLimit = 60000;
  const canInfer = UI.surfaceFill && base.pointCount <= inferenceLimit;
  const faces = canInfer
    ? findSurfaceFaces(
        base.points,
        base.pointCount,
        base.edges,
        Math.min(150000, Math.max(20000, base.edgeCount * 8))
      ).faces
    : [];
  let result = subdivideFrame(base, ratio);
  const originalCount = base.pointCount;
  const baseSpacing = medianEdgeLength(base);
  const baseBox = baseBounds(base.points, base.pointCount);
  let patches = 0;
  let fillCapped = UI.surfaceFill && !canInfer;
  if (faces.length && baseSpacing > 0) {
    // Target spacing matches the subdivided wireframe: base edge length
    // divided by the density ratio. Patches therefore blend into the existing
    // line density instead of overshooting the vertex budget.
    const spacing = Math.max(baseSpacing / Math.max(ratio, 1), 1e-9);
    const filled = fillSurfacePatches(result, faces, spacing, capPoints, capEdges);
    result = filled.frame;
    patches = filled.patches;
    fillCapped = filled.capped;
  }
  if (UI.surfaceSmoothing && result.pointCount > originalCount) {
    // Smoothing is O(points x degree) per pass. Above ~220k vertices one pass
    // already relaxes the patch interiors, so skip the second to keep the
    // density switch interactive instead of spending the frame budget on an
    // imperceptible extra pass.
    const passes = result.pointCount > 220000 ? 1 : solidSmoothingPasses;
    result.points = smoothPoints(
      result.points,
      result.edges,
      originalCount,
      passes
    );
  }
  if (result.pointCount > originalCount) {
    result.pointsClamped = clampGenerated(result.points, originalCount, baseBox);
  }
  let stitchSkipped = false;
  if (result.pointCount <= 300000) {
    result = stitchPartSeams(result, baseSpacing, capPoints, capEdges);
  } else {
    // The seam search is a spatial hash over every vertex; past this size it
    // costs more than the visual gain. Report it rather than stalling.
    stitchSkipped = true;
  }
  result.surfacePatches = patches;
  result.surfaceFillCapped = fillCapped;
  result.stitchSkipped = stitchSkipped;
  result.originalCount = originalCount;
  if (stitchSkipped) {
    // Without stitched seams there are no cross-part neighbours to blend, and
    // building the per-vertex neighbour table at this size would cost more
    // than the tint is worth.
    result.crossNeighbors = null;
    result.seamVertices = 0;
  } else {
    result = computeSeams(result);
  }
  result.surfaceApplied = patches > 0;
  return result;
}

function applySurfacePass(frame, value = density) {
  const maxPoints = capPoints;
  const maxEdges = capEdges;
  if (!needsSurfacePass(value) || frame.pointCount === 0) return frame;
  if (frame.pointCount > maxPoints || frame.edgeCount > maxEdges) {
    return { ...frame, surfaceSkipped: true };
  }
  const originalCount = Number.isFinite(frame.originalCount)
    ? frame.originalCount
    : frame.pointCount;
  let result = { ...frame, originalCount };
  if (UI.surfaceSmoothing) {
    result.points = smoothPoints(result.points, result.edges, originalCount, 2);
  }
  if (UI.surfaceFill) {
    const { faces } = findSurfaceFaces(
      result.points,
      result.pointCount,
      result.edges,
      70000
    );
    result.surfaceFaces = faces.length;
    result = addFaceCentroids(result, faces, maxPoints, maxEdges);
    if (UI.surfaceSmoothing && result.pointCount > frame.pointCount) {
      result.points = smoothPoints(result.points, result.edges, originalCount, 1);
    }
    if (result.pointCount > originalCount) {
      const box = baseBounds(result.points, originalCount);
      result.pointsClamped = clampGenerated(result.points, originalCount, box);
    }
  }
  result = stitchPartSeams(result, medianEdgeLength(frame), maxPoints, maxEdges);
  result.crossNeighbors = buildCrossNeighbours(
    result.pointCount,
    result.edges,
    result.parts
  );
  result.seamVertices = result.crossNeighbors
    ? result.crossNeighbors.reduce(
        (total, neighbours) => total + (neighbours ? 1 : 0),
        0
      )
    : 0;
  result.surfaceApplied = true;
  return result;
}

function computeSeams(frame) {
  frame.crossNeighbors = buildCrossNeighbours(
    frame.pointCount,
    frame.edges,
    frame.parts
  );
  frame.seamVertices = frame.crossNeighbors
    ? frame.crossNeighbors.reduce(
        (total, neighbours) => total + (neighbours ? 1 : 0),
        0
      )
    : 0;
  return frame;
}

function finalizeSurface(frame) {
  if (UI.surfaceSmoothing) {
    frame.points = smoothPoints(
      frame.points,
      frame.edges,
      Number.isFinite(frame.originalCount) ? frame.originalCount : frame.pointCount,
      1
    );
  }
  return computeSeams(frame);
}

const frameCache = new Map();
const MAX_CACHE_FRAMES = 120;
const MAX_CACHE_BYTES = 96 * 1024 * 1024;
let cacheBytes = 0;

function frameBytes(frame) {
  return (
    frame.pointCount * 12 +
    frame.edgeCount * 8 +
    (frame.parts ? frame.pointCount * 2 : 0)
  );
}
function trimFrameCache() {
  while (
    frameCache.size > 1 &&
    (frameCache.size > MAX_CACHE_FRAMES || cacheBytes > MAX_CACHE_BYTES)
  ) {
    const oldestKey = frameCache.keys().next().value;
    if (oldestKey === undefined) break;
    const oldest = frameCache.get(oldestKey);
    cacheBytes -= oldest._bytes || 0;
    frameCache.delete(oldestKey);
  }
}
function cacheFrame(key, frame) {
  const existing = frameCache.get(key);
  if (existing) cacheBytes -= existing._bytes || 0;
  frame._bytes = frameBytes(frame);
  cacheBytes += frame._bytes;
  frameCache.set(key, frame);
  trimFrameCache();
}
function clearFrameCache() {
  frameCache.clear();
  cacheBytes = 0;
}
function baseFrame(index) {
  return decodeFrame(embeddedLevel.frames[clamp(Math.round(index), 0, frameCount - 1)]);
}
function frameFor(value, index) {
  if (Math.abs(value - baseDensity) < 1e-9) return baseFrame(index);
  const key = `${value}|${index}`;
  const cached = frameCache.get(key);
  if (cached) return cached;
  const base = baseFrame(index);
  const ratio = value / baseDensity;
  let transformed;
  if (ratio > 1 && isMaxProfile && needsSurfacePass(value)) {
    // `max` (2x/4x): detect cells once on the sparse base frame, subdivide the
    // wireframe, then tessellate the cells to the same final spacing.
    transformed = solidifyFrame(base, ratio);
  } else if (ratio > 1 && needsSurfacePass(value)) {
    // Fill the low-resolution quad/triangle cells first, then subdivide. Doing
    // the face pass before subdivision gives the high-density mesh genuine
    // surface interiors instead of merely longer edge chains.
    const filled = applySurfacePass(base, value);
    transformed = finalizeSurface(subdivideFrame(filled, ratio));
    transformed.surfaceApplied = Boolean(filled.surfaceApplied);
    transformed.surfaceSkipped = Boolean(filled.surfaceSkipped);
    transformed.surfaceFaces = filled.surfaceFaces || 0;
  } else {
    transformed = ratio > 1 ? subdivideFrame(base, ratio) : decimateFrame(base, ratio);
  }
  cacheFrame(key, transformed);
  return transformed;
}

function buildRenderIndex(frame) {
  const pointCount = frame.pointCount;
  const edgeCount = frame.edgeCount;
  if (edgeCount === 0) {
    const index = new Uint32Array(pointCount * 2);
    for (let i = 0; i < pointCount; i += 1) {
      index[i * 2] = i;
      index[i * 2 + 1] = i;
    }
    return index;
  }
  const used = new Uint8Array(pointCount);
  for (let i = 0; i < edgeCount * 2; i += 1) used[frame.edges[i]] = 1;
  let isolated = 0;
  for (let i = 0; i < pointCount; i += 1) if (!used[i]) isolated += 1;
  if (isolated === 0) return frame.edges;
  const index = new Uint32Array((edgeCount + isolated) * 2);
  index.set(frame.edges, 0);
  let cursor = edgeCount * 2;
  for (let i = 0; i < pointCount; i += 1) {
    if (!used[i]) {
      index[cursor++] = i;
      index[cursor++] = i;
    }
  }
  return index;
}

function rebuildGeometry(frame) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(frame.points.slice(), 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colorsForFrame(frame).slice(), 3));
  geometry.setIndex(new THREE.BufferAttribute(buildRenderIndex(frame).slice(), 1));
  sceneGeometry.dispose();
  sceneGeometry = geometry;
  pointsObject.geometry = geometry;
  linesObject.geometry = geometry;
  linesObject.visible = frame.edgeCount > 0;
  currentPointCount = frame.pointCount;
  currentEdgeCount = frame.edgeCount;
}

function updateGeometry(frame) {
  if (frame.pointCount !== currentPointCount || frame.edgeCount !== currentEdgeCount) {
    rebuildGeometry(frame);
    return;
  }
  const renderIndex = buildRenderIndex(frame);
  if (!sceneGeometry.index || sceneGeometry.index.count !== renderIndex.length) {
    rebuildGeometry(frame);
    return;
  }
  const position = sceneGeometry.getAttribute('position');
  position.array.set(frame.points);
  position.needsUpdate = true;
  const color = sceneGeometry.getAttribute('color');
  color.array.set(colorsForFrame(frame));
  color.needsUpdate = true;
  sceneGeometry.index.array.set(renderIndex);
  sceneGeometry.index.needsUpdate = true;
  linesObject.visible = frame.edgeCount > 0;
  currentPointCount = frame.pointCount;
  currentEdgeCount = frame.edgeCount;
}

let currentPointCount = -1;
let currentEdgeCount = -1;
let currentFrame = null;

function recolorCurrent() {
  if (!currentFrame) return;
  const colors = colorsForFrame(currentFrame);
  const color = sceneGeometry.getAttribute('color');
  if (!color || color.count !== currentFrame.pointCount) {
    rebuildGeometry(currentFrame);
    return;
  }
  color.array.set(colors);
  color.needsUpdate = true;
}

let currentSurfaceApplied = false;
let currentSurfaceSkipped = false;
let currentDensityCapped = false;
let currentSurfacePatches = 0;
let currentFillCapped = false;
let currentStitchSkipped = false;

function updateStats() {
  $('pointStat').textContent = currentPointCount.toLocaleString();
  $('edgeStat').textContent = currentEdgeCount.toLocaleString();
  $('densityOutput').textContent = formatDensity(density);
  $('timeOutput').textContent = `${frameIndex + 1} / ${frameCount}`;
  const badges = [];
  badges.push(`${quality} quality`);
  if (liveEnabled) badges.push('live Python');
  if (currentSurfacePatches) {
    badges.push(`solid fill Â· ${currentSurfacePatches.toLocaleString()} cells`);
  } else if (currentSurfaceApplied) {
    badges.push('surface fill + smoothing');
  }
  if (currentFillCapped) badges.push('solid fill capped');
  if (currentStitchSkipped) badges.push('seam stitching skipped');
  if (currentSurfaceSkipped) badges.push('surface pass capped');
  if (currentDensityCapped) badges.push('resolution capped for safety');
  if (currentPointCount > UI.warnPoints || currentEdgeCount > UI.warnEdges) {
    badges.push(`high budget: ${currentPointCount.toLocaleString()} pts`);
  }
  if (UI.lowSpec) badges.push('low-spec');
  if (DATA.warnings && DATA.warnings.length) badges.push(DATA.warnings[DATA.warnings.length - 1]);
  const root = $('badges');
  root.innerHTML = '';
  for (const text of badges) {
    const div = document.createElement('div');
    div.className = 'badge' + (/high budget|sampled|capped/.test(text) ? ' warn' : '');
    div.textContent = text;
    root.appendChild(div);
  }
}

function showFrame(index, force, requestLive) {
  index = clamp(Math.round(index), 0, frameCount - 1);
  if (!force && index === frameIndex && currentPointCount >= 0) {
    $('timeOutput').textContent = `${frameIndex + 1} / ${frameCount}`;
    if (requestLive) scheduleLiveRefresh();
    return;
  }
  frameIndex = index;
  const frame = frameFor(density, frameIndex);
  currentFrame = frame;
  currentSurfaceApplied = Boolean(frame.surfaceApplied);
  currentSurfaceSkipped = Boolean(frame.surfaceSkipped);
  currentDensityCapped = Boolean(frame.densityCapped);
  currentSurfacePatches = Number(frame.surfacePatches) || 0;
  currentFillCapped = Boolean(frame.surfaceFillCapped);
  currentStitchSkipped = Boolean(frame.stitchSkipped);
  if (force || currentPointCount < 0) rebuildGeometry(frame);
  else updateGeometry(frame);
  updatePointScale();
  updateStats();
  const progress = frameCount > 1 ? (frameIndex / (frameCount - 1)) * 1000 : 0;
  $('timeline').value = String(Math.round(progress));
  if (requestLive) scheduleLiveRefresh();
}

function formatDensity(value) {
  return `${Number(value)}x`;
}

function buildDensityButtons() {
  const root = $('densityButtons');
  root.innerHTML = '';
  densityOptions.forEach((value) => {
    const button = document.createElement('button');
    const active = Math.abs(value - density) < 1e-9;
    button.type = 'button';
    button.textContent = formatDensity(value);
    button.className = active ? 'active' : '';
    button.setAttribute('aria-pressed', String(active));
    button.addEventListener('click', () => selectDensity(value));
    root.appendChild(button);
  });
  $('densityOutput').textContent = formatDensity(density);
}

function selectDensity(value) {
  if (Math.abs(value - density) < 1e-9) return;
  density = value;
  clearFrameCache();
  buildDensityButtons();
  showFrame(frameIndex, true, true);
}

function buildPartList() {
  const root = $('partList');
  root.innerHTML = '';
  for (let index = 0; index < partCount; index += 1) {
    const row = document.createElement('div');
    row.className = 'part-row';
    const label = document.createElement('span');
    label.textContent = `Part ${index + 1}`;
    const input = document.createElement('input');
    input.type = 'color';
    input.value = partColors[index];
    input.setAttribute('aria-label', `Color for part ${index + 1}`);
    input.addEventListener('input', () => setPartColor(index, input.value, input));
    row.append(label, input);
    root.appendChild(row);
  }
}

let partNoticeTimer = 0;
function setPartColor(index, value, input) {
  const safe = sanitizeHex(value, partColors[index]);
  input.value = safe;
  if (safe !== String(value).toLowerCase()) {
    $('partNotice').textContent = 'Black is reserved for the background; color nudged.';
    window.clearTimeout(partNoticeTimer);
    partNoticeTimer = window.setTimeout(() => { $('partNotice').textContent = ''; }, 2400);
  }
  partColors[index] = safe;
  partRGB[index] = new THREE.Color(safe).toArray();
  recolorCurrent();
}

function setPlaying(next) {
  if (frameCount <= 1) next = false;
  playing = next;
  $('playButton').textContent = playing ? 'Pause' : 'Play';
  $('playButton').disabled = frameCount <= 1;
}

function resetView() {
  const dir = new THREE.Vector3(1.25, 0.9, 1.85).normalize();
  camera.position.copy(center).addScaledVector(dir, radius * 2.8);
  camera.near = Math.max(radius / 1500, 0.00001);
  camera.far = Math.max(radius * 200, 100);
  camera.updateProjectionMatrix();
  controls.target.copy(center);
  controls.update();
}

/* Vertex markers are a fixed world size, so a denser frame packs more of them
   into the same screen area until they merge into a bright fog that hides the
   lines underneath. Shrinking and fading them with the density keeps the
   silhouette readable and makes 4x look like a denser version of 1x instead of
   a different, blotchy object. */
function markerScale() {
  const ratio = Math.max(density / Math.max(baseDensity, 1e-9), 1);
  return clamp(1 / Math.sqrt(ratio), 0.32, 1);
}

function updatePointScale() {
  const scale = markerScale();
  pointMaterial.size =
    Number(UI.pointSize) * radius * (UI.lowSpec ? 1.35 : 1) * scale;
  pointMaterial.opacity = clamp(0.62 * (0.55 + 0.45 * scale), 0.3, 0.62);
}

function applyLowSpec(enabled) {
  UI.lowSpec = Boolean(enabled);
  $('lowSpec').checked = UI.lowSpec;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, UI.lowSpec ? 1 : 2));
  updatePointScale();
  updateStats();
}

let liveTimer = 0;
let liveRequest = 0;
function scheduleLiveRefresh() {
  if (!liveEnabled) return;
  window.clearTimeout(liveTimer);
  liveTimer = window.setTimeout(refreshFromPython, 70);
}

async function refreshFromPython() {
  if (!liveEnabled) return;
  const token = ++liveRequest;
  const wantedDensity = density;
  const wantedFrame = frameIndex;
  try {
    const params = new URLSearchParams({
      density: String(wantedDensity),
      t: String(tStart + wantedFrame / fps)
    });
    const response = await fetch(`/api/frame?${params.toString()}`, { cache: 'no-store' });
    if (!response.ok) return;
    const result = await response.json();
    if (!result.frame) return;
    let decoded = decodeFrame(result.frame);
    if (isMaxProfile && (UI.surfaceFill || UI.surfaceSmoothing)) {
      // Python already returned exact geometry at this density, so the browser
      // only runs the solid fill/smoothing pass on top -- no subdivision.
      decoded = solidifyFrame({ ...decoded, originalCount: decoded.pointCount }, 1);
    } else if (needsSurfacePass(wantedDensity)) {
      decoded = applySurfacePass(
        { ...decoded, originalCount: decoded.pointCount },
        wantedDensity
      );
    }
    cacheFrame(`${wantedDensity}|${wantedFrame}`, decoded);
    if (token !== liveRequest) return;
    if (Math.abs(density - wantedDensity) > 1e-9 || frameIndex !== wantedFrame) return;
    DATA.warnings = [`live Python Â· ${formatDensity(wantedDensity)}`];
    currentSurfaceApplied = Boolean(decoded.surfaceApplied);
    currentSurfaceSkipped = Boolean(decoded.surfaceSkipped);
    currentDensityCapped = Boolean(decoded.densityCapped);
    currentSurfacePatches = Number(decoded.surfacePatches) || 0;
    currentFillCapped = Boolean(decoded.surfaceFillCapped);
    currentStitchSkipped = Boolean(decoded.stitchSkipped);
    if (decoded.pointCount !== currentPointCount || decoded.edgeCount !== currentEdgeCount) {
      currentFrame = decoded;
      rebuildGeometry(decoded);
    } else {
      currentFrame = decoded;
      updateGeometry(decoded);
    }
    updateStats();
  } catch (error) {
    console.debug('Live Python re-evaluation unavailable:', error);
  }
}

$('timeline').addEventListener('input', (event) => {
  const value = Number(event.target.value) / 1000;
  playhead = value * (frameCount - 1);
  setPlaying(false);
  showFrame(playhead, false, true);
});
$('speed').addEventListener('input', (event) => {
  speed = Number(event.target.value);
  $('speedOutput').textContent = `${speed.toFixed(2)}x`;
});
$('playButton').addEventListener('click', () => setPlaying(!playing));
$('resetButton').addEventListener('click', resetView);
$('stepBack').addEventListener('click', () => {
  setPlaying(false);
  playhead = clamp(frameIndex - 1, 0, frameCount - 1);
  showFrame(playhead, false, true);
});
$('stepForward').addEventListener('click', () => {
  setPlaying(false);
  playhead = clamp(frameIndex + 1, 0, frameCount - 1);
  showFrame(playhead, false, true);
});
$('showVertices').addEventListener('change', (event) => {
  pointsObject.visible = event.target.checked;
});
$('lowSpec').addEventListener('change', (event) => applyLowSpec(event.target.checked));
$('loopToggle').addEventListener('change', (event) => { UI.loop = event.target.checked; });

window.addEventListener('keydown', (event) => {
  if (event.target instanceof HTMLInputElement) return;
  if (event.code === 'Space') {
    event.preventDefault();
    setPlaying(!playing);
  } else if (event.key === 'r' || event.key === 'R') {
    resetView();
  } else if (event.key === 'ArrowLeft') {
    setPlaying(false);
    playhead = clamp(frameIndex - 1, 0, frameCount - 1);
    showFrame(playhead, false, true);
  } else if (event.key === 'ArrowRight') {
    setPlaying(false);
    playhead = clamp(frameIndex + 1, 0, frameCount - 1);
    showFrame(playhead, false, true);
  }
});

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / Math.max(1, window.innerHeight);
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

$('modeLabel').textContent = liveEnabled ? 'WebGL Â· live Python' : 'WebGL Â· export';
$('qualityLabel').textContent = `${quality} quality`;
const initialFrame = frameFor(density, 0);
if (!initialFrame || !initialFrame.pointCount) emptyOverlay.hidden = false;
buildDensityButtons();
buildPartList();
resetView();
showFrame(0, true, false);
applyLowSpec(shouldLowSpec);
$('speed').value = String(speed);
$('speedOutput').textContent = `${speed.toFixed(2)}x`;
$('loopToggle').checked = Boolean(UI.loop);
setPlaying(playing);
window.__C3D_READY = true;

window.__C3D_VIEWER = {
  get renderer() { return renderer; },
  get scene() { return scene; },
  get camera() { return camera; },
  get points() { return pointsObject; },
  get lines() { return linesObject; },
  get geometry() { return sceneGeometry; },
  get density() { return density; },
  get frameIndex() { return frameIndex; },
  get counts() { return { points: currentPointCount, edges: currentEdgeCount }; },
  get surface() {
    return {
      applied: currentSurfaceApplied,
      skipped: currentSurfaceSkipped,
      faces: currentFrame ? currentFrame.surfaceFaces || 0 : 0,
      patches: currentSurfacePatches,
      fillCapped: currentFillCapped,
      stitchSkipped: currentStitchSkipped,
      seams: currentFrame ? currentFrame.seamVertices || 0 : 0,
      densityCapped: currentDensityCapped
    };
  },
  get partColors() { return partColors.slice(); },
  /* Programmatic controls used by the headless screenshot / FPS probe. */
  setDensity(value) {
    const next = Number(value);
    if (!Number.isFinite(next) || next <= 0) return false;
    if (!densityOptions.some((option) => Math.abs(option - next) < 1e-9)) return false;
    selectDensity(next);
    return true;
  },
  setFrame(index) {
    setPlaying(false);
    playhead = clamp(Math.round(index), 0, frameCount - 1);
    showFrame(playhead, false, false);
    return frameIndex;
  },
  setPlaying(next) { setPlaying(Boolean(next)); },
  get fps() { return fpsSmoothed; },
  setPartColor(index, value) {
    const input = $('partList').querySelectorAll('input[type=color]')[index];
    if (input) { input.value = value; setPartColor(index, value, input); }
  }
};

let lastTime = performance.now();
let fpsSmoothed = 0;
let fpsFrames = 0;
let fpsElapsed = 0;

function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(Math.max((now - lastTime) / 1000, 0), 0.1);
  lastTime = now;

  fpsFrames += 1;
  fpsElapsed += dt;
  if (fpsElapsed >= 0.45) {
    const measured = fpsFrames / fpsElapsed;
    fpsSmoothed = fpsSmoothed ? fpsSmoothed * 0.6 + measured * 0.4 : measured;
    $('fpsStat').textContent = String(Math.round(fpsSmoothed));
    fpsFrames = 0;
    fpsElapsed = 0;
  }

  if (playing && frameCount > 1) {
    playhead += dt * fps * speed;
    if (playhead >= frameCount - 1) {
      if (UI.loop) playhead = playhead % (frameCount - 1);
      else {
        playhead = frameCount - 1;
        setPlaying(false);
      }
    }
    const nextIndex = clamp(Math.floor(playhead), 0, frameCount - 1);
    if (nextIndex !== frameIndex) showFrame(nextIndex, false, false);
    else $('timeOutput').textContent = `${frameIndex + 1} / ${frameCount}`;
    $('timeline').value = String(Math.round((playhead / (frameCount - 1)) * 1000));
  }

  controls.update();
  renderer.render(scene, camera);
}
requestAnimationFrame(animate);
</script>
</body>
</html>
"""
