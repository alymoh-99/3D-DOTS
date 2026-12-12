"""Capture the screenshots embedded in ``README.md``.

Renders real WebGL output in headless Chrome (via ``tools/viewer_probe.mjs``),
then composes a labelled ``high`` vs ``max`` comparison so the difference in
cell fill is visible rather than merely asserted.  Each capture is also run
through ``tools/shape_probe.mjs`` so the recorded metrics prove that the 2x/4x
frames preserve the base shape.

Usage (from the repository root):

    python tools/capture_readme_assets.py
    python tools/capture_readme_assets.py --compare constellation --port constellation
    python tools/capture_readme_assets.py --frames 24

Outputs, all under ``assets/``:

* ``viewer-station.png``        - the orbital-assembly stress scene at max 4x
* ``quality-high-vs-max.png``   - high 4x vs max 4x on ``--compare``
* ``viewer-<port>.png``         - optional hero shot of an adapted upstream port

The comparison defaults to the station, but the station is mostly open rings and
struts, so its cells are few.  A surface-heavy scene (the ``constellation``
graticule) shows what ``max`` is for; the same comparison on the station shows
that nothing is invented where there is nothing to fill.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "examples" / "stress_test", ROOT / "examples" / "upstream"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from threeddots import export_html  # noqa: E402

ASSETS = ROOT / "assets"
OUTPUT = ROOT / "examples" / "stress_test" / "output"
PROBE = ROOT / "tools" / "viewer_probe.mjs"
SHAPE_PROBE = ROOT / "tools" / "shape_probe.mjs"


def _node() -> str:
    node = shutil.which("node")
    if node is None:
        raise SystemExit("node is required for the headless capture")
    return node


def run_probe(html: Path, png: Path, *, density: float, width: int, height: int) -> dict:
    completed = subprocess.run(
        [
            _node(),
            str(PROBE),
            "--url",
            html.resolve().as_uri(),
            "--density",
            str(density),
            "--out",
            str(png),
            "--width",
            str(width),
            "--height",
            str(height),
            "--measure",
            "1200",
            "--settle",
            "900",
        ],
        capture_output=True,
        text=True,
        timeout=420,
    )
    text = completed.stdout.strip()
    if not text:
        raise SystemExit(f"probe failed: {completed.stderr.strip()[:600]}")
    metrics = json.loads(text)
    if not metrics.get("ok"):
        raise SystemExit(f"probe failed: {metrics.get('errors')}")
    return metrics


def run_shape_probe(html: Path, *, width: int, height: int) -> dict:
    """Verify that 2x/4x preserve the 1x shape, and record the numbers."""
    completed = subprocess.run(
        [
            _node(),
            str(SHAPE_PROBE),
            "--url",
            html.resolve().as_uri(),
            "--densities",
            "1,2,4",
            "--width",
            str(width),
            "--height",
            str(height),
            "--settle",
            "300",
        ],
        capture_output=True,
        text=True,
        timeout=420,
    )
    text = completed.stdout.strip()
    if not text:
        raise SystemExit(f"shape probe failed: {completed.stderr.strip()[:600]}")
    metrics = json.loads(text)
    if not metrics.get("ok"):
        raise SystemExit(f"shape probe failed: {metrics.get('errors')}")
    for density, entry in metrics["densities"].items():
        print(
            f"  shape {density}x: {entry['geom']['pointCount']:,} pts · "
            f"stray {entry['strayEdges']} · spill {entry['spillPct']}% · "
            f"bbox {entry['bboxDevPct']}%"
        )
    return metrics


def build_station(quality: str, frames: int):
    from stress_sim.adapter import build_model
    from stress_sim.config import SceneConfig

    config = SceneConfig(frame_count=frames, quality=quality)
    # ``build_model`` returns the StressModel wrapper; the viewer wants the
    # underlying ConnectedModel.
    return build_model(config, quality=quality).model


def capture_station(frames: int, width: int, height: int) -> dict[str, dict]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, dict] = {}
    for quality in ("high", "max"):
        html = OUTPUT / f"readme_station_{quality}.html"
        png = OUTPUT / f"readme_station_{quality}.png"
        model = build_station(quality, frames)
        export_html(model, html, title=f"Orbital Assembly · {quality} quality")
        print(
            f"built {quality}: {model.point_count:,} points / "
            f"{model.edge_count:,} edges / {model.part_count} parts"
        )
        metrics[quality] = run_probe(
            html, png, density=4.0, width=width, height=height
        )
        metrics[quality]["html"] = str(html)
        metrics[quality]["png"] = str(png)
        print(
            f"  captured {quality} 4x: {metrics[quality]['counts']['points']:,} pts / "
            f"{metrics[quality]['counts']['edges']:,} edges · "
            f"{metrics[quality]['fps']} fps · "
            f"coverage {metrics[quality].get('coverage', {}).get('coveragePct')}%"
        )
        metrics[quality]["shape"] = run_shape_probe(html, width=width, height=height)
    shutil.copyfile(OUTPUT / "readme_station_max.png", ASSETS / "viewer-station.png")
    return metrics


def build_port(module: str, quality: str, frames: int):
    from registry import load_ports  # type: ignore[import-not-found]
    from threeddots import ConnectedModel

    ports, errors = load_ports()
    chosen = [port for port in ports if port.module == module]
    if not chosen:
        raise SystemExit(f"port {module!r} unavailable: {errors.get(module, 'not found')}")
    port = chosen[0]
    if port.warm is not None:
        try:
            port.warm(4.0)
        except Exception:
            pass
    model = ConnectedModel.from_callback(
        port.model_fn,
        frame_count=max(2, min(frames, port.frame_count)),
        fps=port.fps,
        quality=quality,
        name=port.title,
        metadata={"upstream": port.upstream, "license": port.license},
    )
    return port, model


def capture_port_pair(
    module: str, frames: int, width: int, height: int
) -> dict[str, dict]:
    """Capture the same port at `high` and `max` for the comparison image."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, dict] = {}
    for quality in ("high", "max"):
        html = OUTPUT / f"readme_{module}_{quality}.html"
        png = OUTPUT / f"readme_{module}_{quality}.png"
        port, model = build_port(module, quality, frames)
        export_html(model, html, title=f"{port.title} · {quality}")
        print(
            f"built {module} {quality}: {model.point_count:,} points / "
            f"{model.edge_count:,} edges"
        )
        metrics[quality] = run_probe(
            html, png, density=4.0, width=width, height=height
        )
        metrics[quality]["html"] = str(html)
        metrics[quality]["png"] = str(png)
        print(
            f"  captured {module} {quality} 4x: "
            f"{metrics[quality]['counts']['points']:,} pts / "
            f"{metrics[quality]['counts']['edges']:,} edges · "
            f"{metrics[quality]['fps']} fps · "
            f"coverage {metrics[quality].get('coverage', {}).get('coveragePct')}%"
        )
        metrics[quality]["shape"] = run_shape_probe(html, width=width, height=height)
    shutil.copyfile(
        OUTPUT / f"readme_{module}_max.png", ASSETS / f"viewer-{module}.png"
    )
    return metrics


def compose_comparison(
    left: Path,
    right: Path,
    destination: Path,
    *,
    left_label: str,
    right_label: str,
    left_note: str = "",
    right_note: str = "",
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    images = [Image.open(left).convert("RGB"), Image.open(right).convert("RGB")]
    height = min(image.height for image in images)
    images = [image.crop((0, 0, image.width, height)) for image in images]
    bar = 74
    gap = 8
    width = images[0].width + images[1].width + gap
    canvas = Image.new("RGB", (width, height + bar), (10, 10, 10))
    canvas.paste(images[0], (0, bar))
    canvas.paste(images[1], (images[0].width + gap, bar))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=34)
        small = ImageFont.load_default(size=22)
    except TypeError:  # Pillow < 10
        font = ImageFont.load_default()
        small = font
    draw.text((18, 16), left_label, fill=(245, 245, 245), font=font)
    draw.text((18, 52), left_note, fill=(150, 150, 150), font=small)
    x = images[0].width + gap + 18
    draw.text((x, 16), right_label, fill=(250, 250, 250), font=font)
    draw.text((x, 52), right_note, fill=(150, 150, 150), font=small)
    draw.line([(0, bar - 1), (width, bar - 1)], fill=(38, 38, 38), width=1)
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, optimize=True)
    print(f"composed {destination} ({destination.stat().st_size / 1024:,.0f} KiB)")


def _note(entry: dict) -> str:
    coverage = entry.get("coverage", {})
    shape = entry.get("shape")
    clean = ""
    if shape is not None:
        clean = " · shape preserved" if shape.get("preservesShape") else " · SHAPE DRIFT"
    return (
        f"{entry['counts']['points']:,} pts · "
        f"{entry['counts']['edges']:,} edges · "
        f"{coverage.get('coveragePct', 'n/a')}% fill · "
        f"{entry['fps']} fps{clean}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=18)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=760)
    parser.add_argument("--port", default="")
    parser.add_argument(
        "--compare",
        default="station",
        help="scene for the high-vs-max image: 'station' or an upstream port module",
    )
    parser.add_argument("--no-station", action="store_true")
    args = parser.parse_args(argv)
    ASSETS.mkdir(exist_ok=True)

    record: dict[str, object] = {"frames": args.frames}
    compare = args.compare.strip().lower()

    station: dict[str, dict] | None = None
    if compare in ("", "station") or not args.no_station:
        station = capture_station(args.frames, args.width, args.height)
        record["station"] = station

    if compare in ("", "station"):
        scene = station
        scene_name = "station"
    else:
        pair = capture_port_pair(compare, args.frames, args.width, args.height)
        record["compare"] = {"scene": compare, **pair}
        scene = pair
        scene_name = compare
    assert scene is not None

    compose_comparison(
        Path(scene["high"]["png"]),
        Path(scene["max"]["png"]),
        ASSETS / "quality-high-vs-max.png",
        left_label=f"high · {scene_name} · 4x",
        right_label=f"max · {scene_name} · 4x",
        left_note=_note(scene["high"]),
        right_note=_note(scene["max"]),
    )

    if args.port:
        capture_port_pair(args.port, args.frames, args.width, args.height)

    (ROOT / "assets" / "capture-metrics.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
