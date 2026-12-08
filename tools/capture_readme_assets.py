"""Capture the screenshots embedded in ``README.md``.

Renders real WebGL output in headless Chrome (via ``tools/viewer_probe.mjs``),
then composes a labelled ``high`` vs ``max`` comparison so the difference in
surface density is visible rather than merely asserted.

Usage (from the repository root):

    python tools/capture_readme_assets.py
    python tools/capture_readme_assets.py --port orbital_cluster --frames 24

Outputs, all under ``assets/``:

* ``viewer-station.png``        - the orbital-assembly stress scene at max 4x
* ``quality-high-vs-max.png``   - the same camera, high 4x vs max 4x, labelled
* ``viewer-<port>.png``         - optional hero shot of an adapted upstream port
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


def run_probe(html: Path, png: Path, *, density: float, width: int, height: int) -> dict:
    node = shutil.which("node")
    if node is None:
        raise SystemExit("node is required for the headless capture")
    completed = subprocess.run(
        [
            node,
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
    shutil.copyfile(OUTPUT / "readme_station_max.png", ASSETS / "viewer-station.png")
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


def capture_port(module: str, frames: int, width: int, height: int) -> dict | None:
    try:
        from registry import load_ports  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - optional
        print(f"ports unavailable: {exc}")
        return None
    ports, errors = load_ports()
    chosen = [port for port in ports if port.module == module]
    if not chosen:
        print(f"port {module!r} unavailable: {errors.get(module, 'not found')}")
        return None
    from threeddots import ConnectedModel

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
        quality="max",
        name=port.title,
        metadata={"upstream": port.upstream, "license": port.license},
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    html = OUTPUT / f"readme_{module}.html"
    png = OUTPUT / f"readme_{module}.png"
    export_html(model, html, title=port.title)
    print(
        f"built {module}: {model.point_count:,} points / {model.edge_count:,} edges"
    )
    metrics = run_probe(html, png, density=4.0, width=width, height=height)
    shutil.copyfile(png, ASSETS / f"viewer-{module}.png")
    print(
        f"  captured {module} 4x: {metrics['counts']['points']:,} pts · "
        f"{metrics['fps']} fps · coverage "
        f"{metrics.get('coverage', {}).get('coveragePct')}%"
    )
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=18)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=760)
    parser.add_argument("--port", default="")
    parser.add_argument("--no-station", action="store_true")
    args = parser.parse_args(argv)
    ASSETS.mkdir(exist_ok=True)

    record: dict[str, object] = {"frames": args.frames}
    if not args.no_station:
        station = capture_station(args.frames, args.width, args.height)
        record["station"] = station
        coverage = {
            quality: station[quality].get("coverage", {}) for quality in station
        }
        compose_comparison(
            Path(station["high"]["png"]),
            Path(station["max"]["png"]),
            ASSETS / "quality-high-vs-max.png",
            left_label="high · 4x",
            right_label="max · 4x",
            left_note=(
                f"{station['high']['counts']['points']:,} pts · "
                f"{station['high']['counts']['edges']:,} edges · "
                f"{coverage['high'].get('coveragePct', 'n/a')}% fill · "
                f"{station['high']['fps']} fps"
            ),
            right_note=(
                f"{station['max']['counts']['points']:,} pts · "
                f"{station['max']['counts']['edges']:,} edges · "
                f"{coverage['max'].get('coveragePct', 'n/a')}% fill · "
                f"{station['max']['fps']} fps"
            ),
        )
    if args.port:
        record["port"] = capture_port(args.port, args.frames, args.width, args.height)

    (ROOT / "assets" / "capture-metrics.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
