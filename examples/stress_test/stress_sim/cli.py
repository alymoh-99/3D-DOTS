"""Command line entry point for the orbital assembly stress test."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .adapter import build_model, validate_geometry
from .benchmark import (
    benchmark_matrix,
    benchmark_model,
    check_budget,
    format_table,
    quality_ratio,
)
from .config import DEFAULT_FPS, DEFAULT_FRAMES, SceneConfig, resolve_quality
from .monitor import (
    ResourceMonitor,
    format_report,
    hardware_header,
    query_gpu,
)
from .parts import PART_DESCRIPTIONS, PART_NAMES, Part
from .scene import StationScene

# ``examples/stress_test/stress_sim/cli.py`` -> repository root is parents[3].
REPO_ROOT = Path(__file__).resolve().parents[3]
PROBE_SCRIPT = REPO_ROOT / "tools" / "viewer_probe.mjs"


def _quality(value: str | None) -> str:
    if value:
        return resolve_quality(value)
    return resolve_quality(os.environ.get("THREEDDOTS_QUALITY") or "high")


def _print_parts() -> None:
    print("station parts:")
    for index, part in enumerate(Part):
        print(f"  Part {index + 1:>2}: {PART_NAMES[index]:<14} - {PART_DESCRIPTIONS[part]}")


def _build(args: argparse.Namespace) -> tuple[SceneConfig, str]:
    quality = _quality(args.quality)
    config = SceneConfig(
        frame_count=max(1, int(args.frames)),
        fps=float(args.fps),
        quality=quality,
        resolution=float(args.resolution),
        seed=int(args.seed),
        animate=not args.static,
        include_connectors=not args.no_connectors,
        include_micro_details=not args.no_micro_details,
    )
    return config, quality


def command_validate(args: argparse.Namespace) -> int:
    scene = StationScene(_build(args)[0])
    report = validate_geometry(scene)
    print("validation: OK")
    for key in ("low", "mid", "high", "max"):
        summary = report[key]
        print(
            f"  {key:<4} points={summary['points']:>7,} edges={summary['edges']:>7,} "
            f"build_ms={summary['build_ms']:>7.2f}"
        )
    print(f"  parts={len(report['parts'])}")
    _print_parts()
    return 0


def command_benchmark(args: argparse.Namespace) -> int:
    qualities = ("high", "max") if args.quality is None else (_quality(args.quality),)
    rows = benchmark_matrix(
        resolutions=args.bench_resolutions,
        qualities=qualities,
        frames=max(1, args.frames),
    )
    print("geometry stress matrix (one frame per row):")
    print(format_table(rows))
    issues = check_budget(rows)
    if issues:
        print("\nbudget issues:")
        for issue in issues:
            print(f"  - {issue}")
    ratio = quality_ratio(rows, 4.0)
    if ratio == ratio:  # not NaN
        print(f"\nmax/high point ratio at 4x: {ratio:.3f}")
    print("\nbase model build:")
    for quality in qualities:
        result = benchmark_model(
            SceneConfig(frame_count=min(12, max(1, args.frames)), quality=quality),
            quality=quality,
        )
        print(
            f"  {quality:<6} frames={result.frames:>3} points={result.base_points:>7,} "
            f"edges={result.base_edges:>7,} base~{result.base_estimated_mib:>6.2f} MiB "
            f"build={result.model_seconds:>6.2f}s"
        )
        if result.warnings:
            print(f"    warnings: {result.warnings}")
    return 0 if not issues else 1


def command_export(args: argparse.Namespace) -> int:
    config, quality = _build(args)
    result = build_model(config, quality=quality)
    output = Path(args.output).expanduser().resolve()
    path = result.export(output)
    print(f"scene: {result.point_count:,} points / {result.edge_count:,} edges / "
          f"{result.part_count} parts / {result.frame_count} frames / {quality}")
    print(f"model warnings: {result.model.warnings or 'none'}")
    print(f"wrote: {path}")
    if args.open:
        import webbrowser

        webbrowser.open(path.as_uri())
    return 0


def command_live(args: argparse.Namespace) -> int:
    config, quality = _build(args)
    result = build_model(config, quality=quality)
    print(f"scene: {result.point_count:,} points / {result.edge_count:,} edges / "
          f"{result.part_count} parts / {result.frame_count} frames / {quality}")
    print("live mode: quality switch and timeline scrubbing call the Python scene")
    result.show(open_browser=not args.no_open, save=False)
    return 0


def command_summary(args: argparse.Namespace) -> int:
    config, quality = _build(args)
    result = build_model(config, quality=quality)
    print(f"model: {result.summary()}")
    _print_parts()
    return 0


def _run_browser_probe(
    html_path: Path,
    *,
    density: float,
    screenshot: Path | None,
    width: int,
    height: int,
    measure_ms: int,
) -> dict[str, object] | None:
    """Measure rendered FPS / VRAM / pixel coverage with headless Chrome."""

    node = shutil.which("node")
    if node is None or not PROBE_SCRIPT.exists():
        return None
    command = [
        node,
        str(PROBE_SCRIPT),
        "--url",
        html_path.resolve().as_uri(),
        "--density",
        str(density),
        "--width",
        str(width),
        "--height",
        str(height),
        "--measure",
        str(measure_ms),
    ]
    if screenshot is not None:
        command.extend(["--out", str(screenshot)])
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "error": str(exc)}
    text = completed.stdout.strip()
    if not text:
        return {"ok": False, "error": completed.stderr.strip()[:400]}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"ok": False, "error": text[:400]}


def command_profile(args: argparse.Namespace) -> int:
    """Measure CPU/GPU cost of turning the simulation into a WebGL page."""

    qualities = ("high", "max") if args.quality is None else (_quality(args.quality),)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = max(2, int(args.frames))
    probe_enabled = not args.no_browser

    header = hardware_header()
    print("hardware:")
    cpu = header["cpu"]
    print(
        f"  cpu: {cpu.get('physical_cpus')} cores / {cpu.get('logical_cpus')} threads"
        f"  ram {cpu.get('ram_total_gib')} GiB"
    )
    for gpu in header["gpu"]:
        print(
            f"  gpu: {gpu['name']}  {gpu['memory_total_mib']:.0f} MiB"
            f"  driver {gpu['driver']}"
        )
    if not header["gpu"]:
        print("  gpu: none detected (nvidia-smi unavailable)")
    print(f"  frames per model: {frames} @ {args.fps:g} fps")
    print()

    records: list[dict[str, object]] = []
    for quality in qualities:
        config = SceneConfig(
            frame_count=frames,
            fps=float(args.fps),
            quality=quality,
            resolution=float(args.resolution),
            seed=int(args.seed),
        )
        print(f"--- {quality} ---")
        monitor = ResourceMonitor(poll=0.2).start(f"{quality}: build+export")
        started = time.perf_counter()
        result = build_model(config, quality=quality)
        build_seconds = time.perf_counter() - started
        html_path = output_dir / f"orbital_{quality}.html"
        export_started = time.perf_counter()
        result.export(html_path)
        export_seconds = time.perf_counter() - export_started
        report = monitor.stop(
            quality=quality,
            frames=result.frame_count,
            points=result.point_count,
            edges=result.edge_count,
            parts=result.part_count,
            html_mib=round(html_path.stat().st_size / (1024**2), 2),
            build_seconds=round(build_seconds, 3),
            export_seconds=round(export_seconds, 3),
        )
        print(format_report(report))

        record: dict[str, object] = {
            "quality": quality,
            "frames": result.frame_count,
            "points": result.point_count,
            "edges": result.edge_count,
            "parts": result.part_count,
            "html_mib": round(html_path.stat().st_size / (1024**2), 2),
            "python": report.as_dict(),
            "warnings": list(result.model.warnings),
        }

        if probe_enabled:
            for density in args.densities:
                screenshot = None
                if args.screenshot and quality == qualities[-1] and density == max(
                    args.densities
                ):
                    screenshot = Path(args.screenshot).expanduser().resolve()
                    screenshot.parent.mkdir(parents=True, exist_ok=True)
                browser_monitor = ResourceMonitor(poll=0.2).start(
                    f"{quality} @ {density}x browser"
                )
                probe = _run_browser_probe(
                    html_path,
                    density=float(density),
                    screenshot=screenshot,
                    width=int(args.width),
                    height=int(args.height),
                    measure_ms=int(args.measure),
                )
                browser_report = browser_monitor.stop(
                    quality=quality, density=float(density)
                )
                browser_record: dict[str, object] = {
                    "density": float(density),
                    "resources": browser_report.as_dict(),
                }
                if probe is not None:
                    browser_record["browser"] = probe
                    if probe.get("ok"):
                        counts = probe.get("counts") or {}
                        surface = probe.get("surface") or {}
                        coverage = probe.get("coverage") or {}
                        print(
                            f"  {density}x browser: "
                            f"{counts.get('points', 0):,} pts / "
                            f"{counts.get('edges', 0):,} edges · "
                            f"{probe.get('fps')} fps · "
                            f"transform {probe.get('transformMs')} ms · "
                            f"solid cells {surface.get('patches', 0):,} · "
                            f"coverage {coverage.get('coveragePct', 'n/a')}% · "
                            f"gpu {browser_report.gpu_util_avg or 0:.0f}% / "
                            f"{browser_report.gpu_memory_mib_peak or 0:.0f} MiB"
                        )
                    else:
                        print(f"  {density}x browser: probe failed {probe.get('errors')}")
                else:
                    print(f"  {density}x browser: probe unavailable (node/Chrome missing)")
                record.setdefault("browser", []).append(browser_record)  # type: ignore[union-attr]
        records.append(record)
        print()

    gpu_now = query_gpu()
    payload = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hardware": header,
        "gpu_idle": None if gpu_now is None else gpu_now.as_dict(),
        "records": records,
    }
    if args.json:
        json_path = Path(args.json).expanduser().resolve()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {json_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stress-station",
        description="Orbital Assembly stress test for 3D DOTS.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="export",
        choices=("export", "live", "validate", "benchmark", "summary", "profile"),
        help="workflow to run (default: export)",
    )
    parser.add_argument("--quality", choices=("high", "max"), default=None)
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--resolution", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--output", type=Path, default=Path("orbital_assembly_stress.html"))
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--open", action="store_true", help="open the exported HTML")
    parser.add_argument("--static", action="store_true", help="disable time-varying motion")
    parser.add_argument("--no-connectors", action="store_true")
    parser.add_argument("--no-micro-details", action="store_true")
    parser.add_argument(
        "--bench-resolutions",
        type=float,
        nargs="+",
        default=[0.5, 1.0, 2.0, 4.0],
        help="resolutions for the benchmark matrix",
    )
    # --- profile command (CPU/GPU measurement of the HTML conversion) ---
    profile_group = parser.add_argument_group("profile")
    profile_group.add_argument(
        "--output-dir",
        default="output",
        help="directory for exported HTML used by `profile`",
    )
    profile_group.add_argument(
        "--json",
        default="output/profile.json",
        help="write the full measurement record as JSON ('' to skip)",
    )
    profile_group.add_argument(
        "--densities",
        type=float,
        nargs="+",
        default=[1.0, 2.0, 4.0],
        help="viewer detail levels measured in the browser",
    )
    profile_group.add_argument(
        "--no-browser",
        action="store_true",
        help="skip the headless-browser FPS/VRAM measurement",
    )
    profile_group.add_argument("--width", type=int, default=1600)
    profile_group.add_argument("--height", type=int, default=900)
    profile_group.add_argument(
        "--measure",
        type=int,
        default=1600,
        help="milliseconds of rendered frames to average",
    )
    profile_group.add_argument(
        "--screenshot",
        default=None,
        help="capture a PNG of the densest browser run at this path",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.frames < 1:
            parser.error("--frames must be positive")
        if args.fps <= 0:
            parser.error("--fps must be positive")
        if args.resolution <= 0:
            parser.error("--resolution must be positive")
        if args.command == "validate":
            return command_validate(args)
        if args.command == "benchmark":
            return command_benchmark(args)
        if args.command == "live":
            return command_live(args)
        if args.command == "summary":
            return command_summary(args)
        if args.command == "profile":
            return command_profile(args)
        return command_export(args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # pragma: no cover - top-level CLI guard
        print(f"error: {exc}", file=sys.stderr)
        raise
