"""Command line entry point for the orbital assembly stress test."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from .adapter import build_model, validate_geometry
from .benchmark import (
    benchmark_matrix,
    benchmark_model,
    check_budget,
    format_table,
    quality_ratio,
)
from .config import DEFAULT_FPS, DEFAULT_FRAMES, SceneConfig, resolve_quality
from .parts import PART_DESCRIPTIONS, PART_NAMES, Part
from .scene import StationScene


def _quality(value: str | None) -> str:
    if value:
        return resolve_quality(value)
    return resolve_quality(os.environ.get("THREEDDOTS_QUALITY") or "medium")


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
    for key in ("low", "mid", "high"):
        summary = report[key]
        print(
            f"  {key:<4} points={summary['points']:>7,} edges={summary['edges']:>7,} "
            f"build_ms={summary['build_ms']:>7.2f}"
        )
    print(f"  parts={len(report['parts'])}")
    _print_parts()
    return 0


def command_benchmark(args: argparse.Namespace) -> int:
    qualities = ("medium", "high") if args.quality is None else (_quality(args.quality),)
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
        print(f"\nhigh/medium point ratio at 4x: {ratio:.3f}")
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stress-station",
        description="Orbital Assembly stress test for 3D DOTS.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="export",
        choices=("export", "live", "validate", "benchmark", "summary"),
        help="workflow to run (default: export)",
    )
    parser.add_argument("--quality", choices=("medium", "high"), default=None)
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
        return command_export(args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # pragma: no cover - top-level CLI guard
        print(f"error: {exc}", file=sys.stderr)
        raise
