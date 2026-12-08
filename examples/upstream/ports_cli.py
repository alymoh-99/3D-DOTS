"""Command implementation for ``run_upstream.py``.

The runner is deliberately thin: each port owns its own physics, this module
only converts a port into a :class:`~threeddots.ConnectedModel`, exports it,
and prints a contract report.  Nothing here is imported by the installed
package.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from threeddots import ConnectedModel, export_html, show
from threeddots.model import QUALITY_CHOICES

from registry import Port, load_ports, measure_port

DEFAULT_OUTPUT_DIR = "output"


def _quality(value: str | None) -> str:
    if value:
        return value.strip().lower()
    env = os.environ.get("THREEDDOTS_QUALITY", "").strip().lower()
    if env in QUALITY_CHOICES:
        return env
    return "high"


def _select(ports: list[Port], names: Sequence[str]) -> list[Port]:
    if not names:
        return ports
    wanted = {name.strip() for name in names}
    chosen = [port for port in ports if port.module in wanted or port.name in wanted]
    missing = wanted - {port.module for port in chosen} - {port.name for port in chosen}
    if missing:
        print(f"unknown port(s): {', '.join(sorted(missing))}", file=sys.stderr)
    return chosen


def _print_available(ports: list[Port], errors: dict[str, str]) -> bool:
    if ports:
        return True
    print("no ports are available:", file=sys.stderr)
    for module, error in errors.items():
        print(f"  {module}: {error}", file=sys.stderr)
    return False


def command_list(args: argparse.Namespace) -> int:
    ports, errors = load_ports()
    if not _print_available(ports, errors):
        return 1
    header = f"{'module':<18} {'frames':>6} {'fps':>5}  {'license':<8} title"
    print(header)
    print("-" * len(header))
    for port in ports:
        print(
            f"{port.module:<18} {port.frame_count:>6} {port.fps:>5.0f}  "
            f"{port.license:<8} {port.title}"
        )
    print()
    for port in ports:
        print(f"{port.module}: {port.upstream}")
        print(f"  license file: {port.license_file}")
    for module, error in errors.items():
        print(f"unavailable: {module}: {error}", file=sys.stderr)
    return 0


def command_validate(args: argparse.Namespace) -> int:
    ports, errors = load_ports()
    if not _print_available(ports, errors):
        return 1
    resolutions = tuple(float(value) for value in args.resolutions)
    header = (
        f"{'module':<18} {'res':>5} {'points':>9} {'edges':>9} {'parts':>5} "
        f"{'ms':>8}  issues"
    )
    print(header)
    print("-" * len(header))
    problems = 0
    for port in ports:
        for row in measure_port(port, resolutions=resolutions):
            issues = row["issues"]
            problems += len(issues)
            print(
                f"{row['module']:<18} {row['resolution']:>5.2f} {row['points']:>9,} "
                f"{row['edges']:>9,} {row['parts']:>5} {row['ms']:>8.1f}  "
                f"{'; '.join(issues) if issues else 'ok'}"
            )
    if problems:
        print(f"\n{problems} contract issue(s)", file=sys.stderr)
        return 1
    print("\nall ports satisfy the geometry contract")
    for module, error in errors.items():
        print(f"note: {module} unavailable ({error})", file=sys.stderr)
    return 0


def _build_model(port: Port, args: argparse.Namespace) -> ConnectedModel:
    quality = _quality(args.quality)
    frames = int(args.frames) if args.frames else port.frame_count
    if port.warm is not None:
        try:
            port.warm(4.0)
        except Exception:  # pragma: no cover - optional optimisation
            pass
    return ConnectedModel.from_callback(
        port.model_fn,
        resolution=float(args.resolution),
        frame_count=max(1, frames),
        fps=float(args.fps) if args.fps else port.fps,
        quality=quality,
        name=port.title,
        metadata={
            "upstream": port.upstream,
            "upstream_authors": port.authors,
            "upstream_license": port.license,
            "adapted": True,
        },
    )


def command_export(args: argparse.Namespace) -> int:
    ports, errors = load_ports()
    if not _print_available(ports, errors):
        return 1
    chosen = _select(ports, args.ports)
    if not chosen:
        return 1
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    status = 0
    for port in chosen:
        try:
            model = _build_model(port, args)
        except Exception as exc:
            print(f"{port.module}: build failed: {exc}", file=sys.stderr)
            status = 1
            continue
        path = output_dir / f"{port.module}.html"
        export_html(model, path, title=port.title)
        print(
            f"{port.module:<18} {model.point_count:>8,} pts "
            f"{model.edge_count:>8,} edges {model.part_count:>3} parts "
            f"{model.frame_count:>4} frames  {model.quality:<4} "
            f"-> {path} ({path.stat().st_size / 1024:,.0f} KiB)"
        )
        if model.warnings:
            print(f"  warnings: {model.warnings}")
        if args.open:
            import webbrowser

            webbrowser.open(path.resolve().as_uri())
    return status


def command_live(args: argparse.Namespace) -> int:
    ports, errors = load_ports()
    if not _print_available(ports, errors):
        return 1
    chosen = _select(ports, args.ports)
    if not chosen:
        return 1
    port = chosen[0]
    model = _build_model(port, args)
    print(
        f"{port.module}: {model.point_count:,} points / {model.edge_count:,} edges "
        f"/ {model.frame_count} frames / {model.quality} quality"
    )
    print(f"upstream: {port.upstream} ({port.license})")
    viewer = show(model, save=False, open_browser=not args.no_open, block=True)
    print(f"viewer stopped: {viewer.url}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="upstream",
        description="View the adapted GitHub simulations with 3D DOTS.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="list",
        choices=("list", "validate", "export", "export-all", "live"),
        help="what to do (default: list)",
    )
    parser.add_argument("ports", nargs="*", help="port modules to act on")
    parser.add_argument("--quality", choices=QUALITY_CHOICES, default=None)
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--fps", type=float, default=0.0)
    parser.add_argument("--resolution", type=float, default=1.0)
    parser.add_argument("--output-dir", default=str(Path(DEFAULT_OUTPUT_DIR)))
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument(
        "--resolutions",
        type=float,
        nargs="+",
        default=[1.0, 2.0],
        help="resolutions checked by `validate`",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "list":
            return command_list(args)
        if args.command == "validate":
            return command_validate(args)
        if args.command in ("export", "export-all"):
            return command_export(args)
        return command_live(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
