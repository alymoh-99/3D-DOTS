"""Command line workflow for 3D DOTS.

``3ddots watch sim.py`` runs a Python simulation and re-runs it on save.
Both ``run`` and ``watch`` choose a quality profile before running:

* ``high`` samples generators at 100% and is the everyday profile.  At ``4x``
  it fills inferred surface cells with centroids and smooths them, which is
  dense enough for a clear silhouette at comfortable frame rates on modest
  hardware.
* ``max`` asks generators for 35% more geometry and turns ``2x``/``4x`` into a
  dense, gap-free, near-solid form: every inferred triangle/quad cell is
  tessellated into a sub-grid instead of a single centroid.  It costs roughly
  3-4x the CPU time and 2-3x the VRAM of ``high``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import Sequence

from .model import QUALITY_CHOICES
from .viewer import default_output_path, main as demo_main

QUALITY_ENV = "THREEDDOTS_QUALITY"

HARDWARE_NOTICE = """\
[3D DOTS] Quality depends on your CPU/GPU capability:
  high  everyday profile: full-resolution sampling, centroid surface fill
        and smoothing at 4x. Comfortable on integrated graphics and older
        discrete GPUs; ~150k edges at 4x on a mid-range desktop.
  max   dense, gap-free, near-solid geometry: +35% generator sampling and
        area-tessellated surface cells at 2x and 4x. Roughly 3-4x the CPU
        time and 2-3x the VRAM of high; best on 4GB+ GPUs. Budgets still cap
        points/edges so a heavy run degrades gracefully instead of freezing.
"""


def choose_quality(
    quality: str | None = None,
    *,
    interactive: bool | None = None,
    note: bool = True,
) -> str:
    """Choose ``high`` or ``max``, prompting only on an interactive TTY."""

    if quality:
        value = quality.strip().lower()
        if value not in QUALITY_CHOICES:
            raise ValueError(
                f"quality must be 'high' or 'max', got {quality!r}"
            )
        return value
    env = os.environ.get(QUALITY_ENV)
    if env and env.strip().lower() in QUALITY_CHOICES:
        return env.strip().lower()
    if interactive is None:
        interactive = sys.stdin.isatty()
    if not interactive:
        return "high"
    if note:
        print(HARDWARE_NOTICE, flush=True)
    answer = input("Select quality [high/max] (default: high): ").strip().lower()
    if answer in QUALITY_CHOICES:
        return answer
    if answer == "medium":
        print("[3D DOTS] 'medium' was replaced; using 'high'.", flush=True)
    return "high"


def run_script(script: Path, *, quality: str = "high") -> int:
    """Run *script* with the selected quality exported to its environment."""

    env = os.environ.copy()
    env[QUALITY_ENV] = quality
    completed = subprocess.run([sys.executable, str(script)], env=env)
    return int(completed.returncode)


def watch_script(
    script: str | Path,
    *,
    interval: float = 0.5,
    open_output: bool = False,
    once: bool = False,
    quality: str | None = None,
    interactive: bool | None = None,
) -> int:
    """Run *script* once and again after each save."""

    path = Path(script).expanduser().resolve()
    if not path.exists() or path.suffix != ".py":
        print(f"[3D DOTS] not a Python script: {path}", file=sys.stderr)
        return 2
    profile = choose_quality(quality, interactive=interactive and not once)
    print(f"[3D DOTS] quality: {profile}")
    print(f"[3D DOTS] watching {path}")
    interval = max(0.15, float(interval))
    last_mtime: int | None = None
    last_code = 0
    while True:
        try:
            mtime = path.stat().st_mtime_ns
        except FileNotFoundError:
            print(f"[3D DOTS] waiting for {path}")
            time.sleep(interval)
            continue
        if mtime != last_mtime:
            last_mtime = mtime
            print(f"[3D DOTS] running {path.name} ({profile}) ...")
            last_code = run_script(path, quality=profile)
            if last_code != 0:
                print(
                    f"[3D DOTS] {path.name} exited with {last_code}",
                    file=sys.stderr,
                )
            if open_output:
                output = default_output_path(stem=path.stem)
                if output.exists():
                    webbrowser.open(output.as_uri())
        if once:
            return last_code
        time.sleep(interval)


def _add_common(parser: object) -> None:
    parser.add_argument(
        "--quality",
        choices=QUALITY_CHOICES,
        default=None,
        help="geometry detail profile; prompted when interactive",
    )


def watch_main(argv: Sequence[str] | None = None) -> int:
    """Console entry point for ``3ddots-watch``."""

    import argparse

    parser = argparse.ArgumentParser(
        prog="3ddots-watch",
        description="Re-run a Python simulation script whenever it is saved.",
        epilog=HARDWARE_NOTICE,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("script", help="path to the Python script to run")
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--open", action="store_true", help="open <stem>.html")
    parser.add_argument("--once", action="store_true")
    _add_common(parser)
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return watch_script(
            args.script,
            interval=args.interval,
            open_output=args.open,
            once=args.once,
            quality=args.quality,
        )
    except KeyboardInterrupt:
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Console entry point for ``3ddots``."""

    import argparse

    parser = argparse.ArgumentParser(
        prog="3ddots",
        description="3D DOTS: Python geometry -> interactive WebGL.",
        epilog=HARDWARE_NOTICE,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="run a simulation once")
    run_parser.add_argument("script")
    _add_common(run_parser)

    watch_parser = subparsers.add_parser("watch", help="re-run a script on save")
    watch_parser.add_argument("script")
    watch_parser.add_argument("--interval", type=float, default=0.5)
    watch_parser.add_argument("--open", action="store_true")
    watch_parser.add_argument("--once", action="store_true")
    _add_common(watch_parser)

    demo_parser = subparsers.add_parser("demo", help="open the built-in demo")
    _add_common(demo_parser)

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command in ("run", "watch"):
        try:
            if args.command == "run":
                profile = choose_quality(args.quality)
                print(f"[3D DOTS] quality: {profile}")
                return run_script(Path(args.script), quality=profile)
            return watch_script(
                args.script,
                interval=args.interval,
                open_output=args.open,
                once=args.once,
                quality=args.quality,
            )
        except KeyboardInterrupt:
            return 0
    if args.command == "demo":
        profile = choose_quality(args.quality)
        os.environ[QUALITY_ENV] = profile
        return demo_main([])
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
