#!/usr/bin/env python3
"""Inspect and view the adapted upstream simulations.

Everything in ``examples/upstream`` is excluded from the installable wheel: it
exists to exercise the viewer with large, complex animations that would
otherwise need Blender, CUDA, or a full physics engine to look at.

Examples:
    python examples/upstream/run_upstream.py list
    python examples/upstream/run_upstream.py validate
    python examples/upstream/run_upstream.py export orbital_cluster --quality max
    python examples/upstream/run_upstream.py live sph_fluid
    python examples/upstream/run_upstream.py export-all --quality high
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

UPSTREAM_ROOT = Path(__file__).resolve().parent
REPO_ROOT = UPSTREAM_ROOT.parents[1]
for path in (str(REPO_ROOT / "src"), str(UPSTREAM_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from ports_cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
