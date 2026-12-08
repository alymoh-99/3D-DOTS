"""Test bootstrap for the upstream-adapted example ports.

Run from the repository root:

    python -m pytest examples/upstream/tests -q

The ports directory is a plain source tree (never installed), so the tests put
both the library ``src`` directory and ``examples/upstream`` on ``sys.path``.
"""

from __future__ import annotations

import sys
from pathlib import Path

UPSTREAM_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = UPSTREAM_DIR.parents[1]
SRC_DIR = REPO_ROOT / "src"

for path in (str(SRC_DIR), str(UPSTREAM_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)
