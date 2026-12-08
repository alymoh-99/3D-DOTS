#!/usr/bin/env python3
"""Launch the Orbital Assembly stress test.

Examples:
    python examples/stress_test/run_stress.py validate
    python examples/stress_test/run_stress.py benchmark
    python examples/stress_test/run_stress.py export --quality high
    python examples/stress_test/run_stress.py live --quality high --frames 120
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make ``stress_sim`` importable when this file is launched directly.  The
# threeddots library itself is expected to be installed (``pip install 3d-dots``)
# or present on PYTHONPATH during development.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stress_sim.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
