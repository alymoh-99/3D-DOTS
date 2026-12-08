from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
STRESS_ROOT = Path(__file__).resolve().parents[1]

for candidate in (PROJECT_ROOT / "src", STRESS_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
