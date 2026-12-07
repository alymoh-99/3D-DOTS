from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "spacecraft_test", ROOT / "examples" / "spacecraft_test.py"
)
assert SPEC is not None and SPEC.loader is not None
spacecraft = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(spacecraft)


def test_spacecraft_geometry_scales_cleanly() -> None:
    counts = spacecraft.validate_geometry()
    assert counts[0.25][0] < counts[1.0][0] < counts[2.0][0]
    assert counts[0.25][1] < counts[1.0][1] < counts[2.0][1]


def test_spacecraft_live_evaluation_at_high_resolution() -> None:
    model = spacecraft.build_model(2)
    frame = model.evaluate(2.0, 0.4)
    assert frame.point_count > model.point_count
    assert frame.edge_count > model.edge_count
    assert int(frame.edges.max()) < frame.point_count
    assert frame.colors is not None
