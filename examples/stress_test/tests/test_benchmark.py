from __future__ import annotations

from stress_sim.benchmark import (
    benchmark_matrix,
    check_budget,
    format_table,
    quality_ratio,
)


def test_benchmark_matrix_contains_quality_resolution_rows() -> None:
    rows = benchmark_matrix(
        resolutions=(0.5, 1.0),
        qualities=("medium", "high"),
        frames=1,
    )
    assert len(rows) == 4
    assert {(row.quality, row.resolution) for row in rows} == {
        ("medium", 0.5),
        ("medium", 1.0),
        ("high", 0.5),
        ("high", 1.0),
    }
    for row in rows:
        assert row.points > 0
        assert row.edges > 0
        assert row.parts == 11
        assert row.build_ms >= 0


def test_table_and_budget_helpers() -> None:
    rows = benchmark_matrix(resolutions=(0.5, 4.0), qualities=("medium", "high"), frames=1)
    table = format_table(rows)
    assert "quality" in table
    assert "4.00" in table
    ratio = quality_ratio(rows, 4.0)
    assert ratio == ratio  # not NaN
    assert ratio > 0
    issues = check_budget(rows)
    assert isinstance(issues, list)
