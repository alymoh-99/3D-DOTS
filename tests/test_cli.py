from __future__ import annotations

from pathlib import Path

import pytest

from threeddots.cli import HARDWARE_NOTICE, choose_quality, watch_script
from threeddots.model import resolve_quality


def test_quality_selection_and_warning_text(monkeypatch) -> None:
    assert choose_quality("high", interactive=False) == "high"
    assert choose_quality("max", interactive=False) == "max"
    monkeypatch.setenv("THREEDDOTS_QUALITY", "max")
    assert choose_quality(interactive=False) == "max"
    monkeypatch.delenv("THREEDDOTS_QUALITY")
    assert choose_quality(interactive=False) == "high"
    assert "CPU/GPU" in HARDWARE_NOTICE
    assert "near-solid" in HARDWARE_NOTICE
    assert "max" in HARDWARE_NOTICE
    assert "high" in HARDWARE_NOTICE
    with pytest.raises(ValueError, match="high"):
        choose_quality("medium", interactive=False)


def test_removed_medium_profile_fails_with_migration_hint(monkeypatch) -> None:
    monkeypatch.delenv("THREEDDOTS_QUALITY", raising=False)
    with pytest.raises(ValueError, match="replaced by 'high' and 'max'"):
        resolve_quality("medium")
    with pytest.raises(ValueError, match="must be 'high' or 'max'"):
        resolve_quality("ultra")


def test_watch_once_runs_script(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "human_sim.py"
    script.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "Path('ran.txt').write_text(os.environ['THREEDDOTS_QUALITY'], encoding='utf-8')\n",
        encoding="utf-8",
    )
    assert watch_script(script, once=True, quality="max") == 0
    assert (tmp_path / "ran.txt").read_text(encoding="utf-8") == "max"
