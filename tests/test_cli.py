from __future__ import annotations

from pathlib import Path

from threeddots.cli import HARDWARE_NOTICE, choose_quality, watch_script


def test_quality_selection_and_warning_text(monkeypatch) -> None:
    assert choose_quality("high", interactive=False) == "high"
    monkeypatch.setenv("THREEDDOTS_QUALITY", "medium")
    assert choose_quality(interactive=False) == "medium"
    assert "CPU/GPU" in HARDWARE_NOTICE
    assert "70%" in HARDWARE_NOTICE
    assert "near-solid" in HARDWARE_NOTICE


def test_watch_once_runs_script(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "human_sim.py"
    script.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "Path('ran.txt').write_text(os.environ['THREEDDOTS_QUALITY'], encoding='utf-8')\n",
        encoding="utf-8",
    )
    assert watch_script(script, once=True, quality="high") == 0
    assert (tmp_path / "ran.txt").read_text(encoding="utf-8") == "high"
