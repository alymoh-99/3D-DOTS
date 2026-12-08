"""Static checks for the generated viewer page.

Two things are easy to break without noticing in a pure-Python test run: the
embedded Three.js module's JavaScript syntax, and the viewer payload contract.
This script renders a small model, extracts the ``<script type="module">``
block, and asks Node to parse it.  Run it from the repository root:

    python tools/check_viewer_js.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from threeddots import ConnectedModel, render_html  # noqa: E402


def _sample_model(quality: str) -> ConnectedModel:
    angles = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
    ring = np.column_stack(
        (np.cos(angles), np.sin(angles), np.zeros_like(angles))
    )
    points = np.vstack((ring, ring * 0.6 + np.array([0.0, 0.0, 1.0])))
    edges = np.array(
        [[i, (i + 1) % 48] for i in range(48)]
        + [[48 + i, 48 + (i + 1) % 48] for i in range(48)]
        + [[i, 48 + i] for i in range(48)]
    )
    parts = np.array([0] * 48 + [1] * 48)
    return ConnectedModel.from_arrays(
        points, edges, part_ids=parts, quality=quality
    )


def extract_module(html: str) -> str:
    marker = '<script type="module">'
    start = html.index(marker) + len(marker)
    end = html.rindex("</script>")
    return html[start:end]


def check_quality(quality: str, tmp: Path) -> None:
    model = _sample_model(quality)
    html = render_html(model)
    script = tmp / f"viewer_{quality}.mjs"
    script.write_text(extract_module(html), encoding="utf-8")
    result = subprocess.run(
        ["node", "--check", str(script)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(result.stderr.strip())
        raise SystemExit(f"JS syntax error in rendered {quality} viewer")
    assert f"const quality = DATA.quality === 'max' ? 'max' : 'high';" in html
    assert "function solidGeometry" in html or "function solidifyFrame" in html
    print(f"ok  {quality:4s} viewer: {len(script.read_text(encoding='utf-8')):>7,} JS chars")


def check_payload_contract(tmp: Path) -> None:
    model = _sample_model("max")
    html = render_html(model)
    payload_json = html.split("const DATA = ", 1)[1].split(";\n", 1)[0]
    payload = json.loads(payload_json)
    assert payload["quality"] == "max", payload["quality"]
    assert payload["ui"]["solidFill"] is True
    assert payload["ui"]["surfaceMaxEdges"] >= 900_000
    assert payload["levels"][0]["value"] == 1.0
    print(
        "ok  payload: quality=max, solidFill=on, "
        f"surfaceMaxEdges={payload['ui']['surfaceMaxEdges']:,}"
    )


def main() -> int:
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        for quality in ("high", "max"):
            check_quality(quality, tmp)
        check_payload_contract(tmp)
    print("viewer checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
