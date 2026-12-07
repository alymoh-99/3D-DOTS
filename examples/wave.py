"""Animated parametric wave with grid connectivity.

Run ``python examples/wave.py`` to write ``wave.html`` and open it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from threeddots import ConnectedModel, connect_grid, export_html


def wave(resolution: float, t: float) -> dict[str, object]:
    """Return a rippling grid; resolution controls rows and columns."""

    scale = max(0.15, float(resolution))
    rows = max(6, int(round(32 * scale)))
    columns = max(10, int(round(52 * scale)))
    x = np.linspace(-6.0, 6.0, columns)
    z = np.linspace(-3.0, 3.0, rows)
    xx, zz = np.meshgrid(x, z, indexing="xy")
    yy = (
        0.34 * np.sin(xx * 1.5 - t * 1.2)
        + 0.20 * np.cos(zz * 2.1 + t * 0.7)
        + 0.10 * np.sin((xx + zz) * 2.8 + t * 1.8)
    )
    points = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    return {
        "points": points,
        "edges": connect_grid(rows, columns),
        "scalars": yy.ravel(),
    }


def build_model() -> ConnectedModel:
    return ConnectedModel.from_callback(
        wave,
        resolution=1.0,
        frame_count=36,
        fps=30.0,
        name="Parametric wave",
        max_points=25_000,
        max_edges=60_000,
    )


if __name__ == "__main__":
    model = build_model()
    print(
        f"{model.frame_count} frames | {model.point_count} points | "
        f"{model.edge_count} edges at 1x"
    )
    print(
        export_html(
            model,
            output_dir=Path(__file__).parent,
            title="Parametric wave",
            open_browser=True,
        )
    )
