"""Built-in demo models used by the command line entry point."""

from __future__ import annotations

from typing import Any

import numpy as np

from .edges import connect_grid
from .model import ConnectedModel


def orbital_wave(
    *, frame_count: int = 36, fps: float = 30.0, resolution: float = 1.0
) -> ConnectedModel:
    """A warped parametric surface with grid connectivity and scalar colors."""

    def model(resolution_arg: float, t: float) -> dict[str, Any]:
        scale = max(0.15, float(resolution_arg))
        rows = max(4, int(round(18 * scale)))
        columns = max(6, int(round(28 * scale)))
        u = np.linspace(-2.4, 2.4, rows)
        v = np.linspace(-np.pi, np.pi, columns)
        uu, vv = np.meshgrid(u, v, indexing="ij")
        radial = 1.0 + 0.22 * np.sin(3.0 * vv + t * 0.8)
        x = radial * np.cos(vv) * (1.0 + 0.16 * np.cos(2.0 * uu))
        y = 0.65 * np.sin(2.0 * uu + t * 0.55) + 0.18 * np.cos(4.0 * vv - t)
        z = radial * np.sin(vv) * (1.0 + 0.16 * np.cos(2.0 * uu))
        points = np.column_stack(
            (x.ravel(), y.ravel(), z.ravel())
        ).astype(np.float64)
        edges = connect_grid(rows, columns)
        scalars = (uu.ravel() + np.pi) / (2.0 * np.pi)
        return {"points": points, "edges": edges, "scalars": scalars}

    return ConnectedModel.from_callback(
        model,
        resolution=resolution,
        frame_count=frame_count,
        fps=fps,
        name="Orbital wave",
        max_points=40_000,
        max_edges=90_000,
    )
