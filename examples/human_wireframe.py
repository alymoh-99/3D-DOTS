"""Low-budget articulated human wireframe.

Run ``python examples/human_wireframe.py`` to write ``human_wireframe.html``
and open it in the default browser.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from threeddots import ConnectedModel, export_html

# Rest-pose joints (x, y, z).  The figure faces +Z.
JOINTS = {
    "pelvis": (0.0, 0.95, 0.0),
    "spine": (0.0, 1.20, 0.0),
    "chest": (0.0, 1.42, 0.0),
    "neck": (0.0, 1.58, 0.0),
    "head": (0.0, 1.76, 0.0),
    "shoulder_l": (-0.22, 1.47, 0.0),
    "elbow_l": (-0.42, 1.20, 0.0),
    "wrist_l": (-0.50, 0.96, 0.0),
    "shoulder_r": (0.22, 1.47, 0.0),
    "elbow_r": (0.42, 1.20, 0.0),
    "wrist_r": (0.50, 0.96, 0.0),
    "hip_l": (-0.12, 0.92, 0.0),
    "knee_l": (-0.13, 0.52, 0.0),
    "ankle_l": (-0.13, 0.10, 0.0),
    "hip_r": (0.12, 0.92, 0.0),
    "knee_r": (0.13, 0.52, 0.0),
    "ankle_r": (0.13, 0.10, 0.0),
}

BONES = [
    ("pelvis", "spine"),
    ("spine", "chest"),
    ("chest", "neck"),
    ("neck", "head"),
    ("shoulder_l", "shoulder_r"),
    ("chest", "shoulder_l"),
    ("chest", "shoulder_r"),
    ("shoulder_l", "elbow_l"),
    ("elbow_l", "wrist_l"),
    ("shoulder_r", "elbow_r"),
    ("elbow_r", "wrist_r"),
    ("pelvis", "hip_l"),
    ("pelvis", "hip_r"),
    ("hip_l", "hip_r"),
    ("hip_l", "knee_l"),
    ("knee_l", "ankle_l"),
    ("hip_r", "knee_r"),
    ("knee_r", "ankle_r"),
]

# Muted cyan/steel body palette, chosen to remain readable on a dark scene.
BONE_COLORS = {
    "torso": (0.36, 0.86, 0.92),
    "arms": (0.98, 0.74, 0.34),
    "legs": (0.61, 0.55, 0.98),
    "head": (0.94, 0.43, 0.56),
}


def human_pose(resolution: float, t: float) -> dict[str, object]:
    """Return a walking stick figure whose bone sampling follows *resolution*."""

    phase = t * 2.0 * np.pi * 0.8
    swing = float(np.sin(phase))
    bob = 0.018 * float(np.cos(phase * 2.0))

    joints = {name: np.asarray(value, dtype=float) for name, value in JOINTS.items()}
    joints["pelvis"][1] += bob
    joints["spine"][1] += bob * 0.8
    joints["chest"][1] += bob * 0.6
    joints["neck"][1] += bob * 0.4
    joints["head"][1] += bob * 0.3

    # Legs swing fore/aft; knees bend on the forward half of each stride.
    for side, sign in (("l", 1.0), ("r", -1.0)):
        knee = joints[f"knee_{side}"]
        ankle = joints[f"ankle_{side}"]
        stride = 0.22 * swing * sign
        bend = 0.10 * max(0.0, swing * sign)
        knee[2] = stride
        knee[1] += bend * 0.55
        ankle[2] = stride * 0.55 + 0.08 * max(0.0, -swing * sign)
        ankle[1] += bend

    # Arms counter-swing and elbows bend slightly.
    for side, sign in (("l", -1.0), ("r", 1.0)):
        elbow = joints[f"elbow_{side}"]
        wrist = joints[f"wrist_{side}"]
        stride = 0.18 * swing * sign
        elbow[2] = stride
        elbow[1] += 0.05 * abs(swing)
        wrist[2] = stride * 1.15
        wrist[1] += 0.08 * abs(swing)

    segments = max(1, int(round(3 * float(resolution))))
    points: list[np.ndarray] = []
    colors: list[tuple[float, float, float]] = []
    edges: list[tuple[int, int]] = []

    def add_chain(a: np.ndarray, b: np.ndarray, color: tuple[float, float, float]) -> None:
        start = len(points)
        for step in range(segments + 1):
            u = step / segments
            points.append((1.0 - u) * a + u * b)
            colors.append(color)
        for step in range(segments):
            edges.append((start + step, start + step + 1))

    for left, right in BONES:
        group = "torso"
        if "shoulder" in left or "elbow" in left or "wrist" in left:
            group = "arms"
        if "hip" in left or "knee" in left or "ankle" in left:
            group = "legs"
        add_chain(joints[left], joints[right], BONE_COLORS[group])

    # A ring for the head makes the silhouette read as human at low budgets.
    head_center = joints["head"] + np.array([0.0, 0.07, 0.0])
    ring_count = max(6, int(round(14 * float(resolution))))
    ring_start = len(points)
    for index in range(ring_count):
        angle = 2.0 * np.pi * index / ring_count
        points.append(
            head_center + np.array([0.085 * np.cos(angle), 0.095 * np.sin(angle), 0.0])
        )
        colors.append(BONE_COLORS["head"])
    for index in range(ring_count):
        edges.append((ring_start + index, ring_start + (index + 1) % ring_count))

    return {
        "points": np.asarray(points, dtype=np.float64),
        "edges": np.asarray(edges, dtype=np.int64).reshape(-1, 2),
        "colors": np.asarray(colors, dtype=np.float64),
    }


def build_model() -> ConnectedModel:
    return ConnectedModel.from_callback(
        human_pose,
        resolution=1.0,
        frame_count=60,
        fps=24.0,
        name="Articulated human wireframe",
        max_points=8_000,
        max_edges=16_000,
    )


if __name__ == "__main__":
    model = build_model()
    print(
        f"{model.frame_count} frames | {model.point_count} points | "
        f"{model.edge_count} edges at 1x"
    )
    # Omitting ``path`` would write ./human_wireframe.html.  output_dir keeps the
    # companion file next to this example while still using the script stem.
    print(
        export_html(
            model,
            output_dir=Path(__file__).parent,
            title="Human wireframe · low-spec",
            open_browser=True,
        )
    )
