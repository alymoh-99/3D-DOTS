"""Cross-port contract tests.

Each port has its own focused suite; this file asserts the properties the
runner depends on for *every* available port, so a new port cannot silently
diverge from the shared contract.
"""

from __future__ import annotations

import numpy as np
import pytest

from registry import MAX_EDGES, MAX_POINTS, PORT_MODULES, check_frame, load_port, load_ports


def _available() -> list[str]:
    _, errors = load_ports()
    return [name for name in PORT_MODULES if name not in errors]


@pytest.fixture(scope="module")
def ports():
    ports, errors = load_ports()
    if not ports:
        pytest.skip(f"no ports available: {errors}")
    return ports


def test_every_port_imports_with_metadata(ports) -> None:
    for port in ports:
        assert port.name and port.title
        assert port.upstream.startswith("https://github.com/")
        assert port.license == "MIT"
        assert port.license_file.startswith("licenses/")
        assert port.frame_count >= 1
        assert port.fps > 0
        assert len(port.notes) > 40, "ADAPTED_NOTES must explain the reduction"


def test_license_files_exist_and_are_mit(ports) -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for port in ports:
        path = root / port.license_file
        assert path.exists(), f"missing upstream license for {port.module}"
        text = path.read_text(encoding="utf-8", errors="replace")
        assert "MIT" in text or "Permission is hereby granted" in text


def test_every_port_satisfies_the_geometry_contract(ports) -> None:
    for port in ports:
        payload = port.model_fn(1.0, 0.0)
        issues = check_frame(payload)
        assert not issues, f"{port.module}: {issues}"
        assert len(payload["points"]) <= MAX_POINTS
        assert len(payload["edges"]) <= MAX_EDGES


def test_every_port_is_deterministic(ports) -> None:
    for port in ports:
        first = port.model_fn(1.0, 0.5)
        second = port.model_fn(1.0, 0.5)
        assert np.array_equal(np.asarray(first["points"]), np.asarray(second["points"]))
        assert np.array_equal(np.asarray(first["edges"]), np.asarray(second["edges"]))


def test_every_port_animates(ports) -> None:
    for port in ports:
        start = np.asarray(port.model_fn(1.0, 0.0)["points"], dtype=float)
        later = np.asarray(port.model_fn(1.0, 1.0)["points"], dtype=float)
        if start.shape == later.shape:
            assert not np.allclose(start, later), f"{port.module} does not animate"
        else:
            # Growth-style ports change their point count as they animate.
            assert later.shape != start.shape


def test_every_port_builds_a_connected_model(ports) -> None:
    """The real integration path: port payload -> ConnectedModel -> viewer payload.

    This catches anything the raw geometry check cannot see, e.g. an optional
    channel that is not a plain per-point array.
    """

    from threeddots import ConnectedModel

    for port in ports:
        model = ConnectedModel.from_callback(
            port.model_fn,
            frame_count=2,
            fps=port.fps,
            quality="high",
            name=port.title,
        )
        assert model.point_count > 0, port.module
        assert model.edge_count > 0, port.module
        assert model.part_count >= 1, port.module
        assert model.frame_count == 2
        payload = model.to_payload(include_all_levels=False)
        frame = payload["levels"][0]["frames"][0]
        assert frame["pointCount"] == model.point_count
        assert frame["edgeCount"] == model.edge_count
        # Geometry must survive the fidelity of the embedded payload.
        assert "points" in frame and "edges" in frame
