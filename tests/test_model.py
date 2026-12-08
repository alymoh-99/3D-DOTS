from __future__ import annotations

import base64

import numpy as np
import pytest

from threeddots import ConnectedModel


def _decode(encoded: str, dtype: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(encoded), dtype=dtype)


def _line_points(count: int) -> np.ndarray:
    x = np.linspace(0.0, 1.0, count)
    return np.column_stack((x, np.zeros(count), np.zeros(count)))


def test_static_arrays_auto_connect_fallback() -> None:
    model = ConnectedModel.from_arrays(_line_points(4))
    assert model.point_count == 4
    assert model.edge_count == 3
    assert model.source == "arrays"
    assert model.frame_count == 1
    assert model.default_density == 1.0
    assert model.density_values == (1.0,)
    assert model.density_options == (1.0, 2.0, 4.0)
    assert model.level(1.0).frames[0].edges.tolist() == [[0, 1], [1, 2], [2, 3]]


def test_default_callback_only_evaluates_base_level() -> None:
    calls: list[tuple[float, float]] = []

    def callback(resolution: float, t: float) -> dict[str, object]:
        calls.append((resolution, t))
        return {"points": _line_points(4)}

    model = ConnectedModel.from_callback(callback, frame_count=2)
    assert model.density_values == (1.0,)
    assert model.density_options == (1.0, 2.0, 4.0)
    assert model.quality == "high"
    assert len(calls) == 2  # one evaluation per frame, not per UI density
    assert {round(resolution, 3) for resolution, _t in calls} == {1.0}

    dense = ConnectedModel.from_callback(callback, frame_count=1, quality="max")
    assert dense.quality == "max"
    assert calls[-1][0] == pytest.approx(1.35)


def test_animated_points_shared_and_per_frame_edges() -> None:
    frames = np.stack([_line_points(4), _line_points(4) + [0, 1, 0]])
    shared = np.array([[0, 1], [1, 2], [2, 3]])
    model = ConnectedModel.from_arrays(frames, shared)
    assert model.frame_count == 2
    assert model.has_animation
    assert model.level(1.0).frames[1].edges.tolist() == shared.tolist()

    per_frame = np.stack([shared, [[0, 1], [1, 3], [2, 3]]])
    model = ConnectedModel.from_arrays(frames, per_frame)
    assert model.level(1.0).frames[1].edges.tolist() == [[0, 1], [1, 3], [2, 3]]

    with pytest.raises(ValueError, match="frame count"):
        ConnectedModel.from_arrays(frames, np.zeros((3, 1, 2), dtype=int))


def test_parts_remap_and_survive_density_scaling() -> None:
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    model = ConnectedModel.from_arrays(
        points,
        np.array([[0, 1], [1, 2], [2, 3]]),
        part_ids=[5, 5, 9, 9],
        densities=(1.0, 2.0),
    )
    assert model.part_count == 2
    assert model.part_labels == (5, 9)
    assert model.level(1.0).frames[0].part_ids.tolist() == [0, 0, 1, 1]
    high = model.level(2.0).frames[0]
    assert high.point_count > 4
    assert set(high.part_ids.tolist()) == {0, 1}

    single = ConnectedModel.from_arrays(points, part_ids=[3, 3, 3, 3])
    assert single.part_count == 1
    assert single.level(1.0).frames[0].part_ids is None


def test_callback_part_ids_are_normalized_and_scaled() -> None:
    def callback(resolution: float, t: float) -> dict[str, object]:
        count = max(4, int(round(6 * resolution)))
        points = np.column_stack(
            (np.linspace(0, 1, count), np.zeros(count), np.zeros(count))
        )
        parts = np.zeros(count, dtype=int)
        parts[count // 2 :] = 7
        return {"points": points, "part_ids": parts}

    model = ConnectedModel.from_callback(
        callback, densities=(1.0, 2.0), quality="high"
    )
    assert model.part_count == 2
    assert model.part_labels == (0, 7)
    assert model.level(2.0).frames[0].part_ids is not None
    assert set(model.level(2.0).frames[0].part_ids.tolist()) == {0, 1}


def test_part_count_adapts_to_geometry_not_a_fixed_six() -> None:
    points = _line_points(12)
    for expected in (1, 3, 7, 11):
        parts = np.arange(len(points), dtype=int) % expected
        model = ConnectedModel.from_arrays(points, part_ids=parts)
        assert model.part_count == expected
        assert len(model.part_colors) == expected
        assert len(set(model.part_colors)) == expected

    # No explicit part ids fall back to one cohesive part.
    assert ConnectedModel.from_arrays(points).part_count == 1


def test_part_colors_block_pure_black() -> None:
    points = np.array([[0, 0, 0], [1, 0, 0]], dtype=float)
    model = ConnectedModel.from_arrays(
        points, part_ids=[0, 1], part_colors=("#000000", "#ffffff")
    )
    first = model.part_colors[0].lower()
    assert first != "#000000"
    assert int(first[1:3], 16) >= 64


def test_quality_profiles_scale_generation(monkeypatch) -> None:
    calls: list[float] = []

    def callback(resolution: float, t: float) -> dict[str, object]:
        calls.append(resolution)
        return {"points": _line_points(3)}

    high = ConnectedModel.from_callback(callback, quality="high")
    dense = ConnectedModel.from_callback(callback, quality="max")
    assert high.quality == "high"
    assert dense.quality == "max"
    assert calls[0] == pytest.approx(1.0)
    assert calls[1] == pytest.approx(1.35)
    assert high.part_colors[0] != "#000000"

    monkeypatch.setenv("THREEDDOTS_QUALITY", "max")
    automatic = ConnectedModel.from_callback(callback)
    assert automatic.quality == "max"

    # `max` is the heavier profile, so its default frame budgets are larger.
    assert dense.max_points > high.max_points
    assert dense.max_edges > high.max_edges


def test_callback_is_reevaluated_at_each_density_and_time() -> None:
    calls: list[tuple[float, float]] = []

    def model_fn(resolution: float, t: float) -> dict[str, object]:
        calls.append((resolution, t))
        count = max(2, int(round(10 * resolution)))
        points = _line_points(count)
        points[:, 1] = t
        return {"points": points}

    model = ConnectedModel.from_callback(
        model_fn,
        resolution=1.0,
        frame_count=2,
        fps=10.0,
        t_start=2.0,
        densities=(0.5, 1.0, 2.0),
        quality="high",
    )
    assert model.frame_count == 2
    assert model.t_start == 2.0
    assert model.density_values == (0.5, 1.0, 2.0)
    assert len(calls) == 6
    assert {round(res, 3) for res, _t in calls} == {0.5, 1.0, 2.0}
    assert {round(t, 3) for _res, t in calls} == {2.0, 2.1}
    assert model.level(0.5).frames[0].point_count == 5
    assert model.level(1.0).frames[0].point_count == 10
    assert model.level(2.0).frames[0].point_count == 20
    assert model.level(2.0).frames[1].points[0, 1] == pytest.approx(2.1)
    assert model.edge_count == 9


def test_callback_result_variants_and_metadata() -> None:
    def bare(resolution: float, t: float) -> np.ndarray:
        return _line_points(3)

    model = ConnectedModel.from_callback(bare, name="bare")
    assert model.point_count == 3
    assert model.edge_count == 2

    def tuple_result(resolution: float, t: float) -> tuple[np.ndarray, np.ndarray]:
        return _line_points(3), np.array([[0, 1], [1, 2]])

    model = ConnectedModel.from_callback(tuple_result)
    assert model.edge_count == 2

    def empty_edges(resolution: float, t: float) -> dict[str, object]:
        return {"points": _line_points(3), "edges": []}

    model = ConnectedModel.from_callback(empty_edges)
    assert model.edge_count == 2  # empty edge list falls back to adjacency

    def colored(resolution: float, t: float) -> dict[str, object]:
        return {
            "points": _line_points(3),
            "scalars": np.array([0.0, 0.5, 1.0]),
            "metadata": {"unused": True},
        }

    model = ConnectedModel.from_callback(colored)
    frame = model.level(1.0).frames[0]
    assert frame.colors is not None
    assert frame.colors.shape == (3, 3)
    assert model.to_payload()["metadata"] == {}


def test_static_density_decimation_and_subdivision() -> None:
    points = _line_points(9)
    model = ConnectedModel.from_arrays(
        points, densities=(0.25, 0.5, 1.0, 2.0, 4.0)
    )
    counts = {
        value: model.level(value).frames[0].point_count
        for value in model.density_values
    }
    edges = {
        value: model.level(value).frames[0].edge_count
        for value in model.density_values
    }
    assert counts[0.25] < counts[1.0]
    assert counts[0.5] < counts[1.0]
    assert counts[2.0] > counts[1.0]
    assert counts[4.0] > counts[2.0]
    assert edges[0.5] < edges[1.0]
    assert edges[4.0] > edges[1.0]

    # Decimated levels must not contain invalid indices or orphan vertices.
    for value in model.density_values:
        frame = model.level(value).frames[0]
        if frame.edge_count:
            assert int(frame.edges.max()) < frame.point_count
            referenced = set(int(v) for v in frame.edges.reshape(-1))
            assert referenced == set(range(frame.point_count))


def test_static_scalars_become_colors() -> None:
    points = _line_points(4)
    model = ConnectedModel.from_arrays(points, scalars=np.array([0.0, 0.2, 0.8, 1.0]))
    frame = model.level(1.0).frames[0]
    assert frame.colors is not None
    assert frame.colors.shape == (4, 3)
    assert not np.allclose(frame.colors[0], frame.colors[-1])

    animated = ConnectedModel.from_arrays(
        np.stack([points, points]), scalars=np.zeros((2, 4))
    )
    assert animated.level(1.0).frames[0].colors is not None

    with pytest.raises(ValueError, match="scalar frame count"):
        ConnectedModel.from_arrays(
            np.stack([points, points]), scalars=np.zeros((3, 4))
        )
    with pytest.raises(ValueError, match="scalars must have shape"):
        ConnectedModel.from_arrays(points, scalars=np.zeros((2, 2, 2)))


def test_animated_colors_and_subdivided_colors() -> None:
    frames = np.stack([_line_points(3), _line_points(3) + [0, 1, 0]])
    colors = np.zeros((2, 3, 3))
    colors[0, :, 0] = [0.0, 0.5, 1.0]
    colors[1, :, 2] = [0.0, 0.5, 1.0]
    model = ConnectedModel.from_arrays(
        frames, colors=colors, densities=(1.0, 2.0)
    )
    frame = model.level(1.0).frames[1]
    assert frame.colors is not None
    assert np.allclose(frame.colors[:, 2], [0.0, 0.5, 1.0])

    densified = model.level(2.0).frames[1]
    assert densified.colors is not None
    assert densified.point_count == 5  # 3 originals + 2 edge midpoints
    assert np.allclose(densified.colors[-2:, 2], [0.25, 0.75])

    with pytest.raises(ValueError, match="color frame count"):
        ConnectedModel.from_arrays(frames, colors=np.zeros((3, 3, 3)))


def test_safety_caps_apply_to_every_level_and_frame() -> None:
    points = _line_points(200)
    model = ConnectedModel.from_arrays(
        points,
        densities=(0.5, 1.0, 2.0, 4.0),
        max_points=40,
        max_edges=25,
    )
    for level in model.levels:
        for frame in level.frames:
            assert frame.point_count <= 40
            assert frame.edge_count <= 25
            if frame.edge_count:
                assert int(frame.edges.max()) < frame.point_count
    assert any("cap" in warning for warning in model.warnings)


def test_zero_edge_budget_is_allowed() -> None:
    model = ConnectedModel.from_arrays(_line_points(4), max_edges=0)
    frame = model.level(1.0).frames[0]
    assert frame.point_count == 4
    assert frame.edge_count == 0


def test_empty_geometry_is_valid() -> None:
    model = ConnectedModel.from_arrays(np.empty((0, 3)))
    assert model.point_count == 0
    assert model.edge_count == 0
    assert model.frame_count == 1
    payload = model.to_payload()
    frame = payload["levels"][0]["frames"][0]
    assert frame["pointCount"] == 0
    assert frame["edgeCount"] == 0
    assert _decode(frame["points"], "<f4").size == 0

    def empty_callback(resolution: float, t: float) -> dict[str, object]:
        return {"points": np.empty((0, 3))}

    model = ConnectedModel.from_callback(empty_callback)
    assert model.point_count == 0


def test_payload_binary_roundtrip_and_bounds() -> None:
    points = np.array([[0, 0, 0], [1, 2, 3]], dtype=float)
    colors = np.array([[0.0, 0.5, 1.0], [1.0, 0.0, 0.0]])
    model = ConnectedModel.from_arrays(points, colors=colors)
    payload = model.to_payload()
    frame = payload["levels"][0]["frames"][0]

    decoded_points = _decode(frame["points"], "<f4").reshape(-1, 3)
    decoded_edges = _decode(frame["edges"], "<u4").reshape(-1, 2)
    assert np.allclose(decoded_points, points, atol=1e-5)
    assert "colors" not in frame  # parts drive rendering colors
    assert model.part_colors[0].startswith("#")
    assert model.part_colors[0] != "#000000"
    assert decoded_edges.tolist() in ([[0, 1]], [[1, 0]]) or len(decoded_edges) == 1

    bounds = payload["bounds"]
    assert bounds["center"] == [0.5, 1.0, 1.5]
    assert bounds["radius"] > 0


def test_invalid_input_errors() -> None:
    with pytest.raises(ValueError, match="shape"):
        ConnectedModel.from_arrays(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="finite"):
        ConnectedModel.from_arrays(np.array([[0, np.inf, 0]]))
    with pytest.raises(ValueError, match="self-loop"):
        ConnectedModel.from_arrays(_line_points(2), np.array([[0, 0]]))
    with pytest.raises(ValueError, match="outside"):
        ConnectedModel.from_arrays(_line_points(2), np.array([[0, 5]]))
    with pytest.raises(TypeError, match="callable"):
        ConnectedModel.from_callback(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="frame_count"):
        ConnectedModel.from_callback(lambda r, t: _line_points(2), frame_count=0)
    with pytest.raises(ValueError, match="density"):
        ConnectedModel.from_arrays(_line_points(2), densities=(0.0, 1.0))
    with pytest.raises(ValueError, match="max_points"):
        ConnectedModel.from_arrays(_line_points(2), max_points=0)
    with pytest.raises(KeyError):
        ConnectedModel.from_arrays(_line_points(2)).level(3.0)
