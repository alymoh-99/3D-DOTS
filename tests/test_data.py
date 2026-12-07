from __future__ import annotations

import numpy as np
import pytest

from threeddots import (
    EdgeArray,
    PointCloud,
    build_radius_edges,
    connect_adjacent,
    connect_grid,
    decimate_graph,
    densify_graph,
    knn_edges,
    normalize_colors,
    normalize_edges,
    normalize_points,
    scalar_colors,
    subdivide_edges,
    subdivide_edges_with_colors,
)


def test_normalize_points_shapes_and_empty() -> None:
    points = normalize_points([[0, 1, 2], [3, 4, 5]])
    assert points.shape == (2, 3)
    assert points.dtype == np.float64

    empty = normalize_points([])
    assert empty.shape == (0, 3)

    with pytest.raises(ValueError, match="shape"):
        normalize_points([[0, 1], [2, 3]])
    with pytest.raises(ValueError, match="finite"):
        normalize_points([[0, np.nan, 0]])


def test_normalize_edges_none_empty_and_validation() -> None:
    assert normalize_edges(None).shape == (0, 2)
    assert normalize_edges([]).shape == (0, 2)
    edges = normalize_edges([[0, 1], [1, 2]])
    assert edges.dtype == np.int64

    with pytest.raises(ValueError, match="self-loop"):
        normalize_edges([[0, 0]])
    with pytest.raises(ValueError, match="outside"):
        normalize_edges([[0, 3]], node_count=3)
    with pytest.raises(ValueError, match="integer"):
        normalize_edges([[0.0, 1.5]])


def test_colors_and_scalar_palette() -> None:
    colors = normalize_colors([[0.2, 0.4, 1.4, 0.5]], node_count=1)
    assert colors is not None
    assert np.allclose(colors, [[0.2, 0.4, 1.0]])

    with pytest.raises(ValueError, match="colors"):
        normalize_colors([[0, 0, 0]], node_count=2)

    palette = scalar_colors([-1.0, 0.0, 1.0], node_count=3)
    assert palette.shape == (3, 3)
    assert np.all((palette >= 0) & (palette <= 1))
    assert not np.allclose(palette[0], palette[-1])


def test_pointcloud_immutable_and_attributes() -> None:
    cloud = PointCloud(
        np.array([[0, 0, 0], [1, 0, 0]], dtype=float),
        np.array([[0, 1]]),
        {"weight": np.array([1.0, 2.0])},
    )
    assert cloud.node_count == 2
    assert cloud.edge_count == 1
    assert cloud.attributes["weight"].tolist() == [1.0, 2.0]

    with pytest.raises(ValueError, match="first dimension"):
        PointCloud(np.zeros((2, 3)), np.empty((0, 2)), {"bad": np.zeros(3)})


def test_connect_adjacent_and_grid() -> None:
    points = np.zeros((4, 3))
    assert connect_adjacent(points).tolist() == [[0, 1], [1, 2], [2, 3]]
    assert connect_adjacent(points, close=True).tolist() == [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 0],
    ]
    assert connect_adjacent(points, stride=2).tolist() == [[0, 2]]
    assert connect_adjacent(np.zeros((1, 3))).shape == (0, 2)

    grid = connect_grid(2, 3)
    assert grid.shape == (7, 2)  # 2 rows x 2 horizontal + 1 gap x 3 vertical
    wrapped = connect_grid(2, 3, wrap_columns=True)
    assert wrapped.shape == (9, 2)  # adds one closing edge per row


def test_radius_and_knn_edges() -> None:
    points = np.array([[0, 0, 0], [1, 0, 0], [5, 0, 0]], dtype=float)
    radius = build_radius_edges(points, 1.5)
    assert radius.edges.tolist() == [[0, 1]]
    assert radius.distances is None

    with_distances = build_radius_edges(points, 1.5, include_distances=True)
    assert with_distances.distances is not None
    assert np.allclose(with_distances.distances, [1.0])

    knn = knn_edges(points, 1)
    assert len(knn.edges) == 2  # deduplicated canonical pairs
    knn_dist = knn_edges(points, 2, include_distances=True)
    assert knn_dist.distances is not None
    assert knn_dist.distances.shape == (len(knn_dist.edges),)
    assert np.all(knn_dist.distances > 0)
    with pytest.raises(ValueError, match="radius"):
        build_radius_edges(points, 0)


def test_decimate_graph_remaps_and_preserves_connectivity() -> None:
    points = np.column_stack((np.arange(6.0), np.zeros(6), np.zeros(6)))
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]])
    new_points, new_edges, keep = decimate_graph(points, edges, 0.4)
    assert len(new_edges) >= 1
    assert len(new_points) == len(keep)
    assert new_edges.max() < len(new_points)
    assert len(new_points) < len(points)

    # Every surviving vertex must still be referenced by an edge: decimation
    # should not leave orphan points behind.
    referenced = set(int(v) for edge in new_edges for v in edge)
    assert referenced == set(range(len(new_points)))


def test_densify_graph_and_subdivision_deduplicate() -> None:
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=float)
    edges = np.array([[0, 1], [1, 2], [2, 0]])
    new_points, new_edges, _source = densify_graph(points, edges, 2.0)
    assert len(new_points) == 6  # 3 originals + one midpoint per edge
    assert len(new_edges) == 6

    # Reversed duplicate edges must share the same midpoint vertex.
    dup_points, dup_edges = subdivide_edges(points[:2], [[0, 1], [1, 0]], 1)
    assert len(dup_points) == 3
    assert np.allclose(dup_points[2], [0.5, 0, 0])
    assert len(dup_edges) == 4


def test_subdivide_edges_with_colors_interpolates() -> None:
    points = np.array([[0, 0, 0], [1, 0, 0]], dtype=float)
    colors = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    new_points, new_edges, new_colors = subdivide_edges_with_colors(
        points, [[0, 1]], 1, colors=colors
    )
    assert new_points.shape == (3, 3)
    assert new_edges.shape == (2, 2)
    assert new_colors is not None
    assert np.allclose(new_colors[2], [0.5, 0.5, 0.0])
    assert np.allclose(new_points[2], [0.5, 0.0, 0.0])

    with pytest.raises(ValueError, match="levels"):
        subdivide_edges(points, [[0, 1]], -1)


def test_edge_array_canonicalizes() -> None:
    edge_array = EdgeArray(np.array([[2, 1], [1, 2], [0, 1]]))
    assert edge_array.edges.tolist() == [[0, 1], [1, 2]]
    with pytest.raises(ValueError, match="distances"):
        EdgeArray(np.array([[0, 1]]), np.array([-1.0]))
