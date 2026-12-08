from __future__ import annotations

import numpy as np
import pytest

from stress_sim.mesh import MeshBuilder, MeshData
from stress_sim.parts import Part


def test_builder_deduplicates_edges_and_tracks_parts() -> None:
    builder = MeshBuilder()
    first = builder.add_point((0, 0, 0), part=Part.CORE, scalar=0.2)
    second = builder.add_point((1, 0, 0), part=Part.HABITAT, scalar=0.8)
    builder.add_edge(first, second)
    builder.add_edge(second, first)
    builder.add_edge(first, first)
    data = builder.finish()
    assert data.point_count == 2
    assert data.edge_count == 1
    assert data.part_count == 2
    assert data.estimated_bytes > 0
    assert data.points.dtype == np.float32
    assert data.edges.dtype == np.uint32
    assert data.part_ids.dtype == np.uint16


def test_grid_tube_box_and_ring_are_index_safe() -> None:
    builder = MeshBuilder()
    grid = builder.add_grid(
        [
            [(0, 0, 0), (1, 0, 0), (2, 0, 0)],
            [(0, 1, 0), (1, 1, 0), (2, 1, 0)],
            [(0, 2, 0), (1, 2, 0), (2, 2, 0)],
        ],
        part=Part.SOLAR_LEFT,
        diagonals=True,
    )
    assert len(grid) == 3
    builder.add_tube(
        [(0, 0, 0), (0, 1, 0), (0, 2, 0)],
        0.1,
        6,
        part=Part.CORE,
        cap_start=True,
        cap_end=True,
    )
    builder.add_box((3, 3, 3), (1, 1, 1), part=Part.CARGO)
    builder.add_wire_sphere((0, 0, 4), 1, 4, 8, part=Part.SENSOR_MAST)
    builder.add_ring((5, 0, 0), 1, 8, part=Part.SHIELD, axis=(0, 1, 0))
    data = builder.finish()
    assert data.edge_count > 10
    if len(data.edges):
        assert int(data.edges.min()) >= 0
        assert int(data.edges.max()) < data.point_count
    assert data.part_count == 5


def test_animating_builder_keeps_topology() -> None:
    def build(offset: float) -> MeshData:
        builder = MeshBuilder()
        builder.add_grid(
            [
                [(x, y, offset * 0.1) for x in (0, 1, 2)]
                for y in (0, 1, 2)
            ],
            part=Part.HABITAT,
        )
        return builder.finish()

    first = build(0.0)
    second = build(3.0)
    assert np.array_equal(first.edges, second.edges)
    assert not np.allclose(first.points, second.points)


def test_mesh_data_rejects_bad_indices() -> None:
    with pytest.raises(ValueError, match="edge index"):
        MeshData(
            np.zeros((2, 3)),
            np.array([[0, 4]], dtype=np.uint32),
            np.zeros(2, dtype=np.uint16),
            np.zeros(2),
        )
