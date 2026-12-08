"""3D DOTS: Python geometry to a fast, part-colored WebGL viewer.

Quick start::

    import numpy as np
    from threeddots import ConnectedModel, show

    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    model = ConnectedModel.from_arrays(points)
    show(model)          # live Python server, opens browser
    # export_html(model) # export, auto-named after this script
"""

__version__ = "0.1.1"

from .data import (
    FloatArray,
    IntArray,
    PointCloud,
    normalize_colors,
    normalize_edges,
    normalize_points,
    scalar_colors,
)
from .edges import (
    EdgeArray,
    build_radius_edges,
    connect_adjacent,
    connect_grid,
    decimate_graph,
    densify_graph,
    knn_edges,
    subset_graph,
)
from .model import (
    DEFAULT_DENSITIES,
    DEFAULT_PART_COLORS,
    DEFAULT_QUALITY,
    QUALITY_SCALES,
    ConnectedModel,
    DensityLevel,
    Frame,
    quality_scale,
    resolve_quality,
)
from .subdivision import (
    subdivide_edges,
    subdivide_edges_with_attributes,
    subdivide_edges_with_colors,
)
from .viewer import (
    ViewerConfig,
    ViewerServer,
    default_output_path,
    export_html,
    generate_viewer_html,
    open_in_browser,
    render_html,
    serve_html,
    serve_viewer,
    show,
    write_viewer_html,
)

__all__ = [
    "__version__",
    "ConnectedModel",
    "DensityLevel",
    "Frame",
    "DEFAULT_DENSITIES",
    "DEFAULT_PART_COLORS",
    "DEFAULT_QUALITY",
    "QUALITY_SCALES",
    "quality_scale",
    "resolve_quality",
    "PointCloud",
    "EdgeArray",
    "ViewerConfig",
    "ViewerServer",
    "normalize_points",
    "normalize_edges",
    "normalize_colors",
    "scalar_colors",
    "connect_adjacent",
    "connect_grid",
    "build_radius_edges",
    "knn_edges",
    "subset_graph",
    "decimate_graph",
    "densify_graph",
    "subdivide_edges",
    "subdivide_edges_with_attributes",
    "subdivide_edges_with_colors",
    "render_html",
    "generate_viewer_html",
    "default_output_path",
    "show",
    "export_html",
    "write_viewer_html",
    "serve_html",
    "serve_viewer",
    "open_in_browser",
    "FloatArray",
    "IntArray",
]
