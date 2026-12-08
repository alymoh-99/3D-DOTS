# 3D DOTS

[![PyPI](https://img.shields.io/pypi/v/3d-dots.svg)](https://pypi.org/project/3d-dots/)
[![Python](https://img.shields.io/pypi/pyversions/3d-dots.svg)](https://pypi.org/project/3d-dots/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/alymoh-99/3D-DOTS/blob/main/LICENSE)

**3D DOTS** turns Python-generated vertices and edges into a fast, part-colored
WebGL scene. “Dots” are structural **vertices** that anchor continuous
connecting edges; the edges carry the surface/silhouette, not a cloud of
isolated markers. It is a lean package: no bundled asset payloads, no per-point
meshes, one shared GPU geometry, and a single-pass Python → HTML pipeline.

```text
Python simulation -> ConnectedModel (one base evaluation) -> compact HTML
                                                              |
                                              browser: 1x / 2x / 4x
                                              subdivision + surface fill
                                              + smoothing + part colors
```

## Install

```bash
pip install 3d-dots       # from PyPI
uv add 3d-dots            # uv project

# from this source tree
pip install .

# development
pip install -e ".[test]"
```

Only NumPy is required. Three.js and OrbitControls load from a pinned CDN, so
there are no large vendored files in the wheel. The installed package is a few
dozen kilobytes of Python.

## Quick start

Save this as `sim.py`:

```python
import numpy as np
from threeddots import ConnectedModel, export_html

points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
part_ids = np.array([0, 0, 1, 1])       # two distinct part colors

model = ConnectedModel.from_arrays(points, edges, part_ids=part_ids)
export_html(model)                       # writes ./sim.html
```

Or run it with the terminal workflow:

```bash
3ddots run sim.py          # one conversion
3ddots watch sim.py        # re-run and refresh on save
```

Both commands display the hardware-dependent quality notice and let you choose
`medium` or `high` (or pass `--quality medium|high`).

## Quality profiles

```text
[3D DOTS] Quality depends on your CPU/GPU capability:
  medium  lighter point/edge counts for modest CPUs/GPUs.
          At 4x, roughly ~70% surface coverage; minor gaps are possible
          while the 3D form remains clear.
  high    dense points/edges; near-solid, Blender-like 4x detail
          without gaps, at higher CPU/GPU memory cost.
```

The profile is exported to the simulation as `THREEDDOTS_QUALITY` and read by
`ConnectedModel.from_callback` (or stored by `from_arrays`) when no explicit
`quality=` is given. Medium samples generators at 84% resolution; high samples
at 100%, so the 4x detail differs substantially. Direct `python sim.py` runs
default to `medium`; set the environment variable to override.
`3ddots run --quality high sim.py` is the explicit form.

## Callback API

```python
def model_fn(resolution: float, t: float) -> dict:
    ...
    return {
        "points": points,       # (N, 3)
        "edges": edges,         # (M, 2) integer indices
        "scalars": values,      # optional (N,); seeds the Part 1 color
        "part_ids": part_ids,   # optional (N,) / (T, N) part numbers
    }
```

Return forms accepted: the mapping above, `(points, edges)`,
`(points, edges, colors)`, `(points, edges, colors, part_ids)`, or a bare points
array. Edges are validated and self-loops are rejected.

```python
model = ConnectedModel.from_callback(
    model_fn,
    frame_count=90,
    fps=30.0,
    quality="high",
)
show(model)                # live Python server
# export_html(model)       # offline export
```

## Parts and colors

- Part count is **fully dynamic**: 1 part, 3 parts, 7 parts, or `K` parts from
  the simulation are all valid. Nothing in the library assumes six parts; the
  spacecraft example simply happens to define six.
- Every model has at least **Part 1**. With no `part_ids`, one cohesive color is
  used for all vertices and edges.
- Multiple parts are remapped to `Part 1..N` and receive distinct defaults from
  a dark-background-safe palette. Non-contiguous ids are compacted.
- The viewer lists every part with a native color picker. Changing a part
  recolors its points and all connected edge endpoints immediately.
- Pure black is blocked: `#rrggbb` values are validated in Python and in the
  browser, and near-black selections are nudged upward (for example `#000000`
  becomes `#404040`) so parts never disappear into the black background.

```python
ConnectedModel.from_arrays(
    points,
    edges,
    part_ids=np.array([0, 0, 1, 1, 2, 2]),
    part_colors=("#5eead4", "#60a5fa", "#f59e0b"),  # optional defaults
)
```

For a single part, optional per-vertex `colors`/`scalars` are averaged into one
cohesive default part color. With multiple parts, the distinct part palette is
used; per-vertex colors do not override part colors. Every part remains
customizable in the browser.

## Resolution and animation

The **Resolution** section offers exactly `1x`, `2x`, and `4x`:

- Python evaluates and embeds only the base (`1x`) geometry, once per frame.
- `2x`/`4x` subdivide existing edges in JavaScript, deduplicating shared
  midpoints and inheriting part ids.
- In **high quality at 4x**, a library-side surface pass also:
  - infers triangle/quad cells from the wireframe;
  - inserts face centroid vertices and center-to-corner edges;
  - lightly Laplacian-smooths newly created vertices while keeping original
    simulation vertices anchored;
  - stitches nearby cross-part boundary vertices and blends seam colors.
  The pass runs before the final 8x edge subdivision, so it fills surface
  interiors rather than only extending sparse edge chains. The spacecraft
  preview grows from `5,096 / 5,424` to roughly `17,000 / 18,600`, still at
  60 FPS in the test browser.
- Changing resolution disposes the old geometry and rebuilds the WebGL buffers;
  it never merely scales point sprites.
- In live mode, the browser asks `/api/frame?density=…&t=…` for an exact Python
  frame after a resolution change or timeline scrub. The local transform appears
  immediately; the Python result replaces it when the request settles and is
  passed through the same surface/smoothing pipeline.

The **Animation** section provides play/pause, speed, timeline scrubbing, frame
stepping, looping, and a frame counter.

## Visual defaults

Every generated page shares the same dark defaults:

- Solid `#000000` background.
- True `THREE.Points` **vertices** connected by `THREE.LineSegments`. Vertex
  markers are intentionally small and semi-transparent; clean connected edges
  carry the silhouette. A **Vertices** toggle can hide the markers entirely.
- Near-black HUD/control panels.
- Terminal font stack:
  `ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace`.
- Orbit/pan/zoom controls with damping, reset view, FPS/point/edge HUD, and a
  low-spec toggle.

## Rendering and footprint

- One shared `THREE.BufferGeometry` is used by both the points and line draw
  calls. Positions/colors are vertex attributes; edges are an index buffer.
  No `THREE.Mesh` objects are created per point or edge.
- Frames update existing `BufferAttribute.array` buffers in place. Resolution
  changes allocate a new geometry and explicitly `.dispose()` the previous one.
- Only `1x` geometry is embedded per animation frame, and browser transforms are
  cached with a 120-frame cap.
- The wheel contains no Three.js build, images, fonts, or generated HTML; the
  package stays small and installs quickly.

Surface pass controls and guards live on `ViewerConfig`:

```python
ViewerConfig(
    surface_fill=True,
    surface_smoothing=True,
    surface_max_points=180_000,
    surface_max_edges=360_000,
    surface_seam_blend=True,
)
```

If a mesh would exceed these budgets, the viewer skips the surface fill and
shows a `surface pass capped` badge. Subdivision itself has the same hard guard:
it steps down a level and shows `resolution capped for safety` rather than
allocating an unbounded 4x buffer. The surface pass runs only for `high` + `4x`;
medium and lower resolutions remain light.

### Ordered, single-pass pipeline

1. The callback is evaluated once per base frame (no precomputed density
   levels by default).
2. Geometry is normalized, dynamic part ids are remapped/compacted, and colors
   are assigned once.
3. `export_html` serializes and writes once.
4. `show` renders the HTML once, writes the same string as the fallback file,
   and serves that same string. No second render or callback pass.
5. High-mode 4x surface filling/smoothing happens in one browser pass, cached
   per frame/density.

## Automatic output naming

`export_html(model)` and `show(model)` name the companion file after the running
script:

```bash
python sim.py       # writes sim.html
```

Use an explicit path or output directory when needed:

```python
export_html(model, "renders/viewer.html")
export_html(model, output_dir="renders")
```

`show(model)` also saves this fallback file unless `save=False`.

## CLI

```bash
3ddots run sim.py                     # prompt medium/high, run once
3ddots run sim.py --quality high      # skip prompt
3ddots watch sim.py                   # watch and refresh
3ddots-watch sim.py --once            # CI-friendly single run
3ddots-demo                           # built-in interactive demo
python -m threeddots                  # same demo
```

`3ddots-watch --open sim.py` opens `<stem>.html` after each run.

## Examples

```bash
python examples/human_wireframe.py      # articulated human wireframe
python examples/wave.py                 # animated parametric wave
python examples/spacecraft_test.py      # 6-part procedural spacecraft
```

The spacecraft example defines six parts explicitly and validates
0.25x/1x/2x/4x generator scaling. It exports `spacecraft_preview.html` and
starts the live viewer. Headless options:

```bash
python examples/spacecraft_test.py --no-live
python examples/spacecraft_test.py --live-seconds 2 --no-open --quality high
```

## Stress-test project

A dedicated multi-module simulation lives in
[examples/stress_test](https://github.com/alymoh-99/3D-DOTS/tree/main/examples/stress_test).
It builds an 11-part orbital assembly with rotating habitat, solar wings,
radiators, articulated arm, engines, sensor dish, cargo pods, and a modal shield.

```bash
pip install -e ".[test]"
python examples/stress_test/run_stress.py validate
python examples/stress_test/run_stress.py benchmark
python examples/stress_test/run_stress.py export --quality high --frames 90
python examples/stress_test/run_stress.py live --quality high --frames 90
```

It exercises `1x`/`2x`/`4x`, `medium`/`high`, part colorization, animation
scrubbing, and the high-4x surface/guard pipeline. See the
[stress-test README](https://github.com/alymoh-99/3D-DOTS/blob/main/examples/stress_test/README.md)
for the architecture, part map, benchmark matrix, and tests.

## Package layout

```text
src/threeddots/
  data.py          # point/edge/color normalization
  edges.py         # polyline, grid, radius, k-NN, decimation
  subdivision.py   # edge splitting with colors and part ids
  model.py         # ConnectedModel, parts, quality, payload
  viewer.py        # Three.js HTML, live server, export, show
  cli.py           # 3ddots / 3ddots-watch quality workflow
  demo.py          # built-in orbital wave
  __main__.py
examples/
  stress_test/     # isolated 3D DOTS stress benchmark (not packaged)
tests/
```

## API summary

| API | Purpose |
| --- | --- |
| `ConnectedModel.from_arrays(points, edges=None, part_ids=None, ...)` | Static/animated arrays |
| `ConnectedModel.from_callback(fn, frame_count=1, quality=None, ...)` | Evaluator-driven model |
| `show(model)` | Live Python mode; opens browser and saves fallback |
| `export_html(model, path=None)` | Single-file HTML export |
| `default_output_path()` | `<script-stem>.html` resolution |
| `serve_html(model)` | Background HTTP server + `/api/frame` |
| `model.evaluate(density, t)` | Exact Python frame |
| `model.to_payload(include_all_levels=False)` | Compact base payload |
| `resolve_quality`, `QUALITY_SCALES`, `DEFAULT_PART_COLORS` | Quality/part configuration |
| `connect_adjacent`, `connect_grid`, `build_radius_edges`, `knn_edges` | Edge builders |
| `subdivide_edges_with_attributes` | Geometry + color + part interpolation |

## Tests

```bash
pytest
```

The suite covers geometry validation, edge index bounds, density scaling,
quality scaling, dynamic part counts (1, 3, 7, 11, etc.), part remapping and
palette generation, black-color guardrails, payload trimming, live `/api/frame`
responses, surface-pass configuration, auto naming, and the CLI watch workflow.

## Publishing and downloads

See [PUBLISHING.md](https://github.com/alymoh-99/3D-DOTS/blob/main/PUBLISHING.md) for the full terminal command reference,
GitHub upload/release steps, PyPI publishing, and the commands other people use
to install from GitHub or a wheel.

## Notes

- The HTML viewer requires network access to load the pinned Three.js CDN build.
- `medium` and `high` affect generator sampling. Static point arrays cannot be
  re-sampled by quality; the `4x` browser subdivision still increases their
  visual density.
- Standalone `4x` is a geometric subdivision + surface fill of the base
  geometry, not an exact re-evaluation of a higher-resolution Python callback.
  Use `show()` when exact Python geometry at every resolution is required.
- The surface fill infers cells from triangle/quad cycles in the wireframe.
  Open or highly irregular graphs can yield fewer filled faces; edge
  subdivision and smoothing still apply.
