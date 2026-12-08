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
                                              subdivision + solid fill
                                              + smoothing + part colors
```

Two quality profiles replace the old naming: **`high`** (everyday) and
**`max`** (dense, gap-free, near-solid geometry). `max` at `4x` tessellates
every inferred surface cell into a sub-grid so surfaces read as one continuous
body instead of a sparse wireframe.

![high vs max at 4x](assets/quality-high-vs-max.png)

*Same camera, same scene, same 4x multiplier. Left: `high`. Right: `max`
with area-tessellated cells — 3.6x the vertices, 7.6x the edges, and 41% of the
bounding box covered versus 29%. Measured on the reference mid-range machine
documented below.*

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
there are no large vendored files in the wheel. The installed wheel is ~176 KiB
of Python (`viewer.py` dominates, because the viewer's JavaScript lives in it);
`examples/` and `assets/` are never installed.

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
`high` or `max` (or pass `--quality high|max`).

## Quality profiles: `high` and `max`

```text
[3D DOTS] Quality depends on your CPU/GPU capability:
  high  everyday profile: full-resolution sampling, centroid surface fill
        and smoothing at 4x. Comfortable on integrated graphics and older
        discrete GPUs; ~150k edges at 4x on a mid-range desktop.
  max   dense, gap-free, near-solid geometry: +35% generator sampling and
        area-tessellated surface cells at 2x and 4x. Roughly 3-4x the CPU
        time and 2-3x the VRAM of high; best on 4GB+ GPUs. Budgets still cap
        points/edges so a heavy run degrades gracefully instead of freezing.
```

| | `high` | `max` |
|---|---|---|
| Generator sampling | 100% | 135% |
| Surface pass | 4x only | 2x **and** 4x |
| Surface technique | one centroid + spokes per inferred cell | full sub-grid tessellation with a diagonal per sub-cell |
| Smoothing | Laplacian over new vertices (CSR) | 2 passes (1 above 220k vertices) |
| Part-seam stitching | yes | yes, up to 300k vertices |
| Default frame budget | 120k points / 240k edges | 240k points / 480k edges |
| Browser budget | 180k points / 360k edges | 600k points / 1.2M edges |
| Typical use | laptops, iGPUs, quick iteration | showcase renders, dense stress tests |

The profile is exported to the simulation as `THREEDDOTS_QUALITY` and read by
`ConnectedModel.from_callback` (or stored by `from_arrays`) when no explicit
`quality=` is given. `high` samples generators at 100% resolution, `max` at
135%, so the same `4x` detail starts from very different base geometry.
Direct `python sim.py` runs default to `high`; set the environment variable to
override. `3ddots run --quality max sim.py` is the explicit form.

The old `medium` profile is gone. Passing it raises a `ValueError` that names
the replacement profiles instead of failing silently.

## How `max` fills the surface

The `high` pass inserts **one centroid** per inferred triangle/quad cell. That
extends the edge graph but leaves each cell interior empty — which is exactly
what produces visible gaps at high zoom. `max` replaces that with an
**area-based tessellation**:

1. Inferred cells (triangles and quads) are collected once from the sparse base
   wireframe, where neighbourhood inference is cheap.
2. The base wireframe is subdivided to the requested multiplier.
3. Each cell is tessellated into a `k x k` sub-grid (barycentric for triangles)
   with `k` chosen so the patch spacing matches the subdivided wireframe
   spacing: `k = clamp(round(face_edge / (median_edge / multiplier)), 2, 6)`.
   Sub-cells are bounded on all four sides and carry a diagonal, so no view ray
   slips between lines. Corners reuse the original vertex indices, keeping the
   patch watertight with the simulation geometry.
4. New vertices are relaxed with a Laplacian pass while simulation vertices stay
   anchored, and nearby cross-part boundary vertices are stitched so the form
   reads as one body rather than floating parts.

Everything runs in one browser pass, cached per frame and density. Budgets are
checked **per patch** before a byte is allocated, so a slab that would exceed
the point/edge ceiling stops filling and the HUD reports
`solid fill capped` instead of freezing.

## Resolution and animation

The **Resolution** section offers exactly `1x`, `2x`, and `4x`:

- Python evaluates and embeds only the base (`1x`) geometry, once per frame.
- `2x`/`4x` build the dense mesh in JavaScript: edge subdivision with shared
  midpoints, area fill (in `max`), Laplacian smoothing, and seam stitching.
- Changing resolution disposes the old geometry and rebuilds the WebGL buffers;
  it never merely scales point sprites.
- In live mode the browser asks `/api/frame?density=…&t=…` for an exact Python
  frame after a resolution change or timeline scrub, then runs the same fill
  pass on the exact result.
- **`max` frames are denser, so the 20 MB payload budget can bite.** A 90-frame
  station at `max` exceeds it and the exporter samples the timeline (45 frames
  at 15 fps) with a visible warning badge. Lower `--frames`, or raise
  `ViewerConfig.max_payload_bytes`, when you need full temporal resolution.

The **Animation** section provides play/pause, speed, timeline scrubbing, frame
stepping, looping, and a frame counter.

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
    quality="max",
)
show(model)                # live Python server
# export_html(model)       # offline export
```

## Parts and colors

- Part count is **fully dynamic**: 1 part, 3 parts, 7 parts, or `K` parts from
  the simulation are all valid. Nothing in the library assumes six parts.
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

## Visual defaults

![viewer at max 4x](assets/viewer-station.png)

*The 11-part orbital-assembly stress scene at `max` / `4x`: 426,231 points,
1,000,844 edges, 11 parts, 56 FPS on a GTX 960.*

- Solid `#000000` background.
- True `THREE.Points` **vertices** connected by `THREE.LineSegments`. Vertex
  markers are intentionally small and semi-transparent; clean connected edges
  carry the silhouette. A **Vertices** toggle can hide the markers entirely.
- Near-black HUD/control panels, terminal font stack
  `ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace`.
- Orbit/pan/zoom controls with damping, reset view, FPS/point/edge HUD, badge
  strip (`high quality`, `solid fill · N cells`, `solid fill capped`,
  `seam stitching skipped`, `resolution capped for safety`), and a low-spec
  toggle.

## Performance on mid-range hardware

Measured on exactly the machine this project targets:

| | |
|---|---|
| CPU | Intel Core i3-10105F, 4 cores / 8 threads |
| GPU | NVIDIA GeForce GTX 960, 4 GB VRAM (driver 582.28) |
| RAM | 15.9 GiB |
| Browser | headless Chrome, WebGL 2.0 via ANGLE/Direct3D11, 1600x900 |

Scene: the 11-part orbital assembly, 90 animation frames.

### Python side: converting the simulation to HTML

| Profile | Base points / edges | Build + export | CPU avg / peak | RSS peak | HTML |
|---|---:|---:|---:|---:|---:|
| `high` | 5,121 / 9,590 | 11.6 s | 17.9% / 30.7% | 118 MiB | 17.1 MiB |
| `max` | 9,402 / 18,111 | 20.8 s | 20.2% / 54.9% | 215 MiB | 15.9 MiBᵈ |

CPU percentages are of all 8 logical threads, so `high` averages ~1.4 busy
cores and `max` ~1.6, peaking at ~4.4 cores while NumPy assembles the dense
base frame. GPU utilization during conversion is ~1%: building geometry is
CPU-bound, and the GPU only appears when the page renders. ᵈ The `max` HTML is
smaller because its denser base frames hit the 20 MB payload budget and the
timeline was sampled to 45 frames.

### Browser side: what the viewer costs to draw

| Profile | Density | Points | Edges | Rebuild | FPS | GPU avg / peak | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 1x | 5,121 | 9,590 | — | 60.2 | 4% / 7% | 1,141 MiB |
| `high` | 2x | 14,711 | 19,180 | 7 ms | 60.1 | 5% / 11% | 1,137 MiB |
| `high` | 4x | 109,678 | 131,200 | 52 ms | 60.7 | 10% / 18% | 1,143 MiB |
| `max` | 1x | 9,402 | 18,111 | — | 60.2 | 5% / 11% | 1,135 MiB |
| `max` | 2x | 301,711 | 743,630 | 109 ms | 60.7 | 51% / 96% | 1,150 MiB |
| `max` | 4x | 426,231 | 1,000,844 | 139 ms | 56.5 | 63% / 99% | 1,170 MiB |

VRAM numbers include the desktop and browser baseline (~1.1 GiB on an idle
GTX 960); the marginal cost of a `max` 4x mesh is ~35 MiB.

### Does `max` actually close the gaps?

Measured from the rendered framebuffer at 4x, same camera, same scene, by
counting lit pixels inside the model's screen bounding box and the longest run
of empty pixels on any scanline:

| Profile | Coverage of bounding box | Widest empty run | Rows with gaps > 4 px |
|---|---:|---:|---:|
| `high` 4x | 28.4% | 162 px | 122 / 366 |
| `max` 2x | 42.9% | 128 px | 25 / 319 |
| `max` 4x | 41.3% | 96 px | **9 / 319** |

`max` at 4x removes 93% of the gappy scanlines and cuts the widest hole by 41%.
That is the "solid-like" behaviour the profile exists for.

### When to use which

- Use **`high`** for interactive iteration. It converts a 90-frame simulation in
  ~12 s, peaks under 120 MiB of Python RSS, keeps every resolution change under
  55 ms, and never leaves 60 FPS on this GPU.
- Use **`max`** when the render is the deliverable. Expect ~2x conversion time,
  ~2x build memory, a 100-140 ms stutter when switching to 2x/4x (the HUD keeps
  showing the previous frame's stats until it finishes), and 55-60 FPS once the
  mesh is up.
- On weaker hardware (integrated graphics, 2-core CPU) stay on `high` and use
  `1x`/`2x`. The viewer's own guards still apply: `resolution capped for safety`
  and `solid fill capped` mean the budget did its job.
- Only reach for `max` + `4x` if you have ≥4 GB of VRAM; at ~1M edges the line
  draw becomes GPU-bound (99% peak utilization measured).

Reproduce all of the above:

```bash
pip install -e ".[test]"
python examples/stress_test/run_stress.py profile --frames 90
```

That writes `examples/stress_test/output/profile.json` with the full per-stage
CPU/GPU samples, and prints the table from which the numbers above were taken.
The measurement module is `examples/stress_test/stress_sim/monitor.py`
(psutil for CPU/RSS, `nvidia-smi` for GPU utilization/VRAM/temperature — no CUDA
bindings required).

## Rendering and footprint

- One shared `THREE.BufferGeometry` is used by both the points and line draw
  calls. Positions/colors are vertex attributes; edges are an index buffer.
  No `THREE.Mesh` objects are created per point or edge.
- Frames update existing `BufferAttribute.array` buffers in place. Resolution
  changes allocate a new geometry and explicitly `.dispose()` the previous one.
- Vertex adjacency for smoothing is a **CSR pair of typed arrays**, not an array
  of JavaScript arrays, so a 400k-vertex `max` frame does not thrash the GC.
- Spatial hashing for part-seam stitching uses packed integer cell keys.
- Only `1x` geometry is embedded per frame, transformed frames are cached with
  a 120-frame / 96 MiB cap, and super-heavy frames skip seam stitching with a
  visible badge instead of stalling.
- The wheel contains no Three.js build, images, fonts, or generated HTML.

Surface-pass controls and guards live on `ViewerConfig`:

```python
ViewerConfig(
    surface_fill=True,
    surface_smoothing=True,
    surface_max_points=180_000,
    surface_max_edges=360_000,
    surface_seam_blend=True,
    solid_fill=True,              # max profile only
    solid_fill_max_k=6,          # sub-grid subdivision ceiling per cell
    solid_fill_smoothing_passes=2,
    max_surface_max_points=600_000,
    max_surface_max_edges=1_200_000,
)
```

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
3ddots run sim.py                 # prompt high/max, run once
3ddots run sim.py --quality max   # skip prompt
3ddots watch sim.py               # watch and refresh
3ddots-watch sim.py --once        # CI-friendly single run
3ddots-demo --quality max         # built-in interactive demo
python -m threeddots              # same demo
```

`3ddots-watch --open sim.py` opens `<stem>.html` after each run.

## Examples

```bash
python examples/human_wireframe.py      # articulated human wireframe
python examples/wave.py                 # animated parametric wave
python examples/spacecraft_test.py      # 6-part procedural spacecraft
```

### Stress-test project

A dedicated multi-module simulation lives in
[examples/stress_test](https://github.com/alymoh-99/3D-DOTS/tree/main/examples/stress_test).
It builds an 11-part orbital assembly with rotating habitat, solar wings,
radiators, articulated arm, engines, sensor dish, cargo pods, and a modal
shield — about 3,400 lines of Python, excluded from the wheel.

```bash
python examples/stress_test/run_stress.py validate
python examples/stress_test/run_stress.py benchmark
python examples/stress_test/run_stress.py export --quality max --frames 90
python examples/stress_test/run_stress.py profile --frames 90   # CPU/GPU/FPS
```

### Adapted upstream simulations

[examples/upstream](examples/upstream) ports six large, permissively-licensed
animated Python projects from GitHub to NumPy-only geometry and renders them
with this viewer — no Blender, no CUDA, no physics engine:

| Port | Upstream | ★ | License | Animation |
|---|---|---:|---|---|
| `orbital_cluster` | arda-guler/orbitSim3D | 78 | MIT | N-body cluster with Yoshida symplectic stepping + Kepler rings |
| `constellation` | satellogic/orbit-predictor | 151 | MIT | Walker constellation, J2 drift, links that appear and disappear |
| `sph_fluid` | Daniijs/simulacion-fluidos-sph | 0 | MIT | 3D WCSPH dam-break with a moving neighbour-graph skein |
| `wave_tank` | appleweiping/games103 | 2 | MIT | Shallow-water ripple tank (CFL-invariant leapfrog) |
| `rod_assembly` | GazzolaLab/PyElastica | 368 | MIT | Reduced Cosserat rods — coiling elastic arms |
| `lsystem_grove` | Hiestaa/3D-Lsystem | 12 | MIT | 3D bracketed L-systems growing symbol by symbol |

Rendered at `max` / `4x` on the reference machine, one measurement each:

| Port | 4x points / edges | FPS | Density switch |
|---|---:|---:|---:|
| `orbital_cluster` | 18,533 / 18,500 | 60.3 | 24 ms |
| `constellation` | 50,854 / 89,601 | 60.3 | 70 ms |
| `sph_fluid` | 66,330 / 89,348 | 60.3 | 73 ms |
| `wave_tank` | 532,577 / 1,199,978 | 40.3 | 244 ms |
| `rod_assembly` | 12,751 / 26,159 | 60.8 | 65 ms |
| `lsystem_grove` | 47,422 / 40,040 | 60.4 | 34 ms |

`wave_tank` is the deliberate worst case: a regular quad grid tessellates into
so many cells that the `max` budget is reached (532k points / 1.2M edges) and
the frame rate falls to 40 FPS. That is the ceiling doing its job, not a bug —
the HUD reports `solid fill capped`.

```bash
python examples/upstream/run_upstream.py list
python examples/upstream/run_upstream.py validate
python examples/upstream/run_upstream.py export orbital_cluster --quality max
python examples/upstream/run_upstream.py live sph_fluid
```

Each port documents exactly what was reimplemented and every deviation, keeps
the upstream MIT copyright/permission notice in `examples/upstream/licenses/`,
and is covered by a per-port physics test plus a shared contract test.

![constellation port at max 4x](assets/viewer-constellation.png)

*`constellation` at `max` / `4x`: the Walker-Delta shell and the Earth graticule
rendered as 50,854 vertices and 89,601 edges at 60 FPS. The inter-satellite
links are recomputed every frame, so the edge set changes as the animation
plays.*

## Package layout

```text
src/threeddots/
  data.py          # point/edge/color normalization
  edges.py         # polyline, grid, radius, k-NN, decimation, densification
  subdivision.py   # vectorized edge splitting with colors and part ids
  model.py         # ConnectedModel, parts, high/max quality, payload
  viewer.py        # Three.js HTML, solid fill, live server, export, show
  cli.py           # 3ddots / 3ddots-watch quality workflow
  demo.py          # built-in orbital wave
  __main__.py
examples/
  stress_test/     # orbital-assembly stress + CPU/GPU profile harness
  upstream/        # adapted GitHub simulations (not packaged)
assets/            # README screenshots
tools/             # JS syntax check, headless viewer probe, capture script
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
| `resolve_quality`, `quality_scale`, `quality_budgets` | `high`/`max` scaling and budgets |
| `QUALITY_SCALES`, `DEFAULT_PART_COLORS` | Quality/part configuration |
| `connect_adjacent`, `connect_grid`, `build_radius_edges`, `knn_edges` | Edge builders |
| `densify_graph`, `decimate_graph`, `subset_graph` | Graph density helpers |
| `subdivide_edges_with_attributes` | Vectorized geometry + color + part interpolation |

## Tests

```bash
pytest                                    # library suite
python -m pytest examples/stress_test/tests -q   # stress harness
python -m pytest examples/upstream/tests -q      # adapted ports
python tools/check_viewer_js.py           # embedded JS syntax + payload contract
```

The library suite covers geometry validation, edge index bounds, density
scaling, `high`/`max` quality scaling and budgets, removal of the old `medium`
profile, dynamic part counts, part remapping and palette generation, black-color
guardrails, payload trimming, live `/api/frame` responses, solid-fill
configuration, wheel/sdist packaging guarantees, auto naming, and the CLI watch
workflow.

## Publishing and downloads

See [PUBLISHING.md](https://github.com/alymoh-99/3D-DOTS/blob/main/PUBLISHING.md)
for the terminal command reference, GitHub upload/release steps, PyPI
publishing, and the commands other people use to install from GitHub or a wheel.

## Notes

- The HTML viewer requires network access to load the pinned Three.js CDN build.
- `high` and `max` affect generator sampling. Static point arrays cannot be
  re-sampled by quality; the browser-side subdivision/fill still increases their
  visual density.
- Standalone `4x` is a geometric subdivision plus area fill of the base
  geometry, not an exact re-evaluation of a higher-resolution Python callback.
  Use `show()` when exact Python geometry at every resolution is required.
- Area fill infers cells from triangle/quad cycles in the wireframe. Open or
  highly irregular graphs yield fewer filled patches; subdivision and smoothing
  still apply, and the badge strip reports how many cells were filled.
- Extremely long animations at `max` can trip the payload budget; the exporter
  samples the timeline and says so in the viewer.
