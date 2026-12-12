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
                                              exact edge subdivision
                                              + validated cell fill
                                              + in-cell relaxation + part colors
```

Two quality profiles replace the old naming: **`high`** (everyday) and
**`max`** (fills the cells the wireframe defines). Both are *shape-preserving*:
`1x`, `2x` and `4x` draw the same surface. Density splits existing edges and
fills real cells — it never moves a vertex, never invents a line across empty
space, and never draws outside the `1x` silhouette.

![high vs max at 4x](assets/quality-high-vs-max.png)

*Same camera, same scene, same 4x multiplier. Left: `high`, which inserts one
centroid per cell. Right: `max`, which tessellates each cell into a sub-grid.
Cell interiors close on the right; the surface does not move on either side.*

## Shape preservation

The page embeds only the `1x` geometry and derives every other density in
JavaScript. That derivation is allowed to add vertices, not to change the model,
so the transform is checked against four invariants at every multiplier:

| Invariant | Meaning |
|---|---|
| bounding box | the dense bounding box must match `1x` (of the box diagonal) |
| longest edge | no dense edge may be much longer than the longest base edge |
| stray edges | no dense edge may be longer than 3x the base 99th-percentile edge |
| silhouette | no dense pixel may be drawn outside the `1x` silhouette's hull |

```bash
node tools/shape_probe.mjs --url file:///abs/viewer.html --densities 1,2,4
```

Measured on the reference machine (density `1x` is the reference, so its rows are
trivially clean):

| Scene | Density | Points / edges | Bbox drift | Stray edges | Outside silhouette |
|---|---|---:|---:|---:|---:|
| orbital assembly (`max`) | 1x | 9,402 / 18,111 | — | 0 | 0% |
| | 2x | 254,532 / 617,345 | 0% | 0 | 0% |
| | 4x | 355,875 / 812,952 | 0% | 0 | 0% |
| UV sphere grid (`max`) | 1x | 1,200 / 2,208 | — | 0 | 0% |
| | 2x | 8,602 / 20,918 | 0% | 0 | 0% |
| | 4x | 29,548 / 66,756 | 0% | 0 | 0% |

The upstream ports and the stress scene are covered by the same probe. It exists
because 0.2.0 shipped a regression that this table would have caught immediately:
solid-fill patches were indexed relative to their own scratch buffer instead of
the combined frame, so every patch line was wired to the first vertices of the
model. At `2x`/`4x` that produced 61,235 edges stretching far past any base edge,
a longest edge 5.4x the base maximum, and 25% of the lit pixels drawn outside the
`1x` silhouette — the shredded shapes the profile was wrongly blamed for.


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
  high  everyday profile: full-resolution sampling and a single centroid per
        cell at 4x. Comfortable on integrated graphics and older discrete
        GPUs; ~120k edges at 4x on a mid-range desktop.
  max   fills the surface: +35% generator sampling and area-tessellated cells
        at 2x and 4x. Roughly 2x the CPU time and 1.5x the frame buffer of
        high; best on 4GB+ GPUs. Budgets still cap points/edges so a heavy run
        degrades gracefully instead of freezing.
```

| | `high` | `max` |
|---|---|---|
| Generator sampling | 100% | 135% |
| Surface pass | 4x only | 2x **and** 4x |
| Surface technique | one centroid + spokes per valid cell | sub-grid tessellation with a diagonal per sub-cell |
| Cell inference | proven 3-/4-cycles only | proven 3-/4-cycles only |
| Relaxation | patch interiors only | patch interiors only |
| Simulation vertices | never moved | never moved |
| Part-seam stitching | yes, touching parts only | yes, touching parts only (up to 300k vertices) |
| Default frame budget | 120k points / 240k edges | 240k points / 480k edges |
| Browser budget | 180k points / 360k edges | 600k points / 1.2M edges |
| Typical use | laptops, iGPUs, quick iteration | surface-heavy models, showcase renders |

The profile is exported to the simulation as `THREEDDOTS_QUALITY` and read by
`ConnectedModel.from_callback` (or stored by `from_arrays`) when no explicit
`quality=` is given. `high` samples generators at 100% resolution, `max` at
135%, so the same `4x` detail starts from very different base geometry.
Direct `python sim.py` runs default to `high`; set the environment variable to
override. `3ddots run --quality max sim.py` is the explicit form.

The old `medium` profile is gone. Passing it raises a `ValueError` that names
the replacement profiles instead of failing silently.

## How `max` fills the surface

The `high` pass inserts **one centroid** per cell, which extends the graph but
leaves the cell interior empty. `max` replaces that with an **area-based
tessellation**:

1. Cells are inferred once from the sparse base wireframe, where neighbourhood
   inference is cheap. Inference is deliberately strict: a triangle needs all
   three edges and a non-zero area, a quad needs all four sides with **no**
   diagonal already present (otherwise the cell is two triangles), and the
   4-cycle must be simple — a bow-tie coming from a pick-any-common-neighbour
   search is rejected instead of being filled with a folded patch.
2. The base wireframe is subdivided to the requested multiplier. Every new
   vertex is an exact linear interpolation of an existing edge, so subdivision
   samples the same polylines more finely and cannot move the surface.
3. Each cell is tessellated into a `k x k` sub-grid (barycentric for triangles)
   with `k` chosen so the patch spacing matches the subdivided wireframe
   spacing: `k = clamp(round(face_edge / (median_edge / multiplier)), 2, 6)`.
   Sub-cells are bounded on all four sides and carry a diagonal. Corners reuse
   the original vertex indices, and patch vertices are addressed from the
   *combined* frame, keeping the patch watertight with the simulation geometry.
4. Patch interior vertices are relaxed to even out the sub-grid. Vertices that
   came from the simulation are copied verbatim — not "lightly moved" — so a
   `4x` frame is the `1x` frame plus fill, never a re-shaped model.
5. Nearby cross-part boundary vertices are stitched only when the gap is
   smaller than one edge length, i.e. when the parts genuinely touch. A
   radius-relative threshold would bridge real holes between separate parts and
   drape a web over the model.

Everything runs in one browser pass, cached per frame and density. Budgets are
checked **per patch** before a byte is allocated, so a slab that would exceed
the point/edge ceiling stops filling and the HUD reports
`solid fill capped` instead of freezing. As a last safeguard, any generated
vertex is clamped into the base bounding box.

## Resolution and animation

The **Resolution** section offers exactly `1x`, `2x`, and `4x`:

- Python evaluates and embeds only the base (`1x`) geometry, once per frame.
- `2x`/`4x` build the dense mesh in JavaScript: exact edge subdivision with
  shared midpoints, validated cell fill (in `max`), in-cell relaxation, and
  seam stitching. `2x` means two segments per edge and `4x` four — no hidden
  extra level.
- Changing resolution disposes the old geometry and rebuilds the WebGL buffers;
  it never merely scales point sprites.
- Vertex markers shrink with density (`1/sqrt` of the multiplier), so a dense
  frame does not turn into a bright fog that hides the lines.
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

*The 11-part orbital-assembly stress scene at `max` / `4x`: 355,875 points,
812,952 edges, 11 parts, 60 FPS on a GTX 960. The dense frame is the `1x` frame
plus fill — the silhouette and the bounding box are unchanged.*

- Solid `#000000` background.
- True `THREE.Points` **vertices** connected by `THREE.LineSegments`. Vertex
  markers are intentionally small and semi-transparent; clean connected edges
  carry the silhouette. They shrink with `1/sqrt(density)` so a 4x frame does
  not turn into a fog of overlapping sprites, and a **Vertices** toggle can hide
  them entirely.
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

Measured 2026-12-12 on the machine above, 90 frames:

| Profile | Base points / edges | Build + export | Process CPU | RSS peak | HTML |
|---|---:|---:|---:|---:|---:|
| `high` | 5,121 / 9,590 | 28.7 s | 81% | 83 MiB | 17.1 MiB |
| `max` | 9,402 / 18,111 | 51.8 s | 83% | 212 MiB | 15.9 MiBᵈ |

Process CPU is the build process as a share of one core (the box has 8 logical
threads), so `high` keeps ~0.8 cores busy. GPU utilization during conversion is
~1%: building geometry is CPU-bound, and the GPU only appears when the page
renders. ᵈ The `max` HTML is smaller because its denser base frames hit the
20 MB payload budget and the timeline was sampled to 45 frames.

These are wall-clock numbers on a shared desktop (OneDrive sync and the usual
background load included); the same code has been measured at roughly half these
times on an otherwise idle machine, so treat them as an upper bound.

### Browser side: what the viewer costs to draw

1600x900, same scene, one headless-Chrome run per row:

| Profile | Density | Points | Edges | Rebuild | FPS | GPU avg / peak | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | 1x | 5,121 | 9,590 | — | 60.2 | 8% / 13% | 3,082 MiB |
| `high` | 2x | 14,711 | 19,180 | 10 ms | 60.6 | 8% / 14% | 3,241 MiB |
| `high` | 4x | 99,174 | 118,272 | 147 ms | 60.2 | 10% / 21% | 3,237 MiB |
| `max` | 1x | 9,402 | 18,111 | — | 59.7 | 7% / 14% | 3,084 MiB |
| `max` | 2x | 254,532 | 617,345 | 294 ms | 60.5 | 23% / 42% | 3,272 MiB |
| `max` | 4x | 355,875 | 812,952 | 308 ms | 60.1 | 25% / 54% | 3,269 MiB |

VRAM readings include this desktop's baseline: an idle GTX 960 in this session
reported 3,280 MiB with the desktop and browser profile already resident, so the
marginal cost of a `max` 4x mesh is ~190 MiB.

### Does `max` actually close the gaps?

Only where the wireframe defines a cell. Mesh-like models (grids, graticules,
panels, tanks) become surfaces; scaffolding-like models (clusters, booms) have
nothing legitimate to fill and keep their lines. Measured from the rendered
framebuffer at 1280x720, same camera, by counting lit pixels inside the model's
screen bounding box and the longest empty run on any scanline:

| Scene | Quality / density | Coverage of bbox | Widest empty run | Rows with gaps > 4 px |
|---|---|---:|---:|---:|
| UV sphere grid | `1x` (reference) | 48.6% | 21 px | 270 / 285 |
| UV sphere grid | `max` 2x | 77.4% | 4 px | **0 / 285** |
| UV sphere grid | `max` 4x | 78.2% | **1 px** | **0 / 285** |
| orbital assembly | `max` 1x | 26.5% | 140 px | 102 / 248 |
| orbital assembly | `high` 4x | 28.0% | 130 px | 96 / 284 |
| orbital assembly | `max` 4x | 27.2% | 138 px | 84 / 248 |

`max` turns a 24x48 sphere grid into a solid body with no gappy scanlines and a
1 px widest hole. On the orbital assembly — mostly open rings and struts — the
same pass fills the cells that exist and leaves the rest as clean wireframe,
because inventing the missing surface is exactly what used to deform the model.

### When to use which

- Use **`high`** for interactive iteration. It keeps every resolution change
  under ~150 ms on this GPU and never leaves 60 FPS.
- Use **`max`** when the render is the deliverable and the model is
  surface-like. Expect ~2x conversion time, ~2x build memory, a 260-310 ms
  stutter when switching to 2x/4x (the HUD keeps showing the previous frame's
  stats until it finishes), and 60 FPS once the mesh is up.
- On weaker hardware (integrated graphics, 2-core CPU) stay on `high` and use
  `1x`/`2x`. The viewer's own guards still apply: `resolution capped for safety`
  and `solid fill capped` mean the budget did its job.
- Reach for `max` + `4x` only with ≥4 GB of VRAM; at ~1M edges the line draw
  becomes GPU-bound.

Reproduce all of the above:

```bash
pip install -e ".[test]"
python examples/stress_test/run_stress.py profile --frames 90
```

That writes `output/profile.json` (relative to the working directory) with the
full per-stage CPU/GPU samples, and prints the table from which the numbers above
were taken. The measurement module is
`examples/stress_test/stress_sim/monitor.py` (psutil for CPU/RSS, `nvidia-smi`
for GPU utilization/VRAM/temperature — no CUDA bindings required).

## Rendering and footprint

- One shared `THREE.BufferGeometry` is used by both the points and line draw
  calls. Positions/colors are vertex attributes; edges are an index buffer.
  No `THREE.Mesh` objects are created per point or edge.
- Frames update existing `BufferAttribute.array` buffers in place. Resolution
  changes allocate a new geometry and explicitly `.dispose()` the previous one.
- Vertex adjacency for relaxation is a **CSR pair of typed arrays**, not an array
  of JavaScript arrays, so a 400k-vertex `max` frame does not thrash the GC.
- Spatial hashing for part-seam stitching uses packed integer cell keys, and
  only vertices that already touch another part are hashed or compared.
- Only `1x` geometry is embedded per frame, transformed frames are cached with
  a 120-frame / 96 MiB cap, and super-heavy frames skip seam stitching with a
  visible badge instead of stalling.
- The wheel contains no Three.js build, images, fonts, or generated HTML.

Surface-pass controls and guards live on `ViewerConfig`:

```python
ViewerConfig(
    surface_fill=True,
    surface_smoothing=True,       # relaxes generated vertices only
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

`surface_smoothing` is the in-cell relaxation described above: the vertex list is
split at `anchorCount`, and everything before it is copied verbatim. Turning it
off changes how evenly a patch interior is sampled, never the surface.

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

Rendered at `max` / `4x` on the reference machine, one measurement each at
1280x720. Every port also passes the shape probe at `2x` and `4x` (zero stray
edges, zero geometry outside the `1x` silhouette):

| Port | 4x points / edges | Filled cells | FPS | Density switch |
|---|---:|---:|---:|---:|
| `orbital_cluster` | 18,533 / 18,500 | 0 | 60.1 | 43 ms |
| `constellation` | 37,624 / 52,293 | 428 | 60.1 | 101 ms |
| `sph_fluid` | 66,330 / 90,455 | 168 | 60.9 | 115 ms |
| `wave_tank` | 532,577 / 1,199,978 | 18,183 | 60.4 | 492 ms |
| `rod_assembly` | 9,151 / 14,922 | 230 | 60.6 | 44 ms |
| `lsystem_grove` | 47,422 / 40,040 | 0 | 61.2 | 72 ms |

`wave_tank` is the deliberate worst case: a regular quad grid defines so many
cells that the `max` budget is reached (532k points / 1.2M edges) and the
density switch takes half a second. That is the ceiling doing its job, not a
bug — the HUD reports `solid fill capped`, and the shape stays exact.

`orbital_cluster` and `lsystem_grove` expose no cells at all (a particle cluster
and a branching line skeleton), so their `4x` frames are pure subdivision — the
same polylines, sampled finer. That is the intended result, not a failure to
fill.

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
rendered as 37,624 vertices and 52,293 edges at 60 FPS. The graticule's cells are
real quads, so they are filled; the links between satellites are recomputed every
frame, so the edge set changes as the animation plays.*

## Package layout

```text
src/threeddots/
  data.py          # point/edge/color normalization
  edges.py         # polyline, grid, radius, k-NN, decimation, densification
  subdivision.py   # vectorized edge splitting with colors and part ids
  model.py         # ConnectedModel, parts, high/max quality, payload
  viewer.py        # Three.js HTML, validated cell fill, live server, export, show
  cli.py           # 3ddots / 3ddots-watch quality workflow
  demo.py          # built-in orbital wave
  __main__.py
examples/
  stress_test/     # orbital-assembly stress + CPU/GPU profile harness
  upstream/        # adapted GitHub simulations (not packaged)
assets/            # README screenshots + capture metrics
tools/
  viewer_probe.mjs     # headless FPS / coverage / screenshot probe
  shape_probe.mjs      # density shape-preservation probe (2x/4x vs 1x)
  lib/probe_cdp.mjs    # shared Chrome DevTools plumbing for both probes
  check_viewer_js.py   # embedded JS syntax + payload contract
  capture_readme_assets.py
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

# browser shape regression (needs Node + Chrome + the Three.js CDN)
THREEDDOTS_BROWSER_TESTS=1 pytest tests/test_shape_preservation.py -q
```

The library suite covers geometry validation, edge index bounds, density
scaling, `high`/`max` quality scaling and budgets, removal of the old `medium`
profile, dynamic part counts, part remapping and palette generation, black-color
guardrails, payload trimming, live `/api/frame` responses, solid-fill
configuration, wheel/sdist packaging guarantees, auto naming, and the CLI watch
workflow.

`tests/test_shape_preservation.py` is the one that guards this release: it
renders a cell-free multi-part scaffold and a UV sphere grid in headless Chrome
at `1x`/`2x`/`4x` and asserts that the dense frames never move the bounding box,
never produce a stray long edge, never draw outside the base silhouette, and
that the sphere really does become solid while the scaffold does not.

## Publishing and downloads

See [PUBLISHING.md](https://github.com/alymoh-99/3D-DOTS/blob/main/PUBLISHING.md)
for the terminal command reference, GitHub upload/release steps, PyPI
publishing, and the commands other people use to install from GitHub or a wheel.

## Notes

- The HTML viewer requires network access to load the pinned Three.js CDN build.
- `1x`, `2x` and `4x` are the same surface. Subdivision only samples existing
  polylines more finely, and fill only closes cells the wireframe already
  defines, so a denser frame can be laid over the `1x` frame pixel for pixel.
- `high` and `max` affect generator sampling. Static point arrays cannot be
  re-sampled by quality; the browser-side subdivision/fill still increases their
  visual density.
- Standalone `4x` is a geometric subdivision plus validated cell fill of the base
  geometry, not an exact re-evaluation of a higher-resolution Python callback.
  Use `show()` when exact Python geometry at every resolution is required.
- Cell inference is conservative on purpose: open or highly irregular graphs
  yield fewer filled patches, and a model with no 3-/4-cycles gets no fill at
  all. The badge strip reports how many cells were filled, and
  `tools/shape_probe.mjs` proves nothing moved.
- Extremely long animations at `max` can trip the payload budget; the exporter
  samples the timeline and says so in the viewer.
