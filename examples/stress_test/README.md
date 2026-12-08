# Orbital Assembly — 3D DOTS stress test

A self-contained, multi-module simulation that exercises every important part
of `threeddots`:

- thousands of generated vertices and edges;
- 11 independently colored parts;
- time-varying kinematics, deformation, thermal physics, and orbital motion;
- `1x`, `2x`, and `4x` resolution;
- the `high` and `max` quality profiles, including the dense solid-fill pass;
- live Python re-evaluation, standalone export, part color customization, and
  safety caps;
- CPU/GPU/RAM measurement of the whole conversion (`profile` command).

It is intentionally **outside** `src/threeddots` and is not imported by the
installed package. The wheel does not include this directory.

---

## Quick start

From the repository root:

```bash
# Install the library in editable mode once
pip install -e ".[test]"

cd examples/stress_test

# Validate the scene and print the 11 parts
python run_stress.py validate

# Build the quality/resolution matrix
python run_stress.py benchmark

# Export a standalone HTML snapshot
python run_stress.py export --quality max --frames 90

# Measure CPU/GPU/VRAM/FPS of the conversion and the rendered page
python run_stress.py profile --frames 90

# Start the live Python server (opens a browser)
python run_stress.py live --quality high --frames 90
```

If you are running from a source checkout without installing the library:

```bash
# Windows PowerShell
$env:PYTHONPATH = "src;examples\stress_test"
python examples/stress_test/run_stress.py validate

# macOS / Linux
PYTHONPATH=src:examples/stress_test python examples/stress_test/run_stress.py validate
```

---

## Project layout

```text
examples/stress_test/
  run_stress.py                  # thin launcher
  stress_sim/
    config.py                    # high/max detail, budgets, stats
    mathutils.py                 # vectors, bases, curves, modal helpers
    mesh.py                      # MeshBuilder / MeshData (wireframe assembly)
    parts.py                     # 11-part enum, palette, descriptions
    orbital.py                   # analytic orbit, sun, attitude, tracking
    dynamics.py                  # oscillators, membrane, arm, cargo, engines
    thermal.py                   # lumped thermal model and scalar mappings
    scene.py                     # StationScene orchestrator
    adapter.py                   # threeddots model builder + validation
    benchmark.py                 # resolution/quality stress matrix
    monitor.py                   # CPU/GPU/RAM sampling + reporting
    cli.py                       # run_stress command interface
    subsystems/
      base.py                    # BuildContext / Subsystem protocol
      core.py                    # spine, collars, utility conduits
      habitat.py                 # rotating torus, spokes, windows, ladders
      solar.py                   # port/starboard booms and PV grids
      radiators.py               # heat-rejection wings, coolant channels
      arm.py                     # 3-link articulated docking arm
      engines.py                 # 4 gimballed bells and pulsed plumes
      sensor.py                  # mast, parabolic dish, array vanes
      cargo.py                   # carousel pods, rails, clamps
      shield.py                  # deployable umbrella with modal ripple
      connectors.py              # inter-module trusses and braces
  tests/
    test_mathutils.py
    test_mesh.py
    test_scene.py
    test_benchmark.py
```

About **3,500 lines of Python** before the README.

---

## The 11 parts

| Id | Part | What it stresses |
|---:|---|---|
| 0 | Core | long cylinders, collars, longitudinal ribs, curved truss work |
| 1 | Habitat | torus grids, close-u/close-v topology, grid density, rotation |
| 2 | Solar Left | gimballed planar grids, diagonal cells, tracking motion |
| 3 | Solar Right | mirrored part coloring and independent panel seams |
| 4 | Radiator Left | modal panel ripple, coolant polylines, thermal scalars |
| 5 | Radiator Right | mirrored deformation and part-level color control |
| 6 | Docking Arm | forward kinematics, tube chains, joint rings, gripper |
| 7 | Engines | gimbal transforms, exhaust pulse rings, high-heat scalars |
| 8 | Sensor Mast | parabolic rings, radial ribs, mast rotation |
| 9 | Cargo | moving pods, clamps, rotating carousel positions |
| 10 | Shield | large curved surface grid with modal ripple and struts |

Dynamic part counts are handled by `threeddots`; the station uses 11 explicitly
and does not rely on any fixed count in the library.

---

## Animation

Every subsystem is a pure function of simulated time `t`:

- the habitat rotates and breathes;
- solar wings track the sun with a small hunting motion;
- radiators and shield oscillate using modal membrane solvers;
- the docking arm's three joints sweep through bounded limits;
- engines pulse and gimbal independently;
- cargo pods orbit the rail;
- the station's orbital altitude and illumination vary.

Because frames are analytic, timeline scrubbing to frame `N` produces exactly
the same geometry as playing to `N`.

---

## Resolution and quality

The default quality is `high`. `max` asks every subsystem for 35% more
segments and turns `2x`/`4x` into a dense, area-tessellated surface.

| Quality | Generator sampling | At 2x | At 4x |
|---|---:|---|---|
| `high` | 100% | subdivision only | centroid fill + smoothing |
| `max` | 135% | sub-grid tessellation | sub-grid tessellation (denser) |

Observed one-frame generation counts (no viewer subdivision), `points / edges`:

| Quality | 0.5x | 1x | 2x | 4x | 4x build |
|---|---:|---:|---:|---:|---:|
| `high` | 1,771 / 3,096 | 5,121 / 9,590 | 22,431 / 44,839 | 121,959 / 257,441 | 2.6 s |
| `max` | 2,451 / 4,394 | 9,402 / 18,111 | 45,507 / 93,087 | 267,446 / 575,215 | 5.3 s |

`max`/`high` point ratio at 4x is **2.19x**. The 4x `max` build is deliberately
a stress case: five seconds of NumPy on four cores.

What the browser then does with those base frames (measured on the reference
machine):

| Quality | 1x points / edges | 2x | 4x | 4x FPS | 4x rebuild |
|---|---:|---:|---:|---:|---:|
| `high` | 5,121 / 9,590 | 14,711 / 19,180 | 109,678 / 131,200 | 60.7 | 52 ms |
| `max` | 9,402 / 18,111 | 301,711 / 743,630 | 426,231 / 1,000,844 | 56.5 | 139 ms |

Density is capped by `ViewerConfig` (`max_surface_max_points=600_000`,
`max_surface_max_edges=1_200_000`); the HUD reports `solid fill capped`,
`seam stitching skipped`, or `resolution capped for safety` when a guard fires.

---

## CPU / GPU measurement

`run_stress.py profile` wraps the conversion in
`stress_sim.monitor.ResourceMonitor` and also drives the exported page in
headless Chrome through `tools/viewer_probe.mjs`.

```bash
python run_stress.py profile --frames 90                       # both profiles
python run_stress.py profile --quality max --densities 1 2 4   # one profile
python run_stress.py profile --no-browser                      # Python side only
python run_stress.py profile --screenshot assets/station.png   # also capture PNG
```

What it records:

- wall time for the model build and the HTML export;
- system CPU % (average and peak) and the process CPU %;
- resident-set-size start/peak/delta in MiB;
- GPU name, utilization %, VRAM used/total, temperature, power, SM clock —
  sampled from `nvidia-smi` (no CUDA bindings needed);
- per-density browser numbers: point/edge counts, rebuild milliseconds, real
  rendered FPS, JS heap, WebGL renderer string, and a framebuffer coverage
  metric that counts gaps.

`nvidia-smi` and `psutil` are optional: without them the report simply omits
GPU/CPU detail instead of failing.

### Reference results (Intel i3-10105F, GTX 960 4 GB, 16 GB RAM)

90-frame model, headless Chrome 1600x900:

```text
high: build+export  11.6 s   cpu 17.9% avg / 30.7% peak   rss 118 MiB (+78)
      4x          109,678 pts / 131,200 edges  60.7 fps  coverage 28.4%
max:  build+export  20.8 s   cpu 20.2% avg / 54.9% peak   rss 215 MiB (+128)
      4x          426,231 pts / 1,000,844 edges  56.5 fps  coverage 41.3%
```

Coverage is the fraction of the model's screen-space bounding box that is lit.
At 4x, `max` also reduces the number of scanlines containing a gap wider than
4 px from **122/366** (`high`) to **9/319** — that is the gap-free behaviour the
profile exists for.

### What each profile consumes

| | `high` | `max` |
|---|---|---|
| Python build + export (90 frames) | ~12 s | ~21 s |
| Peak Python RSS | ~120 MiB | ~215 MiB |
| CPU utilisation | ~1.4 cores avg | ~1.6 cores avg, ~4.4 peak |
| HTML size | 17.1 MiB | 15.9 MiB (timeline sampled to 45 frames) |
| VRAM (marginal, 4x) | ~0 MiB over 1x | ~35 MiB over 1x |
| 4x FPS on a GTX 960 | 60.7 | 56.5 |

**Guidance:** iterate on `high`; render on `max`. Reach for `max` + `4x` only
with ≥4 GB VRAM — at ~1M edges the line draw becomes GPU-bound (99% peak
utilization measured). On integrated graphics, stay on `high` and `1x`/`2x`.

---

## What each subsystem tests

| Area | Exercise |
|---|---|
| `mathutils` | rotation matrices, orthonormal frames, rings, curves, modal waves |
| `mesh` | de-duplicated undirected edges, grids, tubes, boxes, rings, part tags |
| `core` | nested rings/bridges, longitudinal ribs, utility conduits |
| `habitat` | closed torus topology, radial spokes, window panels, rotation |
| `solar` | multi-panel grids with diagonals, gimbal tracking, mirrored parts |
| `radiators` | membrane deformation, coolant tubes, thermal scalar fields |
| `arm` | articulated kinematics, bounded joints, tube chains, end effector |
| `engines` | gimbal tilt, exhaust ring animation, heat gradients |
| `sensor` | parabolic rings, radial ribs, rotating dish |
| `cargo` | moving pods, rail clamps, carousel phase |
| `shield` | large curved grid, modal ripple, support struts |
| `connectors` | inter-part trusses and seam blending |
| `monitor` | CPU/GPU sampling, report aggregation, graceful degradation |

The source cells intentionally include quads, triangles, open grids, closed
torus rings, and open tubes so the viewer's cell inference behaves differently
across the station.

---

## Testing

Run only the isolated stress-test suite:

```bash
python -m pytest examples/stress_test/tests -q
```

Covers vector/rotation/curve math, mesh de-duplication and index safety, part
count and id ranges, animation moving geometry without changing topology,
`high`/`max` and resolution scaling, payload/part colors/live evaluation, the
benchmark table and budget helpers.

Root package tests remain separate:

```bash
pytest -q
```

---

## CLI reference

```bash
python run_stress.py validate
python run_stress.py benchmark
python run_stress.py benchmark --bench-resolutions 1 2 4
python run_stress.py summary --quality max --frames 4
python run_stress.py export --quality max --frames 90 --output preview.html
python run_stress.py export --quality high --frames 90 --output preview.html --open
python run_stress.py live --quality max --frames 90 --no-open
python run_stress.py profile --frames 90 --screenshot assets/station.png
```

Useful flags:

```text
--quality high|max
--frames N
--fps F
--resolution R
--seed N
--static
--no-connectors
--no-micro-details
--output PATH
--no-open / --open

profile only:
--output-dir DIR        where the measured HTML is written (default: output)
--json PATH             full measurement record (default: output/profile.json)
--densities 1 2 4       viewer detail levels to measure
--no-browser            Python-side measurement only
--width / --height      headless viewport (default 1600x900)
--measure MS            how many ms of rendered frames to average
--screenshot PATH       capture a PNG of the densest browser run
```

`--static` freezes all time-dependent fields for deterministic stress runs.
`--no-connectors` removes inter-module trusses; `--no-micro-details` removes
small windows, ladders, and star-tracker cans.

---

## Output and Git hygiene

Generated HTML files are ignored by the repository's root `.gitignore`. This
directory additionally ignores:

```text
__pycache__/
*.html
output/
.pytest_cache/
```

Export to `output/` for local experiments:

```bash
python run_stress.py export --output output/station.html
python run_stress.py profile            # writes output/profile.json + HTML
```

No generated HTML, benchmark JSON, build cache, or virtual environment should
be committed.

---

## Performance troubleshooting

- Start with `high`, `1x`, and `--frames 60`.
- Use `2x` before `4x`; `max` + `4x` intentionally stress-tests the solid-fill
  pass.
- If the viewer reports `solid fill capped` or `resolution capped for safety`,
  that is the guard working. Lower the scene resolution, use `high`, or raise
  the `ViewerConfig` ceilings deliberately.
- `seam stitching skipped` appears above 300k vertices by design; the geometry
  is still dense, it just stops blending part boundary colors.
- If the exported HTML is large, reduce `--frames`; each base frame carries
  points, edges, and part ids. `max` frames are bigger, so long animations can
  hit `max_payload_bytes` and get timeline-sampled (the viewer says so).
- The HTML viewer needs network access for the pinned Three.js/OrbitControls
  CDN.
- Keep generated output out of Git; use a release artifact or GitHub Pages if
  you want to publish a preview.
