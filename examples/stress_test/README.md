# Orbital Assembly — 3D DOTS stress test

A self-contained, multi-module simulation that exercises every important part
of `threeddots`:

- thousands of generated vertices and edges;
- 11 independently colored parts;
- time-varying kinematics, deformation, thermal physics, and orbital motion;
- `1x`, `2x`, and `4x` resolution;
- `medium` and `high` quality profiles;
- live Python re-evaluation, standalone export, part color customization, and
  safety caps.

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

# Build the stress matrix
python run_stress.py benchmark

# Export a standalone HTML snapshot
python run_stress.py export --quality high --frames 90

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
    config.py                    # quality/resolution detail, budgets, stats
    mathutils.py                 # vectors, bases, curves, modal helpers
    mesh.py                      # MeshBuilder / MeshData (wireframe assembly)
    parts.py                     # 11-part enum, palette, descriptions
    orbital.py                   # analytic orbit, sun, attitude, tracking
    dynamics.py                  # oscillators, membrane, arm, cargo, engines
    thermal.py                   # lumped thermal model and scalar mappings
    scene.py                     # StationScene orchestrator
    adapter.py                   # threeddots model builder + validation
    benchmark.py                 # resolution/quality stress matrix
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

About **3,400 lines of Python** before the README.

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
and does not rely on any fixed count in the library. The viewer's part color
panel lists all 11 and every part can be recolored independently.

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
the same geometry as playing to `N`. Edge topology is stable for a given
resolution/quality; density changes only from the viewer's subdivision and
surface pass.

---

## Resolution and quality

The default quality is `medium`. Set `high` for the dense profile.

| Quality | Generator sampling | At 4x |
|---|---:|---|
| medium | 84% | lighter, ~70% of high surface density |
| high | 100% | dense surface fill + anchored smoothing |

Observed one-frame generation counts (no viewer subdivision):

| Quality | 0.5x | 1x | 2x | 4x |
|---|---:|---:|---:|---:|
| medium | 1,728 / 3,012 | 3,716 / 6,847 | 14,721 / 28,953 | 78,086 / 162,673 |
| high | 1,771 / 3,096 | 5,121 / 9,590 | 22,431 / 44,839 | 121,959 / 257,441 |

`points / edges` at each resolution. Build times at high 4x are roughly
3–5 seconds on the test machine; this is deliberately a stress case.

In the viewer:

- `1x` embeds the Python base frame;
- `2x` and `4x` subdivide edges and rebuild buffers;
- high + `4x` adds face-centroid fill, seam stitching, and Laplacian smoothing;
- the browser safety cap can show `resolution capped for safety`;
- the cache is byte-capped and frames are cached only up to 120 entries.

A local browser run of the high-4x preview showed approximately:

```text
119,320 points / 144,056 edges / 11 parts / ~60 FPS
surface fill: 6,157 inferred faces, 5,142 seam vertices
```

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

The source cells intentionally include quads, triangles, open grids, closed
torus rings, and open tubes so the viewer's face inference behaves differently
across the station.

---

## Testing

Run only the isolated stress-test suite:

```bash
python -m pytest examples/stress_test/tests -q
```

Tests cover:

- vector/rotation/curve math;
- mesh de-duplication and index safety;
- part count and part id range;
- animation moves geometry while preserving base topology;
- medium/high and resolution scaling;
- model payload, part colors, and live evaluation;
- benchmark table and budget helpers.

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
python run_stress.py summary --quality high --frames 4
python run_stress.py export --quality high --frames 90 --output preview.html
python run_stress.py export --quality medium --frames 90 --output preview.html --open
python run_stress.py live --quality high --frames 90 --no-open
```

Useful flags:

```text
--quality medium|high
--frames N
--fps F
--resolution R
--seed N
--static
--no-connectors
--no-micro-details
--output PATH
--no-open / --open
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
```

Export to `output/` for local experiments:

```bash
python run_stress.py export --output output/station.html
```

No generated HTML, build cache, or virtual environment should be committed.

---

## Performance troubleshooting

- Start with `medium`, `1x`, and `--frames 60`.
- Use `2x` before `4x`; high + `4x` intentionally stress-tests the surface pass.
- If the viewer reports `surface pass capped` or `resolution capped for safety`,
  that is the guard working. Lower the scene resolution or use `medium`.
- If the exported HTML is large, reduce `--frames`; each base frame carries
  points, edges, and part ids.
- The HTML viewer needs network access for the pinned Three.js/OrbitControls
  CDN.
- Keep generated output out of Git; use a release artifact or GitHub Pages if
  you want to publish a preview.
