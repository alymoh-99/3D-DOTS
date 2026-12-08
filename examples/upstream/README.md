# Adapted upstream simulations

Complex, animated Python 3D projects from GitHub, reduced to NumPy-only
geometry generators and rendered by 3D DOTS — **no Blender, no CUDA, no
physics engine, no GPU compute stack**.

```bash
python examples/upstream/run_upstream.py list        # what is available
python examples/upstream/run_upstream.py validate    # geometry contract report
python examples/upstream/run_upstream.py export orbital_cluster --quality max
python examples/upstream/run_upstream.py live sph_fluid
```

Generated HTML goes to `examples/upstream/output/` and is git-ignored.

---

## What this directory is for

Most genuinely complex Python 3D work lives inside Blender add-ons, requires a
CUDA/Taichi/PyTorch runtime, or is GPL. That leaves a developer on a mid-range
machine with an awkward choice: install a multi-gigabyte DCC tool just to look
at somebody's simulation, or never see it at all.

This directory takes the opposite route. For each selected upstream project we
re-implement **only the part that produces geometry** — positions and
connectivity as a function of simulated time — in pure vectorized NumPy, and
hand it to 3D DOTS' viewer. The result is a single self-contained HTML page
that plays a complex animation at 55-60 FPS on a four-core CPU and a 4 GB GPU
(the grid-heavy `wave_tank` port settles around 40 FPS at its capped ceiling).

The ports are deliberately **outside `src/threeddots`** and are not referenced
by the package. `pip install 3d-dots` never installs any of this; the wheel
stays a few dozen kilobytes.

---

## The ports

| Module | Upstream project | ★ | License | What animates |
|---|---|---:|---|---|
| `orbital_cluster` | [arda-guler/orbitSim3D](https://github.com/arda-guler/orbitSim3D) | 78 | MIT | N-body cluster integrated with Yoshida 4th-order symplectic stepping, plus per-vessel Kepler rings and spokes that precess as the system evolves |
| `constellation` | [satellogic/orbit-predictor](https://github.com/satellogic/orbit-predictor) | 151 | MIT | Walker-Delta constellation under J2 secular drift; inter-satellite links appear and disappear over time, so the topology itself animates |
| `sph_fluid` | [Daniijs/simulacion-fluidos-sph](https://github.com/Daniijs/simulacion-fluidos-sph) | 0 | MIT | 3D WCSPH dam-break: a particle block collapses, splashes over an obstacle, and is drawn as a moving neighbour-graph skein |
| `wave_tank` | [appleweiping/games103](https://github.com/appleweiping/games103) | 2 | MIT | Shallow-water ripple tank from the GAMES103 course labs: CFL-invariant leapfrog on a 5-point Laplacian with reflective walls |
| `rod_assembly` | [GazzolaLab/PyElastica](https://github.com/GazzolaLab/PyElastica) | 368 | MIT | Reduced Cosserat rods — an array of elastic arms that sweep, coil, and buckle under internal bending/twist forces |
| `lsystem_grove` | [Hiestaa/3D-Lsystem](https://github.com/Hiestaa/3D-Lsystem) | 12 | MIT | 3D bracketed L-systems (Tree3 / Tree5 / Hilbert) that grow symbol-by-symbol, arranged as a grove |

Upstream repository sizes: orbitSim3D ≈ 9.6k Python LOC, orbit-predictor ≈ 4.2k,
simulacion-fluidos-sph ≈ 1.5k, games103 ≈ 1.3k, PyElastica ≈ 41.8k,
3D-Lsystem ≈ 2.2k.

Each port module carries a header stating the upstream project, URL, license,
and — importantly — an `ADAPTED_NOTES` string listing exactly what was
reimplemented and every deviation (softening terms, clamped sample counts,
dropped torque terms, fixed solver resolution, capped expansion, …). Nothing
here is a blind copy: the upstream renderers, CLIs, exporters, and test
scaffolding are all removed.

---

## The port contract

Every module exposes the same handful of names, so one runner and one test
suite cover all of them:

```python
NAME, TITLE, UPSTREAM, UPSTREAM_AUTHORS, UPSTREAM_LICENSE, LICENSE_FILE
ADAPTED_NOTES, FRAME_COUNT, FPS

def warm(resolution: float = 1.0) -> None        # optional: prebuild a cache
def model_fn(resolution: float, t: float) -> dict
```

`model_fn` returns:

```python
{
    "points":   np.ndarray,  # (N, 3) float64, finite
    "edges":    np.ndarray,  # (M, 2) int64, in range, no self-loops/duplicates
    "part_ids": np.ndarray,  # (N,)   int64, >= 0
    "scalars":  np.ndarray,  # optional (N,) float in [0, 1]
}
```

`resolution` is a positive float multiplier (the viewer passes ~1.0 for 1x,
~2.7 for 2x in `max` quality, and up to ~5.4 for 4x/flagship runs). Point and
edge counts scale monotonically with it and are hard-capped at 120,000 points /
240,000 edges per frame.

**Determinism is the contract that makes timeline scrubbing work.** Frame `N`
must be a pure function of `t`, so every port either evaluates closed-form
(constellation, rings) or integrates a fixed initial state with a fixed step
and caches the trajectory. No time-dependent random numbers at call time.

`examples/upstream/tests/test_contract.py` enforces all of the above for every
port that imports successfully — including that each port can be turned into a
`ConnectedModel` and serialized into a viewer payload — and each port has its
own suite for its physics.

---

## Measured performance

Reference machine: Intel Core i3-10105F (4C/8T), NVIDIA GTX 960 4 GB,
15.9 GiB RAM, headless Chrome 1600x900, WebGL 2 via ANGLE/Direct3D11.
Generated counts are per frame; browser numbers are at `max` / `4x`.

| Port | 1x points / edges | 4x points / edges | 4x FPS | 4x density switch |
|---|---:|---:|---:|---:|
| `orbital_cluster` | 3,528 / 3,495 | 13,008 / 12,975 | 60.3 | 24 ms |
| `constellation` | 4,205 / 4,316 | 25,965 / 28,482 | 60.3 | 70 ms |
| `sph_fluid` | 1,680 / 11,104 | 13,440 / 90,865 | 60.3 | 73 ms |
| `wave_tank` | 14,400 / 28,560 | 76,176 / 151,800 | 40.3 | 244 ms |
| `rod_assembly` | 471 / 590 | 1,701 / 1,820 | 60.8 | 65 ms |
| `lsystem_grove` | 9,578 / 6,103 | 25,456 / 18,074 | 60.4 | 34 ms |

Browser-side counts are larger than generated counts because the viewer
subdivides and fills: `wave_tank` at `max`/`4x` reaches 532,577 points /
1,199,978 edges, hits the `max` budget (`solid fill capped`), and settles at
~40 FPS. That is the worst case in this set and the reason the caps exist.

### Build cost per port

| Port | first call at 1x | per-frame after warm |
|---|---:|---:|
| `orbital_cluster` | ~5 ms | < 5 ms |
| `constellation` | ~2 ms | < 5 ms |
| `sph_fluid` | **6.3 s** (trajectory cache; 37.7 s at 4x) | < 30 ms |
| `wave_tank` | ~60 ms (trajectory cache) | ~1.5 ms |
| `rod_assembly` | ~0.5 s (trajectory cache) | < 2 ms |
| `lsystem_grove` | ~0.3 s (growth cache) | < 2 ms |

`sph_fluid` is the only port whose cold start is measured in seconds: WCSPH
must integrate hundreds of substeps before it can show frame 0, and the 4x
resolution bucket costs ~38 s once. Call `warm(resolution)` first if you care
about first-frame latency, or export at `high` quality to build the lighter
bucket.

---

## Attribution and licensing

All six upstream projects are **MIT**. The MIT license requires the copyright
notice and permission notice to accompany copies, so the verbatim upstream
license text for each project is stored in `licenses/`:

```text
licenses/orbitsim3d-LICENSE.txt
licenses/orbit-predictor-LICENSE.txt
licenses/sph-fluid-LICENSE.txt
licenses/games103-LICENSE.txt
licenses/pyelastica-LICENSE.txt
licenses/lsystem3d-LICENSE.txt
```

Each port module repeats the upstream URL, author, and license in its docstring
and in the `UPSTREAM*` module constants, and the exported viewer page carries
the upstream provenance in its `metadata`. The source distribution ships these
license files next to the port sources (see `MANIFEST.in`). If you redistribute
a port, keep the matching file from `licenses/` with it.

---

## Why these six

They were chosen to span different failure modes for the viewer, not to be a
hall of fame:

| Stress dimension | Port |
|---|---|
| Spatially large, sparse, many long polylines | `orbital_cluster` |
| Topology changing every frame (edges appear/disappear) | `constellation` |
| Dense volumetric point cloud with a neighbour graph | `sph_fluid` |
| Regular quad grid — maximum cell count under tessellation | `wave_tank` |
| Long thin curved surfaces with extreme aspect ratios | `rod_assembly` |
| Count that grows as the animation plays | `lsystem_grove` |

Between them they exercise long polylines, closed rings, dense volumetric
skeins, regular grids, hierarchical branching, and growing geometry — which is
exactly the set of cases where a wireframe renderer leaks gaps.

---

## Running the whole set

```bash
# contract report for every port at 1x/2x/4x
python examples/upstream/run_upstream.py validate --resolutions 1 2 4

# export all six at max quality
python examples/upstream/run_upstream.py export --quality max --frames 48

# serve one interactively (live Python frames on density change)
python examples/upstream/run_upstream.py live lsystem_grove --quality max

# tests
python -m pytest examples/upstream/tests -q
```
