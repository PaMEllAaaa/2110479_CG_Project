# Proposal target check

The proposal sets a minimum point-cloud target of 50,000 particles at 60 FPS
(16.6 ms/frame), while its headline target also calls for a complete FLIP / ST-FLIP
step at that scale on a consumer GPU.

> Later results (CFL sweep, density error, 1080p frame time, particle-count
> sweep, VRAM, throughput, bandwidth and kinetic-energy loss, 2026-12-05) are
> in `docs/report.md`; this file records the state on 2026-12-04.

## Current state (2026-12-04)

The GPU solver changed on 2026-12-04 (commit `f08873a`):

- After the pressure projection, face velocities are extrapolated two layers
  from the fluid into the air (`velocity_extrapolate_layer1/2.comp`), so G2P
  and advection near the free surface read valid velocities.
- Particles are advected through the projected grid velocity with RK3
  (Ralston), sub-stepped so each sub-step has local CFL <= 1 (at most 128
  sub-steps per particle per step). Previously particles moved with their own
  velocity using forward Euler.
- G2P blends 98% FLIP with 2% PIC (previously 95% / 5%).
- Experiments use 50,000 particles on a `40^3` grid (about 6.6 particles per
  initial fluid cell) instead of `24^3`.
- ST-FLIP particles are re-synchronized to the shared frame time before
  rendering; this affects only the picture.

The benchmark CSV also gained a particle-density volume metric (commits
`5e8634b` and `8d6b889`: `fluid_volume`, `fluid_volume_loss_percent`,
`fluid_density_ratio`, and the settled-layer bound `column_volume`,
`column_volume_loss_percent`); the older column is now
`occupied_cell_volume_loss_percent`. Use CSVs from `8d6b889` or later:
`5e8634b` counted the one-cell solid walls as fluid space.

**Volume loss (2026-12-04, `results/2026-12-04_volume_cfl5_rtx4060/`):** at
target CFL 5 for 1,800 steps, 3 repeats each, the settled water lost 73.2%
(Standard FLIP) and 74.7% (ST-FLIP) on the particle-density metric, and at
least 79.1% / 81.2% by the settled-layer bound. Both fail the proposal's
<= 5% target. The loss happens at the floor impact (0.17-0.35 s) and does
not depend on pressure convergence. Details:
`docs/st_flip_volume_experiment_summary.md`.

**Density correction (commit `859b31d`, on by default):** a position-only
correction after P2G (solve -lap(q) = max(rho/rho0 - 1, 0), move particles by
-grad(q), capped at one cell per step; `CG_DENSITY_CORRECTION=0` or the ImGui
checkbox turns it off). Same CFL 5 test
(`results/2026-12-04_volume_cfl5_density_corr_rtx4060/`): loss 27.5%
(Standard) and 23.6% (ST-FLIP), mean of the last 10% of steps, still above
the 5% target. Frame time 47.8 / 44.4 ms instead of 35.8 ms, and
post-projection divergence RMS about 2.4-2.6 instead of 0.04.

Experiments on the current solver so far: the Jacobi 20/40/50/100 sweep on
the RTX 4060 (`results/2026-12-04_jacobi_rtx4060/`, summary in
`docs/st_flip_jacobi_experiment_summary.md`) and the CFL-5 volume-loss runs
above, and the CFL sweep (target CFL 1/2/5/8/10, 2 repeats, 20 runs;
`results/2026-12-04_cfl_sweep_rtx4060/`, summary in
`docs/st_flip_cfl_sweep_summary.md`): both methods are stable up to CFL 10
(max stable CFL 10, C3 met), settled volume loss is 14-72% for Standard and
16-32% for ST-FLIP (C4 fails at every CFL; above CFL 5 Standard loses about
twice as much), and ST-FLIP at CFL 10 is only 1.21x cheaper per simulated
second than Standard at CFL 10 (C5, >= 3x, fails). All 20 runs had 0
validation errors and 0 warnings. Benchmark-mode GPU step times are measured
at reduced GPU clocks (each run's first few dozen steps are about 5x faster
across every pass), so compare methods by ratio, not absolute milliseconds.
Everything below this section is
a chronological record; results there predate these changes unless they say
otherwise, and the CPU benchmark still uses the old 95% blend and advection.

Measured since: density-profile error against a CFL 0.25 Standard reference
and 1080p frame time for both methods
(`docs/st_flip_density_and_1080p_summary.md`), and the particle-count sweep
with GPU memory (`docs/st_flip_particle_sweep_summary.md`; the preview and
benchmark CSVs now carry `# vram_*` lines, and the preview benchmark no longer
records frames whose swapchain was out of date).

## Implemented integration and checks

- The Windows preview dispatches grid clear -> particle binning -> cell-centric
  P2G gather -> grid normalization -> divergence -> pressure clear -> 40
  ping-pong Jacobi iterations -> velocity projection -> two velocity
  extrapolation layers -> G2P -> RK3 advection.
  Visible mode then splats current particle positions into a 40^3 density
  field, blurs it, and extracts a triangle mesh with a GPU marching-cubes pass.
- The mesh uses density-gradient normals and an opaque lit material. A static
  environment mesh supplies the floor, two open boundary walls, a solid orange
  cube, and an upright cone; water refraction and a skybox are not implemented.
- Preview rendering can be selected as the existing surface mesh or colored
  particle points. Particle mode skips surface-density and marching-cubes GPU
  passes and uses Vulkan `largePoints` when available, falling back to
  one-pixel points.
- GPU barriers order all dependent simulation, density, extraction, indirect
  draw, and vertex-read operations. There is no per-frame particle readback or
  CPU mesh upload.
- P2G uses integer atomics to build per-cell linked lists; the gather pass
  writes velocity and weights without floating-point atomics. Surface-density
  splatting still requires `VK_EXT_shader_atomic_float` and
  `shaderBufferFloat32AtomicAdd`, so unsupported devices are rejected during
  physical-device selection.
- `particle_advection.comp` advances 50,000 particles for 120 steps on the GPU.
- The first GPU particle is compared with a CPU reference, all GPU positions are
  checked for finite in-bounds coordinates, and Vulkan validation is enabled by
  default.
- CMake compiles the P2G binning and gather, G2P, advection, divergence,
  pressure-clear, Jacobi, and velocity-projection shaders.

## Current result

On the available NVIDIA GeForce RTX 4060 Laptop GPU, repeated Release headless
runs measured 32.77-47.55 ms for a batch of 120 advection dispatches (0.273-
0.396 ms/step, or 126-183 Mparticles/s). The sample particle matched the CPU
reference with zero reported position-y and velocity-y error. This is an
advection-only reference check; the interactive run separately measures the
integrated pass chain.

The Vulkan renderer uses a Win32 surface and swapchain, triangle-list surface
and environment pipelines, and Vulkan 1.3 dynamic rendering. The earlier
three-step visible smoke test (4.53 ms mean GPU time) predates the current MAC
solver and is not representative of sustained performance.

## 3D dam-break benchmark

The benchmark now has a unit-cube domain, a 24^3 grid, a dam block
`[0.12, 0.42] x [0.12, 0.68] x [0.12, 0.88]`, a cube obstacle
`[0.72, 0.88] x [0, 0.16] x [0.12, 0.28]`, and an upright cone centered at
`(x,z) = (0.20, 0.80)` with radius `0.12` and height `0.32`. The cube center
is `(x,z) = (0.80, 0.20)`, placing the pair on opposite diagonal corners.
The visible mode uses a
perspective camera, depth testing, floor and boundary-wall geometry, and solid
cube and cone meshes. `--benchmark` is compute-only and creates no Win32
window or swapchain; `--benchmark-visible` renders the same simulation state.

The earlier 50,000-particle, 1,800-step CFL-5 run below records the previous
cell-centered solver and is retained as a historical baseline. On the available
RTX 4060 Laptop GPU:

- Mean GPU timestamp: 16.99 ms/step; maximum: 22.01 ms.
- Mean host wall time including readback/metrics: 62.20 ms/step.
- Measured CFL: mean 0.0493, maximum 7.10; only 4 steps exceeded 5, and
  particles had nonzero speed on only 36 of 1,800 steps.
- Occupied-cell volume estimate: mean error 89.37%, maximum 95.06%.
- Estimated bandwidth model: mean 2.31 GB/s. This is not a hardware-counter
  measurement.

The volume estimate uses the P2G cell counts and caps each cell's occupancy at
its rest-density estimate. It obtains `V0` from an unadvanced initial-state
P2G pass using that same grid estimator, then compares each `Vt` using
`abs(Vt - V0) / V0 * 100`. It is a useful diagnostic for this coarse grid, not
a validated free-surface volume measurement. That baseline did **not** meet
the proposal's CFL=5 or volume-loss criteria and must not be presented as a
successful FLIP/ST-FLIP evaluation.

Before the P2G mask optimization, the MAC-grid solver was run at 50,000
particles. At target CFL 0.1 for 600 steps, measured CFL averaged 0.0993
(maximum 0.1186), particles remained moving for all 600 steps, and the maximum
occupied-cell volume error estimate was 12.24%. Mean GPU time was 30.67
ms/step and host wall time was 101.24 ms/step. Final particle mean was
`(x,y,z) = (0.622, 0.139, 0.523)`, consistent with the dam spreading across
the floor. This is a substantial improvement over the old CFL-5 run, but
still does not establish physical accuracy or meet the 60-FPS target.

```powershell
build\Release\cg_particle_preview.exe --benchmark 50000 600 0.1 results\_scratch\dam_break_cfl01.csv
```

At target CFL 1, the 120-step run reached a maximum measured CFL of 1.23 and
48.36% maximum occupied-cell volume error. Larger target CFL values are
therefore unsuitable for flow-quality validation with this coarse solver.

Grid clear now computes the static wall/obstacle mask once per grid cell, and
P2G reuses that mask instead of retesting obstacle geometry for every face
contribution. The flow diagnostic at target CFL 0.1 for 600 steps reported
12.21% maximum occupied-cell volume error, close to the pre-optimization 12.24%
estimate; this remains a coarse diagnostic, not validated volume conservation.

The `--benchmark-preview` mode disables validation and per-frame particle
readback, warms up for 120 frames, then measures a sustained visible run with
per-pass GPU timestamps. Two 50,000-particle, 600-frame runs on this session's
`1540x941` swapchain measured 5.81-6.37 ms mean GPU frame time and 4.29-4.42 ms
mean P2G time, compared with 19.23 ms and 16.19 ms before the optimization.
Host-loop throughput was 145.8-156.7 FPS, but this is not display scanout FPS
and **is not a 1080p result**. Re-run on a display reporting exactly
`1920x1080` before comparing against the proposal's 16.6 ms target.

Before the cell-linked gather implementation, a 500,000-particle, 60-frame
visible run on the `1540x941` swapchain measured 115.46 ms mean GPU frame time
(8.61 host-loop FPS), with scatter P2G alone at 100.16 ms. G2P and advection
took about 14.16 ms combined; all surface and draw passes together stayed
below 0.4 ms. Caching valid-face masks in the scatter shader did not produce a
meaningful improvement. These historical measurements motivated replacing
floating-point scatter atomics with a binned gather pass.

The preview now accepts an optional final grid resolution of 24, 32, or 40.
A same-session 60-frame sweep at 500k measured:

| Grid | Mean GPU frame | P2G | Host-loop throughput |
| --- | ---: | ---: | ---: |
| `24^3` | 204.48 ms | 183.26 ms | 4.87 FPS |
| `32^3` | 166.76 ms | 145.31 ms | 5.97 FPS |
| `40^3` | 203.64 ms | 182.10 ms | 4.90 FPS |

This historical scatter sweep suggested `32^3` might reduce P2G contention.
Results varied substantially from an earlier `24^3` run (115.46 ms mean GPU
frame, 100.16 ms P2G); the default remains `24^3`, and higher resolutions
change cell spacing and need flow-quality validation before being used for
reported results.

P2G bins each particle into a linked list using integer atomics, then launches
one gather invocation per grid cell. The fused gather walks the union of
neighboring bins once and accumulates all three velocity components during
that traversal, avoiding repeated linked-list walks and particle-position
loads. It removes contended floating-point atomics from velocity transfer but
still uses integer atomics for list insertion and occupancy counts. Before
this fusion, the 500,000-particle, 60-frame preview on the `1540x941`
swapchain measured:

| Grid | Bin pass | Gather pass | Mean GPU frame | Host-loop throughput |
| --- | ---: | ---: | ---: | ---: |
| `24^3` | 4.95 ms | 58.43 ms | 79.96 ms | 12.41 FPS |
| `32^3` | 1.75 ms | 28.00 ms | 45.03 ms | 21.89 FPS |
| `40^3` | 4.57 ms | 23.58 ms | 45.82 ms | 21.46 FPS |

Compared with the preceding scatter sweep, `32^3` improved total GPU frame
time by about 3.7x in these samples. It remains well below 60 FPS at 500k;
P2G gather is still the largest pass. Runs varied with GPU clocks, and these
are diagnostic measurements, not 1080p results.

Before fusion, At 50,000 particles and the default `24^3` grid, a 600-frame run measured
6.66 ms mean GPU frame time (137.9 host-loop FPS); binning was 0.59 ms and
gather was 4.10 ms, or 4.69 ms combined. The preceding scatter runs measured
5.81-6.37 ms total and 4.29-4.42 ms P2G, so gather was comparable in this
`1540x941` test but did not demonstrate a performance improvement at 50k.

A 10-step, 500,000-particle flow smoke test at target CFL 0.1 on `32^3`
completed with maximum measured CFL 0.120661 and maximum occupied-cell volume
error estimate 0.0457%; all 10 steps had moving particles. This is only a
short regression check, not validation of long-run stability or volume
conservation.

The 50,000-particle dam-break flow was then run for 1,800 steps at target CFL
0.1 on `24^3`. All steps had nonzero particle speed; mean/max measured CFL was
0.0805/0.1186. Mean fluid-cell RMS divergence fell from 1.764 before
projection to 0.108 after projection (90.9% mean per-step reduction). Mean GPU
frame time was 29.45 ms, with P2G gather at 20.13 ms. The occupied-cell volume
estimate reported 30.24% mean and 73.96% maximum deviation from its initial
estimate; this large change is a warning from the coarse occupancy proxy, not
a validated measurement of physical volume loss. The final particle mean was
`(0.533, 0.067, 0.517)`, with the water settled near the floor.

The same 1,800-step test at target CFL 5 also completed with all steps moving.
Mean/max measured CFL was 2.939/4.971, so this run did not demonstrate CFL 5.
Mean divergence RMS fell from 16.469 to 0.229 (98.6% mean per-step
reduction), while the occupied-cell volume estimate showed 63.97% mean and
68.65% maximum deviation. Mean GPU frame time was 47.54 ms, of which P2G
gather accounted for 38.64 ms. This is a stress-test result, not evidence that
the volume-loss or CFL success criteria are met.

After fusing the gather traversal, the same 1,800-step CFL-5 test measured
36.92 ms mean GPU time and 27.79 ms mean gather time, versus 47.54 ms and
38.64 ms before fusion. Host time fell from 185.83 to 128.04 ms/step. Flow
diagnostics remained similar: maximum CFL 4.971, maximum occupied-cell volume
estimate error 68.65%, and mean divergence reduction 98.60%. These are
single-run comparisons and should be repeated for controlled timing.

The Win32 preview now opts into per-monitor DPI awareness so the requested
client extent is not silently reduced by Windows display scaling. A 600-frame
50,000-particle run at the verified `1920x1080` extent measured 8.70 ms mean
GPU frame time before fusion and 7.08 ms after fusion; gather fell from
4.59 ms to 2.83 ms. The fused run's p95 GPU time was 7.57 ms, mean host frame
time was 7.61 ms, and host-loop throughput was 131.5 FPS. It meets the
16.6 ms target in this sample; repeat runs are needed to characterize
variance.

At 500,000 particles, grid `32^3`, and `1920x1080`, the fused preview measured
49.73 ms mean GPU frame time (19.84 host-loop FPS), including 19.23 ms gather
and 7.14 ms binning. It remains far from 60 FPS at this scale. This result is
not directly comparable with the earlier 500k measurements taken at a smaller
swapchain extent.

Flow benchmarks now report fluid-cell RMS divergence from the GPU divergence
pass before projection and reconstruct it from the post-projection MAC grid.
The metric is included per step in the benchmark CSV. The existing
occupied-cell volume change remains a coarse diagnostic, not validated volume
conservation.

For visual wetting, marching-cubes vertices within `0.08` world units of
container walls or obstacles are blended toward the nearest collider surface,
and their normals are made tangent to that surface where possible. This is a
render-only contact treatment; it does not add physical wetting forces or
change particle motion. Surface density uses a three-tap 3D binomial filter
before extraction to reduce particle-scale lumps; the filter renormalizes at
the grid boundary.

## Solver scope and remaining proposal validation

The GPU flow benchmark accepts `standard`, `st-flip`, and three ST ablations.
The full experimental ST branch stores the particle time residual in the
existing particle buffer, applies deterministic per-particle temporal jitter,
uses one-sided temporal P2G weights and normalized poly6 spatial P2G/G2P weights,
derives a phase field from normalized P2G mass, and uses the phase-derived
face coefficient consistently in Jacobi pressure iterations and velocity
projection. The phase-derived coefficient is regularized to `[1, 2]` to avoid
near-zero phase values making the pressure operator ill-conditioned. Particle
advection uses RK3 through the projected grid velocity, split into
collision-aware sub-steps with local CFL <= 1, capped at 128 per particle per
step. The existing particle-occupancy mask remains the fluid/air
classifier; the phase field changes pressure coefficients but does not
reclassify empty cells.

The phase-derived volume is a coarse diagnostic, not a validated free-surface
volume measurement. Vertical particle-slice counts are exported in the
benchmark CSV, and a script compares profiles at matching physical simulation
times. Repeated paired GPU runs can be launched with
`make.bat bench-pair-gpu`; the implementation has only had short smoke runs
so far. These additions are a paper-inspired prototype, not a complete or
validated paper reproduction.

GPU timing is now reported both per dispatch and by aggregate groups:
P2G (bin + gather), grid operations (clear + normalize + divergence), pressure
solve (clear + Jacobi), projection, G2P, and advection. CSV rows retain the
individual pass values as well as the group totals.

### Volume-proxy diagnosis

A 100-step paired probe at 50,000 particles and target CFL 5 found zero P2G
particle-count delta and zero particles inside obstacles for both methods.
The mass-derived grid volume remained `0.126502` (the analytically initialized
volume) at the final step. However, the current occupied-cell metric capped
each fluid cell at one rest-density cell volume:

| Method | Capped estimate | Uncapped fluid estimate | Volume clipped | Saturated fluid cells |
| --- | ---: | ---: | ---: | ---: |
| Standard FLIP | 0.042998 | 0.126502 | 66.01% | 478 |
| ST-FLIP | 0.048288 | 0.126502 | 61.83% | 566 |

This identifies the cause of the large *reported proxy loss* in this run:
particle deposits were not lost, but dense cells exceeded the estimator's
per-cell cap, so their excess counts did not contribute to `estimatedFluidVolume`.
The uncapped value is derived from the fixed particle count and rest-density
calibration, so it only verifies P2G accounting; it is not proof of physical
volume conservation. A separately validated free-surface or mass-conservation
metric is still required.

For the same run, grouped GPU means (Standard / ST-FLIP) were: P2G
14.924 / 13.606 ms, grid operations 1.059 / 0.897 ms, pressure solve
0.967 / 0.857 ms, projection 0.427 / 0.373 ms, G2P 0.663 / 0.602 ms, and
advection 2.441 / 2.229 ms. This is one short diagnostic pair, not a repeated
performance conclusion.

### Short paired GPU probe

Three alternating 100-step runs used 50,000 particles, target CFL 5, a
`24^3` grid, and 40 Jacobi iterations on the RTX 4060 Laptop GPU. These are
short stress probes, not the required 1,800-step stability evaluation:

| Metric | Standard mean (range) | ST-FLIP mean (range) |
| --- | ---: | ---: |
| GPU simulation time per step | 17.09 ms (16.29-18.04) | 19.03 ms (17.26-20.24) |
| Mean measured CFL | 3.047 | 3.185 |
| Maximum measured CFL | 4.971 | 5.685 |
| Mean post-projection divergence RMS | 0.343 | 0.247 |
| Maximum occupied-cell volume-proxy error | 68.59% | 62.68% |

ST-FLIP's paired vertical slice-profile error at matching simulation times
averaged 2.17% across runs; mean per-run P95 was 5.25%. It ran about 11%
slower per step in this probe, while improving the divergence and coarse
occupied-cell proxy. The max-CFL and volume values do not demonstrate the
proposal's sustained-stability or volume criteria, and the proxy is not
physical volume conservation. GPU timestamps cover the simulation pass chain,
not a 1080p rendered frame.

## CPU ST-FLIP prototype

The standalone CPU benchmark now accepts a method argument:
`standard` or `st-flip`. The `st-flip` branch implements per-particle
residual carryover, the paper's one-sided poly6 temporal P2G kernel,
adaptive local-CFL jitter strength, and a P2G-derived phase field that
provides variable coefficients to the Jacobi pressure solve and projection.

This is an experimental CPU prototype, not a validated reproduction of the
paper. It intentionally uses a 95% FLIP / 5% PIC transfer (the GPU solver now
uses 98% / 2%),
trilinear spatial transfer, simple free-surface phase field, and Jacobi
pressure solver. Its smoke pairing should be used only for implementation
regression and relative diagnostics. Fair GPU-vs-GPU and Standard-FLIP-vs-
ST-FLIP conclusions require repeated runs, identical kernels/solvers,
physically validated volume measurements, and GPU implementation coverage.

The first automated 600-step CPU paired run used 50,000 particles, target CFL
0.1, grid `24^3`, and 40 Jacobi iterations:

| Method | Mean step | Mean/max volume error | Mean before/after divergence |
| --- | ---: | ---: | ---: |
| Standard FLIP | 40.33 ms | 7.88% / 24.30% | 1.424 / 0.162 |
| ST-FLIP prototype | 45.61 ms | 8.22% / 24.34% | 1.247 / 0.166 |

These are CPU diagnostic results, not proposal success evidence. The
ST-FLIP prototype was slower and did not improve the occupied-volume proxy in
this low-CFL run. It also has not been validated against a slice-density
profile, a closed-container physical volume metric, or GPU hardware timing.

This integrated pass chain is an experimental, coarse-grid FLIP/PIC solver, not
a validated Standard FLIP/ST-FLIP implementation. The Standard method retains
component-wise trilinear P2G/G2P weights on staggered MAC velocity faces. ST
variants can use normalized poly6 P2G/G2P weights; G2P blends a 98% FLIP
velocity delta with a 2% PIC sample, and pre-force face velocities are retained
to calculate the delta. ST-FLIP phase-field pressure coefficients are now
implemented in the GPU prototype, but an integrated GPU pressure-residual
metric is not.
The benchmark bandwidth model now accounts for up to 54 neighboring-bin
candidate visits per particle at 36 logical bytes per visit, in addition to
the prior per-particle estimate. It remains a logical traffic estimate, not a
hardware-counter measurement. The profile analyzer, repeated-run harness and
CFL-sweep/speedup analysis scripts are implemented, but no repeated CFL sweep,
repeatable 1080p method comparison, or long-run 500k quality benchmark has
been completed.

The standalone multithreaded CPU dam-break baseline uses a persistent worker
pool, the deterministic initial particle distribution, adaptive CFL, and
matching grid/Jacobi settings. Its CSV reports CPU wall time and throughput,
and grid kinetic energy immediately before and after pressure projection.
Projection energy change is a diagnostic of the pressure projection, not total
simulation energy loss. Compare CPU step wall time to GPU host wall time; GPU
timestamps measure device execution only. CPU and GPU flow details are not
bitwise-identical, and the occupied-cell volume estimate remains diagnostic.

The first paired Release run used 50,000 particles, 600 steps, target CFL 0.1,
grid `24^3`, and 40 Jacobi iterations on a 13th Gen i7-13620H / RTX 4060 Laptop
GPU system (16 GB RAM). CPU mean wall time was 125.20 ms/step with
0.530 Mparticles/s; GPU mean host wall time was 166.33 ms/step and GPU
timestamp time was 18.10 ms/step. The host-time ratio must not be reported as a
raw compute speedup because the GPU host measurement includes synchronization
and metric readback. CPU/GPU initial occupied-volume estimates matched at
0.118502, but mean/max volume-error estimates were 7.88%/24.30% on CPU and
4.53%/12.23% on GPU; final particle means also differed. Both runs averaged
near target CFL, with maxima of 0.1186. These are preliminary single-run
performance and diagnostic-quality results, not evidence of physical volume
conservation or numerical equivalence.

The GPU flow benchmark now accepts an optional Jacobi-iteration argument
(default 40) after the grid resolution. A 600-step, 50k-particle, CFL-0.1
sweep on grid `24^3` measured:

| Jacobi iterations | Jacobi GPU time | Total GPU step time | Mean post-projection divergence RMS | Mean occupied-volume error |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 0.767 ms | 17.986 ms | 0.3078 | 10.15% |
| 50 | 1.939 ms | 18.312 ms | 0.0992 | 3.88% |
| 100 | 3.788 ms | 19.541 ms | 0.0319 | 2.42% |

The sweep shows lower residual divergence with more solver work. Total frame
time changes less than the Jacobi pass time because P2G is the dominant pass.
These are single-run GPU-timestamp results; repeat the sweep before drawing
performance conclusions. Occupied-cell volume error is a coarse diagnostic,
not validated physical volume conservation.
