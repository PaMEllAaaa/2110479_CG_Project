# 2110479_CG_Project

## Build

The project requires CMake 3.24+, a C++20 compiler, and the Vulkan 1.3 SDK.
On Windows, configure and build with:

```powershell
cmake -S . -B build
cmake --build build --config Release
```

The `make.bat` helper wraps common Windows tasks:

```powershell
make.bat build
make.bat test
make.bat preview 500000 32
make.bat preview 50000 24 particles
make.bat bench-preview 500000 60 results\_scratch\sustained_preview_500k_32.csv 32
make.bat bench-preview 50000 600 results\_scratch\particles_50k.csv 24 standard particles
make.bat bench-cpu 50000 600 0.1 results\_scratch\cpu_dam_break_50k.csv 24 40
make.bat bench-pair-gpu 50000 600 0.1 cfl01 24 40 3
```

Run `make.bat help` for flow and visible benchmark commands. Ad-hoc runs below
write to `results\_scratch\` (git-ignored); experiments worth keeping go in
their own `results/<date>_<name>/` folder, described in
[`results/README.md`](results/README.md).

## CPU FLIP comparison

The standalone `cg_cpu_flip_benchmark` runs the same deterministic dam-break
initialization, `24^3` grid, adaptive target CFL, and Jacobi pressure solve on
the CPU. It uses a persistent worker pool and exports per-step wall time,
throughput, measured CFL, occupied-cell volume estimate, and divergence before
and after projection. The projection-energy-change metric compares grid
kinetic energy immediately before and after the pressure projection; a
negative value indicates energy loss. It is not the total physical energy loss
of the simulation.

The CPU benchmark can now run either the standard branch or the prototype
ST-FLIP branch with the same scene and solver settings:

```powershell
make.bat bench-cpu 50000 600 0.1 results\_scratch\cpu_standard.csv 24 40 standard
make.bat bench-cpu 50000 600 0.1 results\_scratch\cpu_stflip.csv 24 40 st-flip
make.bat bench-pair-cpu 50000 600 0.1 results\_scratch\cpu_pair 24 40
```

`bench-pair-cpu` exports `cpu_pair-standard.csv` and
`cpu_pair-stflip.csv` after running the same deterministic scene with the
same grid, timestep policy, CFL target, and Jacobi setting.

The ST-FLIP prototype adds per-particle residual carryover, one-sided poly6
temporal P2G weights, adaptive jitter attenuation, and a P2G-derived phase
field for the pressure coefficients. It is an experimental CPU implementation,
not a paper-validated Standard FLIP/ST-FLIP comparison. Repeat both runs before
interpreting timing or quality differences.

Run CPU and GPU back-to-back with matching arguments to avoid measuring them
under simultaneous load:

```powershell
make.bat bench-cpu 50000 600 0.1 results\_scratch\cpu_dambreak_50k_cfl01.csv 24 40
make.bat bench-flow 50000 600 0.1 results\_scratch\gpu_dambreak_50k_cfl01.csv 24
```

For CPU/GPU speedup, compare CPU `step_wall_time_ms` with GPU
`host_wall_time_ms`. GPU timestamp time measures device execution only and is
not the same timing scope. In one 600-step run on an i7-13620H/RTX 4060
Laptop, CPU mean wall time was 125.20 ms/step; GPU mean host wall time was
166.33 ms/step and GPU timestamp time was 18.10 ms/step. This is a preliminary
single-run result, not a raw compute speedup: CPU timing includes local metric
calculation, while GPU host timing also includes synchronization and metric
readback. CPU and GPU trajectories/volume estimates also differ, so use these
figures as a baseline check, not an accuracy result. Both volume values are
occupied-cell estimates, not validated physical volume conservation.

The flow benchmark accepts an optional Jacobi-iteration count after the grid
resolution (default `40`). For a pressure-solver ablation, keep the particle
count, step count, CFL, and grid fixed:

```powershell
make.bat bench-flow 50000 600 0.1 results\_scratch\jacobi_20.csv 24 20
make.bat bench-flow 50000 600 0.1 results\_scratch\jacobi_50.csv 24 50
make.bat bench-flow 50000 600 0.1 results\_scratch\jacobi_100.csv 24 100
```

GPU flow and visible benchmarks accept an optional method after the Jacobi
iteration count:

```powershell
make.bat bench-flow 50000 600 0.1 results\_scratch\gpu_standard.csv 24 40 standard
make.bat bench-flow 50000 600 0.1 results\_scratch\gpu_stflip.csv 24 40 st-flip
```

`standard` is the GPU FLIP/PIC baseline. `st-flip` adds deterministic temporal
jitter, one-sided temporal weighting, normalized poly6 spatial P2G/G2P weights,
a P2G-derived phase field used by both the Jacobi pressure solve and velocity
projection (with a regularized face coefficient), and collision-aware particle
advection substeps. This remains a
paper-inspired prototype, not a complete or validated reproduction.

The ST ablations `st-temporal-only`, `st-no-phase`, and `st-linear-space`
isolate temporal weighting, phase-field pressure coupling, and the poly6
spatial kernel, respectively. All variants keep the scene, particle seeding,
grid, adaptive timestep policy, FLIP/PIC blend, and Jacobi iteration count
fixed. The `standard` branch remains available as the baseline.

For repeated paired GPU runs, `bench-pair-gpu` alternates the order of the two
methods to reduce order/clock bias and writes one CSV per method per repeat
into a new `results/<date>_<tag>/raw/` folder, with a `manifest.json` that
records the commit, device, and parameters (see `results/README.md`):

```powershell
make.bat bench-pair-gpu 50000 600 0.1 cfl01 24 40 3
python tools\compare_density_profiles.py results\<date>_cfl01\raw\gpu_cfl01_r1_standard.csv results\<date>_cfl01\raw\gpu_cfl01_r1_st-flip.csv
```

The analyzer linearly interpolates the reference's 16 vertical particle-slice
counts at each candidate simulation time, then reports total-variation
density-profile error (`0.5 * sum(abs(normalized reference - normalized
candidate)) * 100`). It writes a per-time CSV plus mean and P95 summaries.
Compare repeated runs and report the run-to-run spread; the density profile is
a distribution diagnostic, not a free-surface volume metric.

The render mode is included in the CSV metadata. The CSV records the iteration
count and reports Jacobi GPU
time, pre/post-projection divergence, phase-field-derived volume diagnostic,
simulation time, and 16 vertical particle-slice counts per step.
`phase_field_volume` is calibrated from the initial particle density and is
still a proxy, not a validated physical volume measurement. The GPU timestamp
is device time; host wall time includes synchronization and metric readback.

A first 600-step sweep on the RTX 4060 Laptop GPU produced:

| Jacobi iterations | Jacobi pass (ms) | Total GPU step (ms) | Post-projection divergence RMS | Mean occupied-volume error |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 0.767 | 17.986 | 0.3078 | 10.15% |
| 50 | 1.939 | 18.312 | 0.0992 | 3.88% |
| 100 | 3.788 | 19.541 | 0.0319 | 2.42% |

More iterations reduced post-projection divergence and the occupied-cell
volume-error estimate, at increased Jacobi cost. These are single-run
diagnostic results; repeat runs are needed for a reliable timing comparison,
and the volume estimate is not physical volume conservation.

## Particle preview

Run `build/Release/cg_particle_preview.exe` to open a GPU fluid preview with
50,000 deterministic particles. Pass another count (from 1 to 500,000) as the
first argument and optionally choose grid resolution `24`, `32`, or `40` as
the second. The optional render mode is `surface` (default) or `particles`:

```powershell
build\Release\cg_particle_preview.exe 50000 24 particles
make.bat preview 50000 24 particles
```

Particle mode renders the simulation particles as colored points and skips
surface-density splatting, blur, and marching-cubes extraction. If the device
does not support Vulkan `largePoints`, it safely falls back to one-pixel
points. The preview uses a Vulkan 1.3 swapchain and dynamic rendering.
Each frame bins particles into cell-linked lists, gathers their contributions
to the simulation grid, solves pressure, and updates particles. The gather
pass traverses shared candidate bins once for all three velocity components
to reduce repeated linked-list walks. It then splats positions into a separate
40^3 density field, smooths it, and extracts a triangle surface on the GPU.
The opaque water mesh uses density-gradient normals and simple lighting; it
is a surface-rendering baseline, not a refractive water material.
`VK_EXT_shader_atomic_float` is required for surface-density splatting. The
surface mode requires `VK_EXT_shader_atomic_float`; particle mode does not
perform the float-atomic surface passes. The window title reports the combined
simulation-and-render frame rate.

### Control panel

The interactive preview draws a Dear ImGui panel (fetched by CMake, rendered
with the backend's dynamic-rendering path inside the frame's rendering scope).
It offers:

- **Method**: Standard FLIP or ST-FLIP, plus the ST ablations under
  *Ablations*. Switching restarts the scene: the particles are refilled with
  the same seed, the parameter block is rewound, and the host-visible grid
  state is zeroed. No Vulkan object is recreated.
- **Scene**: the dam-break block used by the benchmarks (default) or the
  random cube the preview used before. *Reset simulation* restarts it.
- **Time step**: with *CFL-driven step* on (default), each step's dt comes
  from the *Target CFL* slider and the current max particle speed, using the
  same formula as `--benchmark`; the slider applies live without a reset.
  With it off, the step follows the wall clock, clamped to 1/500..1/30 s.
- **Status**: FPS, step, simulated time, dt, max speed, measured CFL, and the
  running Vulkan validation counts.

The panel is never drawn in the benchmark modes. The render mode and grid stay
command-line options because they change pipelines and buffer sizes. For an
unattended check, `CG_PREVIEW_SMOKE_FRAMES=N` runs N frames, switches between
Standard and ST-FLIP half-way, and exits. An offline build can point CMake at a
local ImGui checkout with `-DFETCHCONTENT_SOURCE_DIR_IMGUI=<path>`.

### Validation counts

`cg_particle_preview` counts Vulkan validation-layer messages with a
`VK_EXT_debug_utils` messenger. Validation is on for the interactive preview,
`--benchmark` and `--benchmark-visible`, and off for `--benchmark-preview`;
`CG_VALIDATION=0` or `1` overrides that in every mode.

- Every message goes to a log: `<csv name>.validation.log` next to a
  benchmark CSV, or `preview_validation.log` in the working directory for the
  interactive preview (`CG_VALIDATION_LOG` changes it). The log ends with the
  totals.
- Benchmark CSVs gain `validation_layer` and `validation_log` in the
  `# device=` line, running-total columns `validation_errors` and
  `validation_warnings` at the end of each row, and a closing
  `# validation_errors=...,validation_warnings=...,general_messages=...` line
  written after the Vulkan instance is destroyed.
- Errors and warnings count only validation and performance messages. Loader
  messages (for example a duplicate third-party layer manifest) are logged and
  counted as `general_messages` instead.
- If the validation layer is not installed, the counts read `NA` rather than
  0, so a missing layer cannot pass as a clean run.

## Vulkan checks

Run `build/Release/cg_fluid_headless.exe` to check Vulkan setup, run 120 GPU
particle-advection steps for 50,000 particles, compare a sample against the CPU
reference, and print the measured batch time and throughput. The executable
enables Vulkan validation by default; `--no-validation` disables it explicitly.

The headless executable runs the particle-advection CPU-reference check and the
Vulkan smoke test. The interactive preview runs the current GPU pass chain and
renders its output. Standard-mode particle velocity is transferred to and from
staggered MAC-grid faces with component-wise trilinear weights; ST variants
can select normalized poly6 weights. Pressure remains cell-centered. After
projection, velocities are extrapolated two layers into the air; G2P blends a
98% FLIP velocity delta with a 2% PIC sample, and particles are advected
through the grid velocity with sub-stepped RK3. This remains an experimental,
coarse-grid solver and is not a validated Standard FLIP/ST-FLIP
implementation. Grid clear precomputes the static wall/obstacle
mask so P2G can reuse it instead of retesting obstacle geometry for each
particle-to-face contribution.

## Dam-break benchmark

The Windows preview includes a 3D dam-break scene in a unit-cube domain. The
initial fluid block spans `[0.12, 0.42] x [0.12, 0.68] x [0.12, 0.88]`; a
cube spans `[0.72, 0.88] x [0, 0.16] x [0.12, 0.28]`, and an upright cone
has base center `(x,z) = (0.20, 0.80)`, radius `0.12`, and height `0.32`.
The cube center `(x,z) = (0.80, 0.20)` and cone center are on opposite
diagonal corners. Both are
solid in the simulation and rendered as environment geometry. The simulation
grid is `24^3` with 40 Jacobi iterations. The visible preview reconstructs the
liquid surface on a separate `40^3` mesh grid and shows a floor and two open
boundary walls. Mesh vertices close to the floor, walls, and obstacles are
pulled onto their collider surfaces with a small visual contact treatment; it
does not change particle motion or add physical wetting forces. The surface
density is smoothed with a three-tap 3D binomial filter before mesh extraction
to reduce particle-scale lumps. Run the adaptive-CFL compute-only benchmark
and write per-step measurements to CSV:

```powershell
build\Release\cg_particle_preview.exe --benchmark 50000 1800 0.1 results\_scratch\dam_break_cfl01.csv
```

The arguments are particle count, step count, target CFL, and CSV path. This
mode creates no window or swapchain, adapts `dt` from the previous step's
maximum particle speed and gravity, and records measured CFL, GPU timestamp
duration, host wall time, occupied-cell volume estimate, fluid-cell RMS
divergence before and after pressure projection, kinetic and potential energy
with `kinetic_energy_loss_percent`, particle throughput
(`particle_throughput_Mparticles_per_s`) and effective memory bandwidth
(`effective_bandwidth_GBps`, total and per pass group). `--benchmark-preview`
CSVs carry the throughput and bandwidth columns too.
Use a target CFL of `0.1` for flow-quality checks; larger values are stress
tests and can cause substantial particle clustering. The bandwidth is a traffic
model (`tools/bandwidth_model.py`: modelled bytes per step over GPU time, a
lower bound), not a hardware performance-counter measurement.

Use `--benchmark-visible` instead of `--benchmark` to show the same dam-break
run with perspective projection, depth testing, environment geometry, and the
liquid surface mesh. Add a final `particles` argument after the optional
simulation method to render points instead, for example:

```powershell
build\Release\cg_particle_preview.exe --benchmark-visible 50000 600 0.1 results\_scratch\visible_particles.csv 24 40 standard particles
```

Its title displays step progress, current CFL, and
estimated volume error. The run exits after the requested number of steps;
closing the window early marks the run as incomplete.

For a sustained rendering and frame-rate measurement, run:

```powershell
build\Release\cg_particle_preview.exe --benchmark-preview 50000 600 results\_scratch\sustained_preview_50k.csv
```

The grid defaults to `24^3`. Add a final grid-resolution argument of `24`, `32`,
or `40` to compare how simulation-grid density affects scaling; for example:

```powershell
build\Release\cg_particle_preview.exe --benchmark-preview 500000 60 results\_scratch\sustained_preview_500k_32.csv 32
```

Higher grid resolutions shorten per-cell lists and reduce repeated gather
candidates, but change the simulation spacing and increase grid-pass work.
Re-check flow quality when comparing resolutions.

This performs 120 warm-up frames, then measures the requested number of
visible 1/60-second frames without per-frame particle readback or Vulkan
validation overhead. It reports actual swapchain resolution, host-loop
throughput, GPU frame-time mean/p50/p95, and per-pass GPU timings in the CSV.
The throughput includes the host submission/present loop and is not a display
scanout measurement. Treat the result as a 1080p benchmark only when the
reported resolution is exactly `1920x1080`; otherwise the display or window
system limited the render extent.

A 600-frame, 50,000-particle run at `1920x1080` measured 7.08 ms mean GPU
frame time (7.57 ms p95) and 7.61 ms mean host frame time, or 131.5 host-loop
FPS. The fused gather pass averaged 2.83 ms, down from 4.59 ms in the prior
600-frame run. This sample meets the 16.6 ms minimum frame-time target; repeat
runs are still needed to characterize variance.

At 500,000 particles and grid `32^3`, a 60-frame `1920x1080` run measured
49.73 ms mean GPU frame time (19.8 host-loop FPS), including 19.23 ms for
gather. The 500k case remains below real-time performance.

The benchmark CSV reports GPU timestamps both per pass and grouped as P2G
(`p2g_bin` + `p2g_gather`), grid operations (`grid_clear` +
`grid_normalize` + `divergence`), pressure solve (`pressure_clear` + `jacobi`),
projection, G2P, and advection. The per-pass values remain available to inspect
the individual dispatches.

The existing `volume_loss_percent` estimates volume by summing occupied-cell
fractions from P2G particle counts; `V0` is measured on the unadvanced initial
state with the same estimator. The CSV now also reports total P2G-deposited
particles and delta from the particle buffer, particles inside obstacles,
uncapped grid-mass and fluid-cell volumes, saturated fluid-cell count, and
volume discarded by the per-cell occupancy cap. These diagnostics separate
missing particle deposits from occupancy-estimator loss, but neither the
uncapped particle-mass estimate nor the capped occupancy estimate is an
independent physical-volume measurement.

A 100-step, 50k-particle target-CFL-5 diagnostic deposited all 50,000 particles
with zero particle-count delta and found no particles inside obstacles. The
uncapped mass-derived grid volume remained 0.126502, while the capped occupancy
estimate was 0.042998 for Standard and 0.048288 for ST-FLIP. The per-cell cap
discarded 66.01% and 61.83% of the respective uncapped fluid-cell estimates.
This identifies why the reported occupancy-volume proxy falls in this run:
the particles are redistributed into saturated cells and excess cell counts
are clipped, not lost from P2G. It does not prove that the simulated flow
preserves physical volume; a separately validated free-surface/mass metric is
still needed.

Divergence RMS (1/s) is measured over fluid cells before and after projection;
it diagnoses pressure-projection effectiveness but does not by itself validate
overall flow accuracy. Benchmark results remain diagnostic and do not validate
FLIP/ST-FLIP stability or accuracy.
