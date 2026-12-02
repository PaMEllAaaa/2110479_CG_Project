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
make.bat bench-preview 500000 60 results\sustained_preview_500k_32.csv 32
make.bat bench-cpu 50000 600 0.1 results\cpu_dam_break_50k.csv 24 40
```

Run `make.bat help` for flow and visible benchmark commands.

## Particle preview

Run `build/Release/cg_particle_preview.exe` to open a GPU fluid preview with
50,000 deterministic particles. Pass another count (from 1 to 500,000) as the
first argument and optionally choose grid resolution `24`, `32`, or `40` as
the second. The preview uses a Vulkan 1.3 swapchain and dynamic rendering.
Each frame bins particles into cell-linked lists, gathers their contributions
to the simulation grid, solves pressure, and updates particles. The gather
pass traverses shared candidate bins once for all three velocity components
to reduce repeated linked-list walks. It then splats positions into a separate
40^3 density field, smooths it, and extracts a triangle surface on the GPU.
The opaque water mesh uses density-gradient normals and simple lighting; it
is a surface-rendering baseline, not a refractive water material.
`VK_EXT_shader_atomic_float` is required for surface-density splatting. The
window title reports the combined simulation-and-render frame rate.

## Vulkan checks

Run `build/Release/cg_fluid_headless.exe` to check Vulkan setup, run 120 GPU
particle-advection steps for 50,000 particles, compare a sample against the CPU
reference, and print the measured batch time and throughput. The executable
enables Vulkan validation by default; `--no-validation` disables it explicitly.

The headless executable runs the particle-advection CPU-reference check and the
Vulkan smoke test. The interactive preview runs the current GPU pass chain and
renders its output. Particle velocity is transferred to and from staggered
MAC-grid faces with component-wise trilinear weights; pressure remains
cell-centered. G2P blends a 95% FLIP velocity delta with a 5% PIC sample. This
remains an experimental, coarse-grid solver and is not a validated Standard
FLIP/ST-FLIP implementation. Grid clear precomputes the static wall/obstacle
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
build\Release\cg_particle_preview.exe --benchmark 50000 1800 0.1 results\dam_break_cfl01.csv
```

The arguments are particle count, step count, target CFL, and CSV path. This
mode creates no window or swapchain, adapts `dt` from the previous step's
maximum particle speed and gravity, and records measured CFL, GPU timestamp
duration, host wall time, occupied-cell volume estimate, estimated memory
bandwidth, and fluid-cell RMS divergence before and after pressure projection.
Use a target CFL of `0.1` for flow-quality checks; larger values are stress
tests and can cause substantial particle clustering. The bandwidth is a traffic
model, not a hardware performance-counter measurement.

Use `--benchmark-visible` instead of `--benchmark` to show the same dam-break
run with perspective projection, depth testing, environment geometry, and the
liquid surface mesh. Its title displays step progress, current CFL, and
estimated volume error. The run exits after the requested number of steps;
closing the window early marks the run as incomplete.

For a sustained rendering and frame-rate measurement, run:

```powershell
build\Release\cg_particle_preview.exe --benchmark-preview 50000 600 results\sustained_preview_50k.csv
```

The grid defaults to `24^3`. Add a final grid-resolution argument of `24`, `32`,
or `40` to compare how simulation-grid density affects scaling; for example:

```powershell
build\Release\cg_particle_preview.exe --benchmark-preview 500000 60 results\sustained_preview_500k_32.csv 32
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

The CSV estimates fluid volume by summing occupied-cell fractions from P2G
particle counts; `V0` is measured on the unadvanced initial particle state with
the same grid estimator, and
`volume_loss_percent` is `abs(Vt - V0) / V0 * 100`. This grid-occupancy estimate
is sensitive to particle clustering and is not an exact free-surface volume
measurement. Divergence RMS (1/s) is measured over fluid cells before and
after projection; it diagnoses pressure-projection effectiveness but does not
by itself validate overall flow accuracy. Benchmark results remain diagnostic
and do not validate FLIP/ST-FLIP stability or accuracy.
