# 2110479_CG_Project

## Build

The project requires CMake 3.24+, a C++20 compiler, and the Vulkan 1.3 SDK.
On Windows, configure and build with:

```powershell
cmake -S . -B build
cmake --build build --config Release
```

## Particle preview

Run `build/Release/cg_particle_preview.exe` to open a point-cloud preview with
50,000 deterministic particles. Pass another count (from 1 to 500,000) as the
first argument to change the cloud size. The preview uses a Vulkan 1.3 swapchain
and dynamic-rendering point pipeline. Each frame dispatches grid clear, P2G,
grid normalization, divergence, pressure clear, 40 Jacobi iterations, velocity
projection, G2P, and advection before the vertex shader reads the same GPU
particle storage buffer. The grid is 24^3 and P2G uses `VK_EXT_shader_atomic_float`
buffer atomics, so the preview requires a device that supports this feature.
The window title reports the combined simulation-and-render frame rate.

## Vulkan checks

Run `build/Release/cg_fluid_headless.exe` to check Vulkan setup, run 120 GPU
particle-advection steps for 50,000 particles, compare a sample against the CPU
reference, and print the measured batch time and throughput. The executable
enables Vulkan validation by default; `--no-validation` disables it explicitly.

The headless executable runs the particle-advection CPU-reference check and the
Vulkan smoke test. The interactive preview runs the current GPU pass chain and
renders its output. This integration uses a simple one-cell P2G deposit and
nearest-cell PIC-style G2P transfer as a working baseline; it is not yet a
validated Standard FLIP/ST-FLIP solver.

## Dam-break benchmark

The Windows preview includes a 3D dam-break scene in a unit-cube domain. The
initial fluid block spans `[0.12, 0.42] x [0.12, 0.68] x [0.12, 0.88]`; a
solid obstacle spans `[0.54, 0.68] x [0, 0.32] x [0.34, 0.66]`. The simulation
grid is `24^3` with 40 Jacobi iterations. Run the fixed-step compute-only
benchmark and write per-step measurements to CSV:

```powershell
build\Release\cg_particle_preview.exe --benchmark 50000 1800 5 results\dam_break.csv
```

The arguments are particle count, step count, target CFL, and CSV path. This
mode creates no window or swapchain, adapts `dt` from the previous step's
maximum particle speed, and records measured CFL, GPU timestamp duration,
host wall time, volume estimate, and estimated memory bandwidth. The bandwidth
is a traffic model, not a hardware performance-counter measurement.

Use `--benchmark-visible` instead of `--benchmark` to show the same dam-break
run with perspective projection, depth testing, and an orange point-cloud
obstacle. Its title displays step progress, current CFL, and estimated volume
error. The run exits after the requested number of steps; closing the window
early marks the run as incomplete.

The CSV estimates fluid volume by summing occupied-cell fractions from P2G
particle counts; `V0` is measured on the unadvanced initial particle state with
the same grid estimator, and
`volume_loss_percent` is `abs(Vt - V0) / V0 * 100`. This grid-occupancy estimate
is sensitive to particle clustering and is not an exact free-surface volume
measurement. The current transfer is PIC-style and strongly dissipative, so
benchmark results remain diagnostic and do not validate FLIP/ST-FLIP stability
or accuracy.
