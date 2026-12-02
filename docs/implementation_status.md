# Proposal target check

The proposal sets a minimum point-cloud target of 50,000 particles at 60 FPS
(16.6 ms/frame), while its headline target also calls for a complete FLIP / ST-FLIP
step at that scale on a consumer GPU.

## Implemented integration and checks

- The Windows preview now dispatches grid clear -> P2G -> grid normalization ->
  divergence ->   pressure clear -> 40 ping-pong Jacobi iterations -> velocity
  projection -> G2P -> advection, then renders from the same GPU particle SSBO.
- The frame uses GPU barriers between each dependent compute pass and a
  compute-write to vertex-read barrier before drawing. There is no per-frame
  particle readback or CPU vertex upload.
- P2G's float atomic add is gated on `VK_EXT_shader_atomic_float` and
  `shaderBufferFloat32AtomicAdd`; unsupported devices are rejected during
  physical-device selection.
- `particle_advection.comp` advances 50,000 particles for 120 steps on the GPU.
- The first GPU particle is compared with a CPU reference, all GPU positions are
  checked for finite in-bounds coordinates, and Vulkan validation is enabled by
  default.
- CMake compiles the existing P2G, G2P, advection, divergence, pressure-clear,
  Jacobi, and velocity-projection shaders.

## Current result

On the available NVIDIA GeForce RTX 4060 Laptop GPU, repeated Release headless
runs measured 32.77-47.55 ms for a batch of 120 advection dispatches (0.273-
0.396 ms/step, or 126-183 Mparticles/s). The sample particle matched the CPU
reference with zero reported position-y and velocity-y error. This is an
advection-only reference check; the interactive run separately measures the
integrated pass chain.

The Vulkan point renderer uses a Win32 surface and swapchain, a point-list
graphics pipeline, and Vulkan 1.3 dynamic rendering. The integrated
simulation-and-render window ran at about 144 FPS (about 6.94 ms/frame) with
50,000 particles in a 1920x1080 window on the RTX 4060 Laptop GPU. No Vulkan
validation messages were emitted during the preview run.

## 3D dam-break benchmark

The benchmark now has a unit-cube domain, a 24^3 grid, a dam block
`[0.12, 0.42] x [0.12, 0.68] x [0.12, 0.88]`, and a solid obstacle
`[0.54, 0.68] x [0, 0.32] x [0.34, 0.66]`. The visible mode uses a perspective
camera, depth testing, and orange obstacle points. `--benchmark` is compute-only
and creates no Win32 window or swapchain; `--benchmark-visible` renders the
same simulation state.

The 50,000-particle, 1,800-step headless run is saved at
`results/dam_break_50k_1800_cfl5.csv`. On the available RTX 4060 Laptop GPU:

- Mean GPU timestamp: 16.99 ms/step; maximum: 22.01 ms.
- Mean host wall time including readback/metrics: 62.20 ms/step.
- Measured CFL: mean 0.0493, maximum 7.10; only 4 steps exceeded 5, and
  particles had nonzero speed on only 36 of 1,800 steps.
- Occupied-cell volume estimate: mean error 89.37%, maximum 95.06%.
- Estimated bandwidth model: mean 2.31 GB/s. This is not a hardware-counter
  measurement.

The volume estimate uses the P2G cell counts, caps each cell's occupancy at its
rest-density estimate. It obtains `V0` from an unadvanced initial-state P2G
pass using that same grid estimator, then compares each `Vt` using
`abs(Vt - V0) / V0 * 100`. It is a useful diagnostic for this coarse grid, not
a validated free-surface volume measurement. The results show
that this implementation does **not** meet the proposal's CFL=5 or volume-loss
criteria; they must not be presented as a successful FLIP/ST-FLIP evaluation.

Run the benchmark with:

```powershell
build\Release\cg_particle_preview.exe --benchmark 50000 1800 5 results\dam_break_50k_1800_cfl5.csv
```

## Solver scope and remaining proposal validation

This integrated pass chain is a working baseline, not a validated Standard
FLIP/ST-FLIP implementation. P2G deposits each particle into one nearest cell;
G2P samples one nearest cell and overwrites particle velocity (PIC-style).
Trilinear transfers, FLIP velocity deltas, ST-FLIP temporal transfer, and a
quantitative pressure residual check are not implemented in this integration.
The estimated bandwidth must be replaced with hardware performance counters
when available. Density-profile error, a physically validated volume metric,
Standard FLIP-vs-ST-FLIP comparison, and 50k-500k full-step benchmarks remain
unmeasured.
