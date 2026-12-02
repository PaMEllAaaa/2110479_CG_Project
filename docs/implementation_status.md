# Proposal target check

The proposal sets a minimum point-cloud target of 50,000 particles at 60 FPS
(16.6 ms/frame), while its headline target also calls for a complete FLIP / ST-FLIP
step at that scale on a consumer GPU.

## Implemented integration and checks

- The Windows preview dispatches grid clear -> P2G -> grid normalization ->
  divergence -> pressure clear -> 40 ping-pong Jacobi iterations -> velocity
  projection -> G2P -> advection. Visible mode then splats the current particle
  positions into a 40^3 density field, blurs it, and extracts a triangle mesh
  with a GPU marching-cubes surface pass.
- The mesh uses density-gradient normals and an opaque lit material. A static
  environment mesh supplies the floor, two open boundary walls, a solid orange
  cube, and an upright cone; water refraction and a skybox are not implemented.
- GPU barriers order all dependent simulation, density, extraction, indirect
  draw, and vertex-read operations. There is no per-frame particle readback or
  CPU mesh upload.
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

The volume estimate uses the P2G cell counts, caps each cell's occupancy at its
rest-density estimate. It obtains `V0` from an unadvanced initial-state P2G
pass using that same grid estimator, then compares each `Vt` using
`abs(Vt - V0) / V0 * 100`. It is a useful diagnostic for this coarse grid, not
a validated free-surface volume measurement. That baseline did **not** meet the proposal's CFL=5 or volume-loss criteria and
must not be presented as a successful FLIP/ST-FLIP evaluation.

The current MAC-grid solver was then run at 50,000 particles. At target CFL 0.1
for 600 steps, measured CFL averaged 0.0993 (maximum 0.1186), particles remained
moving for all 600 steps, and the maximum occupied-cell volume error estimate
was 12.24%. Mean GPU time was 30.67 ms/step and host wall time was 101.24
ms/step. Final particle mean was `(x,y,z) = (0.622, 0.139, 0.523)`, consistent
with the dam spreading across the floor. This is a substantial improvement
over the old CFL-5 run, but still does not establish physical accuracy or meet
the 60-FPS target.

```powershell
build\Release\cg_particle_preview.exe --benchmark 50000 600 0.1 results\dam_break_cfl01.csv
```

At target CFL 1, the 120-step run reached a maximum measured CFL of 1.23 and
48.36% maximum occupied-cell volume error. Larger target CFL values are
therefore unsuitable for flow-quality validation with this coarse solver.

The new `--benchmark-preview` mode disables validation and per-frame particle
readback, warms up for 120 frames, then measures a sustained visible run with
per-pass GPU timestamps. On this session's display, 50,000 particles over 600
measured frames produced a `1540x941` swapchain, 50.22 effective host FPS,
19.23 ms mean GPU frame time (20.40 ms p95), and 16.19 ms mean P2G time. This
identifies P2G as the dominant measured pass, but **is not a 1080p result**:
the window system limited the swapchain extent. Re-run on a display reporting
exactly `1920x1080` before comparing against the proposal's 16.6 ms target.

## Solver scope and remaining proposal validation

This integrated pass chain is an experimental, coarse-grid FLIP/PIC solver, not
a validated Standard FLIP/ST-FLIP implementation. P2G and G2P use
component-wise trilinear weights on staggered MAC velocity faces, with pressure
stored at cell centers. G2P blends a 95% FLIP velocity delta with a 5% PIC
sample; pre-force face velocities are retained to calculate the delta.
ST-FLIP temporal transfer and an integrated GPU pressure-residual measurement
are not implemented.
The estimated bandwidth must be replaced with hardware performance counters
when available. Density-profile error, a physically validated volume metric,
Standard FLIP-vs-ST-FLIP comparison, and 50k-500k full-step benchmarks remain
unmeasured.
