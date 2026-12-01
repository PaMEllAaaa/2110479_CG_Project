# Proposal target check

The proposal sets a minimum point-cloud target of 50,000 particles at 60 FPS
(16.6 ms/frame), while its headline target also calls for a complete FLIP / ST-FLIP
step at that scale on a consumer GPU.

## Implemented integration and checks

- The Windows preview now dispatches grid clear -> P2G -> grid normalization ->
  divergence -> pressure clear -> 20 ping-pong Jacobi iterations -> velocity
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

## Solver scope and remaining proposal validation

This integrated pass chain is a working baseline, not a validated Standard
FLIP/ST-FLIP implementation. P2G deposits each particle into one nearest cell;
G2P samples one nearest cell and overwrites particle velocity (PIC-style).
Trilinear transfers, FLIP velocity deltas, ST-FLIP temporal transfer, and a
quantitative pressure residual check are not implemented in this integration.
The proposal's CFL stability, density-profile error, volume loss, Standard
FLIP-vs-ST-FLIP comparison, and 50k-500k full-step benchmarks remain unmeasured.
