# Particle-Count Sweep and GPU Memory (Ablation 3, RTX 4060)

**Date:** 2026-12-05
**Data:** `results/2026-12-05_particle_sweep_rtx4060/`
**Analysis:** `python tools/summarize_particle_sweep.py results/2026-12-05_particle_sweep_rtx4060`

## 1. Setup

| Setting | Value |
| :-- | :-- |
| Mode | `--benchmark-preview`: visible 1920×1080 window, one simulation step per frame at a fixed dt of 1/60 s, then surface reconstruction and drawing |
| Particle counts | 50k, 100k, 250k, 500k |
| Methods | Standard FLIP, ST-FLIP |
| Repeats | 3 per count and method, alternating method order; 6 at 500k (see 3.3) |
| Frames | 1,800 measured after 120 warm-up frames |
| Shared settings | 40³ grid, Jacobi 40, density correction ON, surface rendering, dam break with cube and cone |
| GPU | RTX 4060 Laptop, P0 at 2.49–2.52 GHz throughout (`raw/gpu_clocks*.csv`), max 67 °C |
| Build | commit `cd6d79a` plus uncommitted changes in `src/particle_preview.cpp` that only add memory reporting and skip out-of-date frames; no simulation or timing code changed |

Preview mode is used rather than benchmark mode because benchmark mode spends
about 250 ms per step on the CPU volume metric, which lets the GPU clock down
and inflates every pass by 4.5–7× (see `docs/st_flip_density_and_1080p_summary.md`).
The preview numbers are real-time costs. The grid stays at 40³ (the largest
the app supports), so particles per fluid cell grow with the count: about 6.6
per initial fluid cell at 50k and 66 at 500k.

Commands:

```powershell
build\Release\cg_particle_preview.exe --benchmark-preview <50000|100000|250000|500000> 1800 results\2026-12-05_particle_sweep_rtx4060\raw\preview_1080p_n<count>_r<repeat>_<standard|st-flip>.csv 40 <standard|st-flip> surface
python tools\summarize_particle_sweep.py results\2026-12-05_particle_sweep_rtx4060
```

### 1.1 Memory reporting (new)

Each preview and benchmark CSV now has a `# vram_*` line after warm-up and a
`# vram_end_*` line at the end of the run:

- `app_device_local_bytes` / `app_host_visible_bytes`: the sum of the app's own
  `vkAllocateMemory` calls, split by heap. On the RTX 4060 heap 0 is the
  8 GB device-local heap (VRAM) and heap 1 is system RAM.
- `budget_device_local_usage_bytes`: `VK_EXT_memory_budget` per-process heap
  usage. It also counts driver-owned memory such as the swapchain images and
  command buffers.
- `allocations`: every allocation as `h<heap>:<bytes>`, in creation order.

The start and end lines were identical in every run, so memory does not grow
during a run.

## 2. Results

### 2.1 Frame time (mean of repeats)

| Particles | Method | Runs | Mean GPU frame (range of run means) | P95 | Simulation | Rendering | ST / Standard | ≤ 16.6 ms (P95) |
| --: | :-- | --: | --: | --: | --: | --: | --: | :-: |
| 50k | Standard | 3 | 7.79 ms (7.43–8.01) | 8.56 ms | 7.62 ms | 0.17 ms | – | pass |
| 50k | ST-FLIP | 3 | 7.94 ms (7.55–8.14) | 8.70 ms | 7.77 ms | 0.17 ms | 1.02 | pass |
| 100k | Standard | 3 | 9.47 ms (9.41–9.56) | 10.47 ms | 9.28 ms | 0.19 ms | – | pass |
| 100k | ST-FLIP | 3 | 9.55 ms (9.46–9.61) | 10.56 ms | 9.36 ms | 0.19 ms | 1.01 | pass |
| 250k | Standard | 3 | 14.34 ms (14.06–14.53) | 16.14 ms | 14.10 ms | 0.24 ms | – | pass |
| 250k | ST-FLIP | 3 | 14.57 ms (14.29–14.86) | 16.28 ms | 14.33 ms | 0.24 ms | 1.02 | pass |
| 500k | Standard | 6 | 24.76 ms (21.70–28.22) | 26.94 ms | 24.44 ms | 0.33 ms | – | FAIL |
| 500k | ST-FLIP | 6 | 24.58 ms (22.25–29.81) | 26.71 ms | 24.25 ms | 0.33 ms | 0.99 | FAIL |

- **Both methods cost the same at every count** (ST-FLIP within +2% / −1% of
  Standard, inside the run-to-run spread).
- **C1 (≤ 16.6 ms at 1080p) holds up to 250k particles** for both methods,
  with little margin: P95 is 16.1–16.5 ms in every 250k run. At 500k the frame
  takes about 25 ms (about 40 FPS).
- Frame time grows linearly, about **3.7–3.8 ms per 100k particles** on top of
  a fixed 5.6–5.8 ms (`derived/particle_sweep_scaling.csv`). On that fit the
  mean frame reaches 16.6 ms at about 290k particles; with the P95 the limit is
  about 250k.
- The 50k result matches the separate 1080p study (7.89 / 7.90 ms over
  3 × 3,600 frames).

![Frame time vs particle count](../results/2026-12-05_particle_sweep_rtx4060/derived/particle_sweep_frame_time.svg)

### 2.2 Per-pass GPU time (ms, mean of repeats)

| Particles | Method | P2G (bin + gather) | Grid ops | Pressure solve | Projection | G2P | Advection | Density correction |
| --: | :-- | --: | --: | --: | --: | --: | --: | --: |
| 50k | Standard | 1.24 | 2.66 | 0.99 | 0.92 | 0.34 | 0.71 | 0.76 |
| 50k | ST-FLIP | 1.29 | 2.74 | 1.01 | 0.92 | 0.34 | 0.71 | 0.77 |
| 100k | Standard | 1.90 | 2.59 | 0.99 | 0.99 | 0.58 | 1.29 | 0.94 |
| 100k | ST-FLIP | 2.03 | 2.65 | 0.97 | 0.95 | 0.58 | 1.25 | 0.92 |
| 250k | Standard | 4.48 | 2.41 | 0.99 | 0.85 | 1.22 | 2.75 | 1.39 |
| 250k | ST-FLIP | 4.60 | 2.48 | 1.00 | 0.88 | 1.24 | 2.69 | 1.44 |
| 500k | Standard | 11.36 | 2.36 | 0.94 | 0.81 | 2.23 | 4.73 | 2.01 |
| 500k | ST-FLIP | 10.92 | 2.45 | 0.97 | 0.82 | 2.24 | 4.75 | 2.09 |

Every pass is in `derived/particle_sweep_passes.csv`.

- **Per-particle passes scale linearly and dominate above 100k:** P2G about
  2.2 ms, advection 0.9 ms, G2P 0.4 ms and density correction 0.3 ms per 100k
  particles. At 500k they are about 80% of the frame.
- **Grid passes are flat:** grid operations, the Jacobi solve and projection
  cost about 4.2 ms in total at every count, because the grid stays 40³. This
  is most of the 50k frame and why the frame does not halve from 100k to 50k.
- ST-FLIP's extra work (phase-field and per-particle time residual) does not
  show as a measurable cost in any pass.

![Per-pass time vs particle count](../results/2026-12-05_particle_sweep_rtx4060/derived/particle_sweep_p2g.svg)

### 2.3 GPU memory

| Particles | App VRAM (device-local) | App host-visible (system RAM) | Process VRAM (memory budget) |
| --: | --: | --: | --: |
| 50k | 75.3 MiB | 5.7 MiB | 281.6 MiB |
| 100k | 76.2 MiB | 7.2 MiB | 282.5 MiB |
| 250k | 79.1 MiB | 11.8 MiB | 286.9–287.9 MiB |
| 500k | 83.9 MiB | 19.4 MiB | 293.6 MiB |

- **Memory is identical for both methods.** ST-FLIP keeps its time residual in
  spare components of the existing particle struct, so it adds no buffers.
- **52 bytes per particle:** 32 B for the particle itself (position and
  velocity, `vec4` each) in system RAM, plus 20 B in VRAM (4 B linked-list next
  index, 16 B P2G weight sums). The fixed part is 74.3 MiB of VRAM, of which
  65.2 MiB is the surface-mesh vertex buffer (39³ cubes × 36 vertices) and
  8.4 MiB the 1080p depth buffer; the 40³ grid buffers are a few MiB.
- The process uses about **0.28–0.29 GiB of VRAM** in total at every count
  (the swapchain and driver allocations account for the rest), under 4% of the
  8 GiB card. 500k particles would fit many times over.

![Memory vs particle count](../results/2026-12-05_particle_sweep_rtx4060/derived/particle_sweep_memory.svg)

## 3. Findings and caveats

### 3.1 The particle buffer lives in system RAM

`createMappedBuffer` asks for `HOST_VISIBLE | HOST_COHERENT` memory and takes
the first matching type. On this laptop that is memory type 2 on heap 1,
system RAM, not the device-local host-visible type 4 (heap 0). So the particle
buffer, and the mapped grid, pressure and parameter buffers, are read and
written by the GPU over PCIe every pass. This is the likely reason P2G costs
2.2 ms per 100k particles. Moving the particle buffer to device-local memory,
with a staging copy for the initial upload and for benchmark readback, is the
most promising speed-up for high particle counts. It was not tested here.

### 3.2 Run-to-run spread at 500k

At 500k the P2G gather pass takes between 4.2 and 11.7 ms depending on the
launch, but stays constant within a run (the same value in every 300-frame
block). The clocks stayed at P0 2.5 GHz, and the scene is deterministic, so
the likely cause is where the system-RAM particle buffer lands for that
process, which also fits 3.1. This is a guess. Because of it, 500k got 6
repeats per method instead of 3; the method means then differ by 0.7%.

### 3.3 Rerun of one invalid run

In the first pass, the 250k Standard repeat 2 lost its swapchain after frame
600 (the window went out of date, probably a display change), so the
remaining 1,200 frames submitted nothing and repeated the previous frame's
timestamps. That run is kept in the git-ignored `incomplete/` folder and was
rerun. The app now skips such frames and writes
`# skipped_out_of_date_frames=N` (0 in the 7 runs made after the fix), and
`summarize_particle_sweep.py` drops runs with more than 1% repeated-timestamp
frames. The same check finds 375 and 477 such frames in two of the 600-frame
first-pass runs of the 1080p study; the 3,600-frame runs reported there are
clean.

### 3.4 Limits

- Fixed dt of 1/60 s, so this measures cost per step, not ST-FLIP's
  larger stable step. Cost per simulated second at CFL 5–10 is in
  `docs/st_flip_cfl_sweep_summary.md` (50k only).
- The grid stays 40³, so higher counts mean more particles per cell rather
  than a finer simulation. Volume loss and stability were not measured at
  higher counts (preview mode has no volume metric).
- Validation was off in these runs (the preview default); a 500k ST-FLIP smoke
  run with validation on reported 0 errors and 0 warnings.
