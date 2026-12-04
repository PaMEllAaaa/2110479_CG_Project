# Density Error vs. a Low-CFL Reference, and 1080p Frame Time (RTX 4060)

**Date:** 2026-12-05
**Data:**
- `results/2026-12-05_density_ref_rtx4060/`: Standard FLIP at target CFL 0.25 (2 repeats), plus the density-error analysis of the CFL sweep in `derived/`
- `results/2026-12-05_preview_1080p_rtx4060/`: sustained 1080p preview runs, both methods

Both use the same Release build as the CFL sweep (built from `859b31d`; the sweep ran at `999b8cc` and these runs at `4c62f93`, which only change docs).

## 1. Slice-density error vs. a CFL 0.25 reference (criterion C2, ≤ 5%)

### 1.1 Setup

| Setting | Value |
| :-- | :-- |
| Reference | Standard FLIP, target CFL 0.25, 1,800 steps (3.35 simulated seconds), 2 repeats |
| Candidates | All 20 runs of the CFL sweep (`results/2026-12-04_cfl_sweep_rtx4060/`): both methods, CFL 1/2/5/8/10, 2 repeats |
| Shared settings | 50,000 particles, 40³ grid, 40 Jacobi iterations, density correction ON, dam break with cube and cone |
| Metric | Total-variation distance between the normalized 16-slice vertical particle profiles, `0.5 Σ|ref_i − cand_i| × 100`, with the reference interpolated to each candidate's simulation time |
| Window | 0–3 s (the dam-break phase; the reference ends at 3.35 s) |
| Noise floor | Reference repeat 2 vs repeat 1 |

Commands:

```powershell
python tools\run_gpu_pair.py --experiment density_ref_rtx4060 --tag ref --methods standard --target-cfl 0.25 --steps 1800 --grid 40 --jacobi 40 --repeats 2
python tools\compare_density_to_reference.py --reference results\2026-12-05_density_ref_rtx4060\raw\gpu_ref_r1_standard.csv --reference results\2026-12-05_density_ref_rtx4060\raw\gpu_ref_r2_standard.csv results\2026-12-04_cfl_sweep_rtx4060 --out results\2026-12-05_density_ref_rtx4060\derived
python tools\density_error_by_phase.py results\2026-12-05_density_ref_rtx4060\derived
```

The reference itself is stable and close to volume-preserving: particle-density
volume loss is 2.8% / 2.2% at the end of repeat 1 / 2 (mean over the last 10%
of steps 2.2% / 1.8%; peak 7.8% during the impact), 0 validation errors.
Note that this covers only 3.35 s, while the sweep's "tail" losses are measured
after 30–106 s of settling, so the two are not directly comparable.

### 1.2 Results (0–3 s, mean of 2 repeats)

| Target CFL | Standard: mean error | Standard: P95 | ST-FLIP: mean error | ST-FLIP: P95 |
| --: | --: | --: | --: | --: |
| 1 | 6.5% | 12.0% | 6.5% | 11.1% |
| 2 | 13.5% | 21.6% | 12.5% | 20.7% |
| 5 | 27.2% | 35.6% | 23.6% | 30.8% |
| 8 | 33.9% | 46.3% | 27.7% | 36.9% |
| 10 | 44.9% | 64.1% | 29.7% | 40.5% |

Noise floor (reference repeat 2 vs 1): **0.9% mean, 2.1% P95**. Repeats of the
same candidate agree within 0.1–1.3 points.

By phase (mean error, both repeats):

| Target CFL | Method | 0–0.5 s | 0.5–1 s | 1–2 s | 2–3 s |
| --: | :-- | --: | --: | --: | --: |
| 1 | Standard | 3.9% | 4.7% | 7.6% | 9.2% |
| 1 | ST-FLIP | 4.3% | 5.0% | 7.7% | 8.2% |
| 5 | Standard | 20.2% | 19.6% | 31.9% | 29.9% |
| 5 | ST-FLIP | 17.0% | 16.0% | 27.3% | 28.8% |
| 10 | Standard | 26.9% | 29.9% | 45.9% | 61.0% |
| 10 | ST-FLIP | 23.0% | 22.2% | 36.4% | 30.5% |

(All CFLs: `derived/density_vs_reference_by_phase.csv`.)

### 1.3 Findings

* **C2 fails for both methods at every tested CFL.** Even at CFL 1 the mean
  error is 6.5% (P95 11–12%). Only the first 0.5–1 s at CFL 1 stays under 5%.
* **ST-FLIP is closer to the reference than Standard FLIP from CFL 2 up**, and
  the gap grows with CFL: 3.6 points at CFL 5, 6.2 at CFL 8 and 15.2 at CFL 10
  (P95 64% vs 41%). At CFL 1 the two are equal.
* The error grows over time and tracks volume loss: the compressed water
  layer puts more particles in the lowest slices than the CFL 0.25 reference
  does. Standard FLIP at CFL 10 reaches 61% in the 2–3 s window, when its
  volume loss is already about 70%; ST-FLIP stays near 30%.
* This replaces the earlier 2.17% figure, which compared ST-FLIP with
  Standard FLIP (both at CFL 5, old solver) and never tested against a
  converged reference.

## 2. Frame time at 1920×1080 (criterion C1, ≤ 16.6 ms)

### 2.1 Setup

`--benchmark-preview` draws the dam break in a visible 1920×1080 window
(liquid surface mesh, environment) with one simulation step per frame at a
fixed dt of 1/60 s, after 120 warm-up frames, with Vulkan validation off. The
CSV records the GPU timestamp span of each frame and every pass.

| Setting | Value |
| :-- | :-- |
| Particles / grid | 50,000 / 40³, 40 Jacobi iterations, density correction ON, surface render mode |
| Runs | 3 repeats × 3,600 frames per method (reported), plus a first pass of 3 × 600 frames |
| Order | Alternating (Standard first in repeats 1 and 3) |
| Swapchain | 1920×1080 in all 12 runs |
| GPU clock | Logged with `nvidia-smi` every 500 ms: 2,490–2,505 MHz, P0, ≤ 65 °C through the 3,600-frame runs |

```powershell
build\Release\cg_particle_preview.exe --benchmark-preview 50000 3600 <csv> 40 <standard|st-flip> surface
python tools\summarize_preview.py results\2026-12-05_preview_1080p_rtx4060
```

### 2.2 Results (3,600-frame runs, mean of 3 repeats)

| Method | Mean GPU frame (range of runs) | P95 | Max | Simulation passes | Render passes | Host loop |
| :-- | --: | --: | --: | --: | --: | --: |
| Standard FLIP | 7.89 ms (7.62–8.08) | 8.76 ms | 11.3 ms | 7.72 ms | 0.17 ms | 114 FPS |
| ST-FLIP | 7.90 ms (7.84–7.98) | 8.83 ms | 11.1 ms | 7.73 ms | 0.17 ms | 114 FPS |

Pass means (ms, Standard / ST-FLIP): P2G 1.27 / 1.31, grid operations 2.66 /
2.67, pressure solve 1.02 / 1.00, projection 0.96 / 0.92, G2P 0.34 / 0.34,
advection 0.71 / 0.72, density correction 0.77 / 0.77.

* **C1 passes for both methods** at 50k particles on 40³: P95 below 8.9 ms
  and the slowest single frame 11.3 ms, against 16.6 ms. This is the opposite
  of what the benchmark-mode step times (36–65 ms) suggested.
* The two methods cost the same per frame in preview (within 0.1%).
* The 600-frame first pass gave the same picture except one Standard run that
  held 12.2 ms throughout (it ran first in the batch, when `nvidia-smi` still showed the GPU in P3; probably a lower clock state);
  that is why the reported runs are the longer ones.

### 2.3 Why benchmark mode was about 5× slower

The `--benchmark` runs read back particles and compute the volume metric on the
CPU after every step (about 250 ms of host time per step), so the GPU idles
between steps and starts each step from a low-power state. Every pass slows by
a similar factor: in the CFL 0.25 reference, Jacobi takes 7.0 ms vs 1.0 ms in
preview, the density correction 5.2 vs 0.77 ms, and P2G 6.0 vs 1.3 ms. So:

* **Absolute milliseconds from benchmark mode (Sections 9.2–9.5 of the
  experimental log, report 5.1–5.4) overstate the real-time cost by about
  4.5–7×.** Use the preview numbers for any real-time claim.
* Ratios between methods and CFL settings measured in the same mode (for
  example the 1.21× speedup in the CFL sweep) are still comparable, because
  the slowdown applies to every pass alike.

### 2.4 Limits

* The preview steps at a fixed dt of 1/60 s, so it does not reproduce the CFL
  5–10 runs. In benchmark mode Standard FLIP's step grows 1.64× from CFL 1 to
  CFL 10 (P2G gather on compressed water). Scaling the 7.9 ms preview frame by
  that factor gives roughly 13 ms, still under 16.6 ms, but this is an
  estimate, not a measurement.
* Only 50k particles were measured. The 500k case (old solver, 32³) was 49.7 ms
  and is covered by the particle-count ablation, which has not been rerun.
* Host-loop FPS is the submission/present loop, not a display scanout
  measurement.
