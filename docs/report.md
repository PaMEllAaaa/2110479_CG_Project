# Real-Time Spatiotemporal FLIP (ST-FLIP) vs. Standard FLIP on the GPU (Vulkan 1.3)

**Course:** 2110479 Computer Graphics, final project report

**Team:**

| Name | Student ID | Role |
| :-: | :--- | :--- |
| Napas Ruttanapunyagorn | 6730262921 | Pressure Solver & Evaluation/Experiment Lead |
| Pumwaree Pipithsuksunt | 6731338121 | ST-FLIP Compute & Particle Transfers |
| Siripudsorn Raksutakan | 6731353521 | Vulkan Architecture & Dynamic Pipeline |

**Code:** branch `feat/pipeline`, commit `9afcf87`. Every number in this
report comes from a measured run in `results/`; each section names the data
folder and, where it differs, the commit the data was measured at. All runs
are on one NVIDIA GeForce RTX 4060 Laptop GPU.

---

## Abstract

We implement a 3D FLIP fluid solver entirely on the GPU with Vulkan 1.3
compute shaders, and a spatiotemporal variant (ST-FLIP) inspired by
Braun et al. (2026) [1], which adds temporal jitter, one-sided temporal P2G weights,
normalized poly6 transfer weights and phase-dependent pressure coefficients.
Both methods run the same 3D dam-break scene with a cube and a cone obstacle
and are evaluated with a repeatable benchmark harness on an RTX 4060 Laptop
GPU. In a 24-run Jacobi study, ST-FLIP reaches 19–35% lower post-projection
divergence than Standard FLIP at 40–100 iterations, but twice the divergence
at 20 iterations. Both methods lose most of their volume at a target CFL of 5
(73–75%); a position-only density correction reduces that to 27.5% (Standard)
and 23.6% (ST-FLIP), which still misses the 5% target.
In a CFL sweep (1–10, 20 runs) both methods stay stable up to CFL 10, but
above CFL 5 Standard FLIP loses far more volume (72% vs 32% at CFL 10), so
ST-FLIP's advantage at large time steps is in volume preservation. Because
Standard FLIP is also stable at CFL 10, the speedup per simulated second is
only about 1.2×, short of the 3× target.
Against a CFL 0.25 Standard FLIP reference, neither method meets the 5%
slice-density target at any tested CFL (6.5% for both at CFL 1), but ST-FLIP
stays closer at large steps (29.7% vs 44.9% at CFL 10). In the 1080p preview
both methods run at 7.9 ms per frame (P95 8.8 ms), which meets 60 FPS. A
particle-count sweep (50k–500k) keeps 60 FPS up to 250k particles, costs the
same for both methods at every count (about 3.8 ms per extra 100k particles),
and uses under 0.3 GiB of VRAM at 500k. Throughput rises from 6.4 to
20 Mparticles/s with particle count; the particle passes run at about PCIe
speed because the particle buffer sits in system RAM. Up to CFL 5, larger
steps lose more kinetic energy (up to 10 points over a CFL 0.25 reference) and
ST-FLIP loses 2–4 points less than Standard FLIP.

---

## 1. Introduction and goals

FLIP solvers are limited by the time step: large CFL numbers make standard
FLIP lose volume and flow detail. ST-FLIP [1] treats particle-to-grid transfer
in space *and* time, so that a simulation can take larger steps while keeping
density and volume close to a small-step reference. The goal of the project is
to test whether this holds in a real-time GPU implementation.

Proposal goals:

1. A complete GPU FLIP pipeline (P2G, pressure projection, G2P, advection,
   surface rendering) in Vulkan 1.3, with no per-frame CPU readback.
2. An ST-FLIP branch of the same pipeline, switchable at run time.
3. A 3D dam-break scene with obstacles (cube and cone), 50k–500k particles.
4. A quantitative comparison of both methods against the success criteria
   below, with ablations over particle count, Jacobi iterations and CFL.

### 1.1 Success criteria

| # | Criterion | Target |
| :-: | :--- | :--- |
| C1 | Frame time at 1920×1080 | ≤ 16.6 ms (60 FPS) |
| C2 | Vertical slice-density error vs. a low-CFL reference | ≤ 5% |
| C3 | Max stable CFL | ≥ 5 |
| C4 | Volume loss $E_v = \lvert V_t - V_0\rvert / V_0$ in a closed container | ≤ 5% (stretch ≤ 2%) |
| C5 | Speedup (wall time per simulated second, ST-FLIP vs. Standard FLIP at its max stable CFL) | ≥ 3× |
| C6 | Vulkan validation errors | 0 |
| C7 | VRAM usage | none (reported as a measured metric) |

The proposal sets the frame-time target (C1) for 50k–500k particles on an
RTX 3060 baseline. Only an RTX 4060 Laptop GPU was available, so every result
here is from that card (Section 7.1).

The proposal also lists metrics without targets, reported for both methods:
kinetic-energy loss (accuracy and stability, Section 5.11), particle
throughput in Mparticles/s and memory bandwidth in the CSV export
(Section 5.10).

---

## 2. System overview: the GPU pipeline

All simulation and rendering runs in Vulkan 1.3 compute and graphics passes
(`shaders/compute`, `shaders/render`). One simulation step dispatches:

1. **Grid clear** – also builds the static wall/obstacle mask once per cell.
2. **Particle binning** – each particle is inserted into a per-cell linked list
   with integer atomics.
3. **P2G gather** – one invocation per grid cell walks the neighbouring bins
   once and accumulates all three MAC face velocities. This replaced a
   floating-point-atomic scatter; at 500k particles on a 32³ grid it cut the
   GPU frame by about 3.7×.
4. **Grid normalization**, then **density correction** (Section 4.3, on by
   default since `859b31d`).
5. **Divergence** of the staggered MAC velocity on fluid cells.
6. **Pressure clear** and **Jacobi pressure iterations** (ping-pong buffers,
   default 40), air as Dirichlet $p = 0$, solids as Neumann.
7. **Velocity projection**, then **two layers of velocity extrapolation** into
   the air so G2P and advection near the surface read valid velocities.
8. **G2P** with a 98% FLIP / 2% PIC blend.
9. **Advection** through the projected grid velocity with RK3 (Ralston),
   sub-stepped so every sub-step has local CFL ≤ 1 (at most 128 sub-steps).

The time step comes from a target CFL and the current maximum particle speed,
capped at 0.1 s. Grid sizes of 24³, 32³ and 40³ are supported; all current
experiments use 40³ with 50,000 particles (about 6.6 particles per initial
fluid cell).

**Rendering.** Particles are splatted into a 40³ density field, blurred with a
3-tap binomial filter, and meshed with a GPU marching-cubes pass that writes an
indirect draw. The mesh uses density-gradient normals and opaque lighting;
vertices near walls are blended toward the collider for visual contact. A
particle-point render mode skips the surface passes. There is no per-frame
particle readback or CPU mesh upload. ST-FLIP particles are re-synchronized to
the shared frame time before drawing (render only).

**Scene.** Unit-cube container, dam block $[0.12,0.42]\times[0.12,0.68]\times[0.12,0.88]$,
cube obstacle $[0.72,0.88]\times[0,0.16]\times[0.12,0.28]$, upright cone at
$(x,z)=(0.20,0.80)$, radius 0.12, height 0.32.

### 2.1 Interactive control panel (Dear ImGui)

The preview draws a Dear ImGui panel inside the frame's dynamic-rendering
scope. It offers a method toggle (Standard / ST-FLIP / ST ablations) that
restarts the scene in place without recreating Vulkan objects, a scene choice
(dam break or random cube), a live target-CFL slider, a density-correction
checkbox, and a status block with FPS, step, simulated time, dt, max speed,
measured CFL and running validation counts.
![Interactive preview of the dam break running ST-FLIP, with the ImGui control panel](figures/preview_st-flip_50k_t041.png)

*Figure 1. Interactive preview: ST-FLIP, 50k particles, 40³ grid, t = 0.41 s,
with the Vulkan validation layer on (0 errors, 0 warnings). Performance
numbers in Section 5 are measured in benchmark and benchmark-preview modes,
not from this window.*

### 2.2 Validation counter

A `VK_EXT_debug_utils` messenger counts validation-layer messages. Each
benchmark CSV records `validation_errors` and `validation_warnings` per row and
a closing totals line, and writes every message to `<csv>.validation.log`.
Loader messages (for example a duplicate third-party layer manifest) count as
`general_messages`, not warnings, and a missing validation layer reads `NA`
rather than 0, so a missing layer cannot pass as a clean run.

---

## 3. ST-FLIP implementation

The ST branch shares every pass with Standard FLIP and changes:

- **Temporal residual carryover** – each particle stores a time residual in
  the particle buffer and carries it between steps.
- **Deterministic temporal jitter** – per-particle jitter of the sample time,
  with strength adapted to the local CFL.
- **One-sided temporal P2G weights** (poly6 in time) and **normalized poly6
  spatial weights** in P2G and G2P (Standard uses component-wise trilinear).
- **Phase field** from normalized P2G mass:
  $\phi = \min(\sqrt{\max(m_\text{grid} / \max(0.5\,m_\text{ref}, \epsilon), 0)}, 1)$.
- **Phase-dependent pressure coefficients** on each face,
  $c_f = 1 / \max(\tfrac{\phi_i+\phi_j}{2}, 0.5) \in [1, 2]$, used consistently
  in the Jacobi solve and the projection. The particle-occupancy mask still
  decides fluid vs. air.

Three ablations are selectable: temporal only, ST without phase, and
linear-space phase. This is a paper-inspired prototype, not a validated
reproduction of the paper [1].

---

## 4. Evaluation method

### 4.1 Hardware and harness

All reported results use an **NVIDIA GeForce RTX 4060 Laptop GPU**
(i7-13620H, 16 GB RAM). The proposal named an RTX 3060 as the baseline
target; no runs were made on an RTX 3060 or any other GPU, so every number in
this report is from the RTX 4060 Laptop GPU only. The laptop also has Intel UHD graphics, which Vulkan
lists first; the app prefers the discrete GPU and `tools/run_gpu_pair.py`
aborts a sweep if any CSV's `# device=` line is not NVIDIA. Runs alternate
Standard and ST-FLIP per repeat. Each experiment folder
`results/<date>_<name>/` holds `raw/` CSVs, `derived/` summaries and a
`manifest.json` with the commit, a dirty-tree flag, the command and SHA-256 of
every CSV.

Timing is GPU timestamps per pass and per group (P2G, grid ops, pressure,
projection, G2P, advection, density correction).

### 4.2 Volume metric

FLIP particles carry mass, not volume, so volume is lost when particles pack
denser than rest. The primary metric (`fluid_volume`, `src/fluid_volume.h`)
splats particles onto an 80³ grid with a poly6 kernel ($R = 0.04$), divides by
the rest density each sample would see (accounting for walls and obstacles),
and counts samples above half rest density. A settled-layer bound
(`column_volume`) gives a lower bound on the loss. On synthetic layers with
known loss the metric is within about 1 point near 5% loss and under-reports
large losses (67% read for a true 80% loss), so large values are conservative.
The older occupied-cell proxy read 15% low before the first step and is not
used for conclusions.

### 4.3 Density correction (added during evaluation)

After P2G, each fluid cell's over-density $s = \max(\rho/\rho_0 - 1, 0)$
(smoothed 1-2-1) drives a Poisson solve $-\nabla^2 q = s$ (20 Jacobi
iterations, $q = 0$ in air), and particles move by $-\nabla q$, capped at one
cell per step. Velocities are unchanged. Both methods use it; it is on by
default and can be turned off with `CG_DENSITY_CORRECTION=0` or the ImGui
checkbox.

---

## 5. Results

### 5.1 Jacobi iteration study

50,000 particles, 40³, target CFL 5, 600 steps, 3 repeats per configuration
(24 runs), no density correction. Data: `results/2026-12-04_jacobi_rtx4060/`.

| Jacobi | Method | Post-proj. divergence RMS | Jacobi GPU (ms) | GPU step (ms) |
| :-: | :-- | --: | --: | --: |
| 20 | Standard | 0.4499 | 2.83 | 35.26 |
| 20 | ST-FLIP | 1.0052 (+123%) | 3.04 | 32.54 |
| 40 | Standard | 0.4592 | 6.04 | 33.99 |
| 40 | ST-FLIP | 0.3480 (−24%) | 6.22 | 35.44 |
| 50 | Standard | 0.3144 | 7.66 | 35.71 |
| 50 | ST-FLIP | 0.2041 (−35%) | 7.81 | 36.92 |
| 100 | Standard | 0.05135 | 15.16 | 41.24 |
| 100 | ST-FLIP | 0.04157 (−19%) | 15.61 | 43.17 |

- Jacobi time is linear in the iteration count (about 0.15 ms per iteration
  on 40³) and reaches about 37% of the step at 100 iterations.
- ST-FLIP needs at least 40 iterations to beat Standard; 50 is the best
  trade-off, 100 gives the lowest divergence.
- Repeats agree within about 1.5%. Equal target CFL did not give equal
  realized CFL (e.g. 2.3 vs. 3.2 mean at 20 iterations), so these are not
  comparisons on identical particle states.

![Post-projection divergence RMS and Jacobi GPU time vs Jacobi iterations, Standard FLIP vs ST-FLIP](../results/2026-12-04_jacobi_rtx4060/derived/jacobi_divergence_time.svg)

*Figure 2. (a) Post-projection divergence RMS (log scale) and (b) Jacobi GPU
time per step against the iteration count; mean of 3 repeats, whiskers
min–max. ST-FLIP crosses below Standard between 20 and 40 iterations; cost is
linear and the same for both. Generated by `tools/plot_report_figures.py`.*

### 5.2 Volume loss at CFL 5, before and after density correction

50,000 particles, 40³, target CFL 5, 1,800 steps (≈ 120 simulated seconds),
Jacobi 40, 3 repeats per method.
Data: `results/2026-12-04_volume_cfl5_rtx4060/` (commit `8d6b889`) and
`results/2026-12-04_volume_cfl5_density_corr_rtx4060/` (commit `859b31d`).

| Metric (mean of 3) | Standard, no corr. | Standard, corr. | ST-FLIP, no corr. | ST-FLIP, corr. |
| :-- | --: | --: | --: | --: |
| Volume loss, last 10% of steps | 73.3% | 27.5% | 74.7% | 23.6% |
| Settled-layer lower bound | ≥ 79.1% | ≥ 30.2% | ≥ 81.1% | ≥ 26.6% |
| Final density ratio $\rho/\rho_0$ | 3.56 | 1.44 | 3.68 | 1.32 |
| Mean GPU step time | 35.8 ms | 47.8 ms | 35.8 ms | 44.4 ms |
| Density-correction pass | – | 4.75 ms | – | 4.83 ms |
| Post-proj. divergence RMS | 0.045 | 2.35 | 0.040 | 2.64 |

**Cause.** Almost all of the loss happens in the six steps after the dam hits
the floor (0.17–0.35 s): the water packs to about three times rest density
into a layer about 0.03 deep instead of 0.15, and never recovers. Scratch runs
show it is not a pressure-convergence problem (1,000 Jacobi iterations,
divergence $2.5\times10^{-5}$, same loss) and not a CFL problem alone (CFL 1
reaches the same ~72%, just more slowly). The grid velocity is divergence-free
per cell, but "fluid" means "any cell with a particle", so particles can keep
packing into fewer cells without the solver seeing any divergence.

**Effect of the correction.** It removes about two-thirds of the loss, and
ST-FLIP moves from 1.5 points worse to about 4 points better than Standard.
It costs about 4.8 ms per step plus extra cost from the thicker, moving pool,
and the 40-iteration pressure solve converges much less on that pool, so
divergence is only comparable between runs with the same correction setting.

**Verdict for C4: not met** (target ≤ 5%). The per-step cap is the main
limit: half a cell gives ≈ 55%, one cell ≈ 25%; more iterations or gain
changed the loss by under 2 points. Lower CFL helps (≈ 15.5% at CFL 1,
≈ 21% at CFL 2, 300-step scratch runs). **Next fix:** add the over-density as
a source term in the pressure solve so the velocity field itself stops
compressing the fluid, rather than only moving particles back afterwards.

![Volume loss vs simulated time at CFL 5, Standard FLIP and ST-FLIP, with and without density correction](../results/2026-12-04_volume_cfl5_density_corr_rtx4060/derived/volume_loss_timeseries.svg)

*Figure 3. Particle-density volume loss against simulated time (log scale)
at CFL 5, mean of 3 repeats per curve. Almost all of the loss happens in the
floor impact (shaded, 0.17–0.35 s); the density correction removes about
two-thirds of it, and no configuration reaches the 5% target. Generated by
`tools/plot_report_figures.py`.*

### 5.3 CFL sweep and max stable CFL

Setup: 50,000 particles, 40³, Jacobi 40, density correction ON, target CFL
1, 2, 5, 8, 10, 1,800 steps, 2 repeats per method (20 runs). Data:
`results/2026-12-04_cfl_sweep_rtx4060/` (commit `999b8cc`). Full
write-up: `docs/st_flip_cfl_sweep_summary.md`.

| Target CFL | Method | Stable? | Realized mean / P95 CFL | Volume loss at 3 s | Volume loss, settled (tail) | GPU step (ms) |
| --: | :-- | :-: | --: | --: | --: | --: |
| 1 | Standard | 2/2 | 0.88 / 1.00 | 13.8% | 14.3% | 39.5 |
| 1 | ST-FLIP | 2/2 | 0.86 / 1.04 | 13.0% | 16.4% | 40.7 |
| 2 | Standard | 2/2 | 1.74 / 2.08 | 21.3% | 21.1% | 41.0 |
| 2 | ST-FLIP | 2/2 | 1.72 / 2.11 | 20.8% | 21.2% | 41.6 |
| 5 | Standard | 2/2 | 4.68 / 5.37 | 29.3% | 27.1% | 48.1 |
| 5 | ST-FLIP | 2/2 | 4.55 / 5.40 | 28.0% | 23.3% | 44.0 |
| 8 | Standard | 2/2 | 7.31 / 8.23 | 54.0% | 57.8% | 57.4 |
| 8 | ST-FLIP | 2/2 | 7.39 / 8.50 | 32.4% | 27.4% | 47.6 |
| 10 | Standard | 2/2 | 8.66 / 9.46 | 69.5% | 71.8% | 64.8 |
| 10 | ST-FLIP | 2/2 | 9.28 / 10.5 | 31.8% | 31.9% | 51.1 |

Max stable CFL: Standard **10**, ST-FLIP **10** (C3 met, stretch goal ≥ 10 met by both).
Highest CFL with volume loss ≤ 5%: none for either method.
"Stable" means the run wrote every step with finite values, max particle speed
< 10 m/s, no particle left the grid, and ≤ 0.5% of particles inside obstacles;
max stable CFL is the highest target at which every repeat, and every lower
target, is stable.

Neither method blows up, so the difference is in volume: up to CFL 5 the two
lose about the same, and above it Standard FLIP's loss doubles (58% at CFL 8,
72% at CFL 10) while ST-FLIP's stays at 27–32%. Standard's GPU step also grows
with CFL (39 → 65 ms) because P2G slows from 6.7 to 33.8 ms: P2G is a gather
whose cost grows with particles per cell, and the compressed water packs
about four times as many particles into each cell. ST-FLIP's P2G only reaches
17.8 ms. Absolute step times are inflated by low GPU clocks in benchmark mode
(see `docs/st_flip_cfl_sweep_summary.md` Section 5, and 5.6 below:
about 4.5–7× slower than the 1080p preview); ratios are comparable.

![Rate-stability curves: target CFL (and mean dt) vs volume loss at 3 s, settled volume loss, and mean GPU step time, Standard FLIP vs ST-FLIP](../results/2026-12-04_cfl_sweep_rtx4060/derived/rate_stability.svg)

*Figure 4. Rate stability across target CFL 1–10 (mean dt over the first
3 s under each tick). (a) Volume loss at t = 3 s, (b) settled volume loss,
(c) mean GPU step time. Mean of 2 repeats, whiskers show min–max; all 20 runs
stable. The two methods track each other up to CFL 5; above it Standard
FLIP's loss rises to 70–72% and its step time to 65 ms, while ST-FLIP stays at
32% and 51 ms. Step times are benchmark-mode values (low GPU clocks), so
compare them as ratios. Generated by
`python tools/plot_rate_stability.py results/2026-12-04_cfl_sweep_rtx4060`.*

### 5.4 Speedup per simulated second

Cost is GPU time per simulated second in the dam-break phase (first 3 s),
estimated as the whole-run mean GPU step divided by the mean dt in the first
3 s. (`tools/analyze_speedup.py` sums the step times inside the 3 s window
instead; at CFL ≥ 8 that window is only about 60 steps, most of them run
before the GPU clocks down, so it is noisy: 1.6×, range 0.9–4.1×, for the
first row.)

| Comparison | GPU speedup | Volume loss, settled (Std / ST) |
| :-- | --: | :-- |
| ST-FLIP CFL 10 vs Standard CFL 10 (both at max stable CFL) | **1.21×** | 71.8% / 31.9% |
| ST-FLIP CFL 8 vs Standard CFL 5 (similar volume loss) | 1.35× | 27.1% / 27.4% |
| ST-FLIP CFL 10 vs Standard CFL 2 | 2.62× | 21.1% / 31.9% |
| ST-FLIP CFL 10 vs Standard CFL 1 | 5.02× | 14.3% / 31.9% |

C5 fails: Standard FLIP is itself stable at CFL 10, so ST-FLIP can only win
through cheaper steps, about 1.2×. The ≥ 3× numbers appear only against
Standard at CFL 1–2, which is not its max stable CFL. What ST-FLIP does offer
is quality per cost: at CFL 10 it is 1.2× cheaper and keeps more than twice as
much water.

### 5.5 Slice-density error vs. a low-CFL reference

Reference: Standard FLIP at target CFL 0.25, otherwise identical to the sweep
(50k, 40³, Jacobi 40, density correction ON), 1,800 steps = 3.35 simulated
seconds, 2 repeats, 0 validation errors, 2.8% / 2.2% final volume loss.
Candidates: all 20 CFL-sweep runs. Metric: total-variation distance between
the normalized 16-slice vertical particle profiles, reference interpolated to
each candidate's simulation time, over 0–3 s. Data:
`results/2026-12-05_density_ref_rtx4060/` (commit `4c62f93`, same build as the
sweep). Write-up: `docs/st_flip_density_and_1080p_summary.md`.

| Target CFL | Standard: mean / P95 | ST-FLIP: mean / P95 |
| --: | --: | --: |
| 1 | 6.5% / 12.0% | 6.5% / 11.1% |
| 2 | 13.5% / 21.6% | 12.5% / 20.7% |
| 5 | 27.2% / 35.6% | 23.6% / 30.8% |
| 8 | 33.9% / 46.3% | 27.7% / 36.9% |
| 10 | 44.9% / 64.1% | 29.7% / 40.5% |

Noise floor (reference repeat 2 vs 1): 0.9% mean, 2.1% P95.

- **C2 fails for both methods at every CFL**, including CFL 1 (6.5%).
- **ST-FLIP is closer to the reference from CFL 2 up**, and the gap widens
  with CFL (3.6 points at CFL 5, 15.2 at CFL 10). This is the same split as
  the volume loss in 5.3: the error grows over time as the water layer
  compresses, and at CFL 10 Standard FLIP reaches 61% in the 2–3 s window
  while ST-FLIP stays near 30%.

The earlier 2.17% figure (previous solver, ST-FLIP vs Standard at CFL 5)
compared the two methods with each other, not with a converged reference, and
is superseded.

### 5.6 Frame time at 1080p

`--benchmark-preview` at a verified 1920×1080 swapchain: one simulation step
per frame at a fixed dt of 1/60 s plus surface reconstruction and drawing,
50k particles, 40³, Jacobi 40, density correction ON, 3 repeats × 3,600
frames per method (after 120 warm-up frames), GPU held at 2.49–2.5 GHz (P0).
Data: `results/2026-12-05_preview_1080p_rtx4060/`.

| Method | Mean GPU frame | P95 | Max | Host loop |
| :-- | --: | --: | --: | --: |
| Standard FLIP | 7.89 ms | 8.76 ms | 11.3 ms | 114 FPS |
| ST-FLIP | 7.90 ms | 8.83 ms | 11.1 ms | 114 FPS |

- **C1 passes for both methods** with about 2× headroom. Simulation passes
  take 7.7 ms of the frame and rendering 0.17 ms; the two methods cost the
  same.
- **Benchmark-mode step times are about 4.5–7× too high in absolute terms.**
  Benchmark mode reads particles back and computes the volume metric on the
  CPU after every step (~250 ms), so the GPU idles and runs each step from a
  low-power state. Every pass slows by a similar factor (Jacobi 7.0 vs 1.0 ms,
  density correction 5.2 vs 0.77 ms), so ratios within benchmark mode, such
  as the 1.21× speedup in 5.4, still hold, but the milliseconds in 5.1–5.4
  are not real-time costs.
- Limits: the preview uses a fixed dt, not CFL 5–10. Standard FLIP's step
  grows 1.64× from CFL 1 to CFL 10 in benchmark mode; applied to 7.9 ms that
  is roughly 13 ms, still under budget (estimate). Higher particle counts
  are in Section 5.8 (C1 holds up to 250k).

### 5.7 VRAM

The app logs its own `vkAllocateMemory` total per heap and the
`VK_EXT_memory_budget` per-process heap usage in every CSV (Section 5.8 runs).

| Particles | App VRAM (device-local) | App system RAM (host-visible) | Process VRAM (memory budget) |
| --: | --: | --: | --: |
| 50k | 75.3 MiB | 5.7 MiB | 281.6 MiB |
| 100k | 76.2 MiB | 7.2 MiB | 282.5 MiB |
| 250k | 79.1 MiB | 11.8 MiB | 287 MiB |
| 500k | 83.9 MiB | 19.4 MiB | 293.6 MiB |

- **Identical for both methods**: ST-FLIP stores its time residual in spare
  components of the existing particle struct.
- **52 B per particle**: 32 B particle (position, velocity) plus 20 B of
  per-particle P2G buffers (linked-list index, weight sums). The fixed 74 MiB
  is mostly the surface-mesh vertex buffer (65 MiB) and the 1080p depth buffer
  (8.4 MiB). The whole process uses under 0.3 GiB of the 8 GiB card even at
  500k.
- **The particle buffer is in system RAM, not VRAM.** The mapped buffers
  (particles, grid, pressure) request `HOST_VISIBLE | HOST_COHERENT` and get
  system memory on this GPU, so every pass reads them over PCIe. The
  particle passes run at or below PCIe speed (Section 5.10), so this likely
  limits P2G at high counts (Section 5.8); moving particles to device-local
  memory was not tested.

### 5.8 Particle-count sweep

`--benchmark-preview` at 1920×1080, fixed dt 1/60 s, 40³, Jacobi 40, density
correction ON, 1,800 frames after 120 warm-up frames, 3 repeats per count and
method (6 at 500k), alternating order, GPU at P0 2.5 GHz. Data:
`results/2026-12-05_particle_sweep_rtx4060/`; write-up:
`docs/st_flip_particle_sweep_summary.md`.

| Particles | Standard: mean / P95 | ST-FLIP: mean / P95 | ST / Std | P2G (Std / ST) | Advection | G2P | Grid + solve + projection |
| --: | --: | --: | --: | --: | --: | --: | --: |
| 50k | 7.79 / 8.56 ms | 7.94 / 8.70 ms | 1.02 | 1.24 / 1.29 ms | 0.71 ms | 0.34 ms | 4.6 ms |
| 100k | 9.47 / 10.47 ms | 9.55 / 10.56 ms | 1.01 | 1.90 / 2.03 ms | 1.27 ms | 0.58 ms | 4.6 ms |
| 250k | 14.34 / 16.14 ms | 14.57 / 16.28 ms | 1.02 | 4.48 / 4.60 ms | 2.72 ms | 1.23 ms | 4.3 ms |
| 500k | 24.76 / 26.94 ms | 24.58 / 26.71 ms | 0.99 | 11.36 / 10.92 ms | 4.74 ms | 2.24 ms | 4.2 ms |

- **C1 holds up to 250k particles** (P95 16.1–16.5 ms in every 250k run, so
  with almost no margin); 500k runs at about 25 ms (40 FPS). Frame time grows
  about 3.7–3.8 ms per 100k particles on a fixed 5.6–5.8 ms.
- **ST-FLIP costs the same as Standard at every count** (−1% to +2%, within
  the run-to-run spread).
- **Per-particle passes dominate above 100k** (P2G about 2.2 ms per 100k,
  advection 0.9, G2P 0.4, density correction 0.3); grid passes stay flat at
  about 4.2–4.6 ms because the grid stays 40³.
- At 500k, P2G gather varies from 4.2 to 11.7 ms between launches but is
  constant within a run, so 500k got 6 repeats; the likely cause is where the
  system-RAM particle buffer lands (not verified).
- Limits: fixed dt, so this is cost per step, not per simulated second;
  more particles per cell rather than a finer grid; no volume metric in
  preview mode.

Historical (previous solver, preview mode, fused gather): 500k particles on
32³ at 1920×1080 measured 49.7 ms mean GPU frame (19.8 FPS), with 19.2 ms
gather and 7.1 ms binning. The current binned P2G halves that frame time.

### 5.9 Vulkan validation

Every preview mode (surface, particles, method switch) ran with 0 validation
errors and 0 warnings in smoke tests on the RTX 4060. All 20 CFL-sweep runs
report `validation_errors=0, validation_warnings=0` (one loader
`general_message` each, the OBS hook duplicate-layer notice).
The two CFL 0.25 reference runs also report 0 errors and 0 warnings. The
1080p preview runs had validation off, as `--benchmark-preview` does by
default, so they are not counted. The 21 kinetic-energy runs (Section 5.11)
also report 0 errors and 0 warnings.

### 5.10 Particle throughput and memory bandwidth

Both CSV modes export `particle_throughput_Mparticles_per_s` (particles
per GPU frame time) and `effective_bandwidth_GBps`, total and per pass group.
Vulkan has no portable memory counters, so bandwidth is a model: the bytes
each dispatch must touch (every buffer element it reads or writes counted
once, particles as whole 32-byte structs, cached re-reads inside a dispatch
not counted) divided by the pass's GPU time (`tools/bandwidth_model.py`,
`stepTrafficModel()` in the app). It is a lower bound on the rate the kernels
move data, not DRAM traffic. One step at 40³ and Jacobi 40 touches 149 MB at
50k particles and 282 MB at 500k (a fixed 135 MB plus about 296 B per
particle). The particle-sweep CSVs predate the columns, so the table below is
computed from their mean pass times (`tools/summarize_throughput.py`; data in
`results/2026-12-05_particle_sweep_rtx4060/derived/particle_sweep_throughput.csv`).
Full write-up: `docs/st_flip_metrics_summary.md`.

| Particles | Throughput, Std / ST (Mparticles/s) | Effective bandwidth, Std / ST | Jacobi | G2P | P2G | Advection |
| --: | --: | --: | --: | --: | --: | --: |
| 50k | 6.42 / 6.30 | 19.6 / 19.2 GB/s | 83 GB/s | 16.3 GB/s | 7.3 GB/s | 6.3 GB/s |
| 100k | 10.56 / 10.48 | 17.7 / 17.5 GB/s | 83 GB/s | 15.0 GB/s | 7.5 GB/s | 6.0 GB/s |
| 250k | 17.43 / 17.16 | 14.8 / 14.5 GB/s | 83 GB/s | 15.0 GB/s | 6.7 GB/s | 6.3 GB/s |
| 500k | 20.19 / 20.34 | 11.6 / 11.6 GB/s | 88 GB/s | 15.4 GB/s | 4.9 GB/s | 7.0 GB/s |

(Per-pass columns are Standard; ST-FLIP is within 2.5 GB/s.)

- **Throughput rises from 6.4 to 20 Mparticles/s** with particle count,
  because about 5.7 ms of grid work per frame is fixed; the two methods are
  within 2% of each other.
- **No pass is near the 256 GB/s of VRAM.** The Jacobi solve reaches
  83–88 GB/s on buffers in system RAM, more than five times the PCIe 4.0 ×8
  link (≈ 15.8 GB/s), so the 64,000-cell grid is being served from the 32 MB
  L2 cache.
- **The particle passes run at PCIe speed.** G2P sits at about 15–16 GB/s,
  the PCIe limit, and P2G and advection run at 5–7.5 GB/s; all three read and
  write the system-RAM particle buffer. This supports moving that buffer to
  device-local memory (Section 8).
- Benchmark-mode values of these columns are about 5× lower because the GPU
  clocks down between steps (Section 5.6); use the preview numbers.

### 5.11 Kinetic-energy loss

Benchmark CSVs export the mean kinetic and potential energy per unit
mass and `kinetic_energy_loss_percent` $= (E_0 - PE - KE)/(E_0 - PE)$: the
share of the potential energy released so far that is not kinetic energy.
Setup: dam break, 50k, 40³, Jacobi 40, density correction ON, target CFL
1/2/5/8/10, 2 repeats per method, runs to about 2.2 simulated seconds;
reference Standard FLIP at CFL 0.25 (1 run, 1.98 s). All 21 runs: 0
validation errors. Data: `results/2026-12-05_energy_cfl_sweep_rtx4060/`,
`results/2026-12-05_energy_ref_rtx4060/` (commit `5336496` plus the
uncommitted metric columns). Write-up: `docs/st_flip_metrics_summary.md`.

| Target CFL | Free fall (≈ 0.11 s), Std / ST | 0.5 s, Std / ST | 1 s, Std / ST | Mechanical-energy loss at 1 s, Std / ST |
| --: | --: | --: | --: | --: |
| 0.25 (ref.) | 7.9% | 68.2% | 82.6% | 56.3% |
| 1 | 20.0% / 23.9% | 71.5% / 67.5% | 80.2% / 77.9% | 58.4% / 56.0% |
| 2 | 31.0% / 31.0% | 76.6% / 74.4% | 85.9% / 84.0% | 68.0% / 65.6% |
| 5 | 45.0% / 44.6% | 78.6% / 76.5% | 87.4% / 85.7% | 73.8% / 71.7% |
| 8 | 45.0% / 44.6% | 74.1% / 67.3% | 80.5% / 79.9% | 70.1% / 67.7% |
| 10 | 45.0% / 44.6% | 57.9% / 61.2% | 78.8% / 73.8% | 69.6% / 63.7% |

- **The water falls freely until about 0.12 s**, so loss before that is
  purely numerical. It depends on the step size, not the method: gravity is
  added before advection, so each step releases $g\Delta t^2$ of potential
  energy but adds only $\tfrac12 g^2\Delta t^2$ of kinetic energy. At
  CFL ≥ 5 the first 0.11 s is two steps, and 45% of the released energy is
  never kinetic.
- **After the impact most of the energy is gone in every run** (74–87% by
  1 s, 83% for the reference), as in a real dam break. Up to CFL 5, Standard
  FLIP loses 3–10 points more than the reference at 0.5 s (ST-FLIP −1 to 8
  points), and ST-FLIP loses 2–4
  points less kinetic energy and 2.1–2.4 points less mechanical energy than
  Standard at the same CFL, in both repeats.
- **At CFL 8–10 the metric is confounded by volume loss**: the compressed
  water sinks into a thinner layer and releases extra potential energy (peak
  kinetic energy 55–62% of $E_0$ vs 39% for the reference), so the loss reads
  lower than the reference. This is not less damping.
- There is no proposal target. Grid damping with FLIP 0.98 adds at most
  about 5 points by 1 s at CFL ≤ 5; first-order force integration at large
  steps is the bigger numerical loss.

---

## 6. Results summary

| # | Criterion | Target | Standard FLIP | ST-FLIP | Status |
| :-: | :-- | :-- | :-- | :-- | :-: |
| C1 | Frame time @1080p | ≤ 16.6 ms | 7.89 ms mean, 8.76 ms P95 (50k, 40³); 16.14 ms P95 at 250k; 26.9 ms at 500k | 7.90 ms mean, 8.83 ms P95 (50k); 16.28 ms P95 at 250k; 26.7 ms at 500k | **Pass up to 250k** (fixed dt 1/60) |
| C2 | Slice-density error vs. low-CFL ref | ≤ 5% | 6.5% (CFL 1) … 27.2% (CFL 5) … 44.9% (CFL 10) | 6.5% (CFL 1) … 23.6% (CFL 5) … 29.7% (CFL 10) | **Fail** (ST-FLIP closer at CFL ≥ 2) |
| C3 | Max stable CFL | ≥ 5 | 10 | 10 | **Pass** (stretch ≥ 10 met by both) |
| C4 | Volume loss, CFL 5 | ≤ 5% | 73.3% → 27.5% with correction | 74.7% → 23.6% with correction | **Fail** |
| C5 | Speedup per simulated second | ≥ 3× | (baseline, CFL 10) | 1.21× (CFL 10) | **Fail** |
| C6 | Validation errors | 0 | 0 (smoke tests, 10 CFL-sweep, 2 density-reference, 11 energy runs) | 0 (smoke tests, 10 CFL-sweep, 10 energy runs) | **Pass** |
| C7 | VRAM | – (metric only) | 75 MiB app / 282 MiB process (50k); 84 / 294 MiB (500k) | same as Standard | **Measured** |
| – | Jacobi ablation | – | div 0.45 → 0.051 (20 → 100 it.) | div 1.01 → 0.042; 19–35% below Standard at ≥ 40 it. | **Done** |
| – | CFL ablation | – | stable to 10; loss 14% → 72% (CFL 1 → 10) | stable to 10; loss 16% → 32% (CFL 1 → 10) | **Done** |
| – | Particle-count ablation | – | 7.8 → 24.8 ms (50k → 500k), +3.8 ms per 100k | 7.9 → 24.6 ms, +3.7 ms per 100k | **Done** (same cost) |
| – | Particle throughput (1080p) | – (metric only) | 6.4 → 20.2 Mparticles/s (50k → 500k) | 6.3 → 20.3 Mparticles/s | **Measured** |
| – | Effective memory bandwidth (model) | – (metric only) | 19.6 → 11.6 GB/s (50k → 500k); Jacobi 83–88, particle passes 5–16 | same within 2.5 GB/s | **Measured** |
| – | Kinetic-energy loss at 0.5 s (dam break) | – (metric only) | 71.5 / 76.6 / 78.6% (CFL 1 / 2 / 5); ref. CFL 0.25: 68.2% | 67.5 / 74.4 / 76.5% | **Measured** (CFL 8–10 confounded by volume loss) |

---

## 7. Discussion

- **Divergence.** ST-FLIP's phase-dependent coefficients give a real,
  repeatable divergence reduction once the pressure solve has enough
  iterations (≥ 40). Single-run ablations on the previous solver suggest the
  phase term drives most of it (ST without phase 0.536 vs. full regularized
  0.156); these need repeats.
- **Divergence is not volume.** The volume study shows that a divergence-free
  grid velocity does not stop volume loss in FLIP: the loss is set by how
  densely particles pack, not by how well the pressure converges. ST-FLIP's
  lower divergence did not translate into lower volume loss without the
  correction; with it, ST-FLIP is about 4 points better.
- **Cost.** ST-FLIP costs 3–5% more GPU time per step at 40–100 Jacobi
  iterations in benchmark mode; in the 1080p preview the two cost the same
  (7.9 ms per frame), well inside the 16.6 ms budget at 50k particles, and
  stay within 2% of each other up to 500k particles (Section 5.8).
- **Stable step and speedup.** ST-FLIP does not allow a larger stable step:
  both methods are stable up to CFL 10 (Section 5.3). Its speedup per
  simulated second therefore comes only from cheaper steps, 1.21× at CFL 10
  against Standard at CFL 10, so C5 (≥ 3×) is not met (Section 5.4). The
  larger gain is quality at the same cost: at CFL 10 ST-FLIP keeps more than
  twice as much water (31.9% vs 71.8% settled loss).

### 7.1 Limitations

- Realized CFL differs between methods at the same target, so comparisons are
  not on identical particle states.
- Ablation probes (Section 3) ran once each on the previous solver.
- The volume metric under-reports large losses; it is accurate near the 5%
  threshold.
- The CPU baseline (`cg_cpu_flip_benchmark`) still uses the old 95% blend and
  forward-Euler advection, so it is not compared with the current GPU solver.
- The water is an opaque lit mesh; refraction and a skybox are not implemented.
- All results are from one GPU, an RTX 4060 Laptop GPU. The proposal's
  baseline target, the RTX 3060, was not tested, so frame times and particle
  limits on that card are not measured.

---

## 8. Future work

1. **Density source term in the pressure solve** (next fix for C4): make the
   projected velocity push over-dense regions apart instead of only
   correcting positions afterwards.
2. Reduce the slice-density error (C2): it follows the volume loss, so the
   density source term in item 1 is also the main lever here.
3. Move the particle buffer (and the other mapped simulation buffers) from
   system RAM to device-local memory; P2G dominates above 100k particles and
   currently reads particles over PCIe.
4. 1080p frame time at CFL 5–10 (the preview steps at a fixed dt), volume loss
   at higher particle counts, and repeated ablation runs.
5. A faster pressure solver (e.g. multigrid-preconditioned CG) to replace
   Jacobi on finer grids.

---

## 9. Team contributions

| Member | Role | Main contributions |
| :-- | :-- | :-- |
| Napas Ruttanapunyagorn | Pressure Solver & Evaluation/Experiment Lead | Pressure solver (divergence, Jacobi, projection, extrapolation), CPU reference tests, benchmark harness and experiment layout, volume metric, density correction, validation counter, Jacobi and volume studies |
| Pumwaree Pipithsuksunt | ST-FLIP Compute & Particle Transfers | Shared particle and grid structs (`common.glsl`), first P2G, G2P and advection compute shaders, spatiotemporal jittered sampling in the time dimension for P2G, frame counter for per-frame hashing |
| Siripudsorn Raksutakan | Vulkan Architecture & Dynamic Pipeline | Vulkan instance, device and compute setup with the smoke test, particle preview window and point rendering, first GPU advection check, integration of the GPU FLIP compute passes (grid clear, normalize, P2G, G2P, advection) with the renderer |

---

## References

[1] B. Braun, R. Winchenbach, J. Bender and N. Thuerey. 2026. Spatiotemporal
FLIP for Fast Free-Surface and Two-Phase Simulation With Very Large Time
Steps. *ACM Transactions on Graphics* 45, 4, Article 76 (July 2026).
<https://doi.org/10.1145/3811289>

---

## Appendix A. Reproducing the results

```powershell
# Jacobi study
python tools/run_gpu_pair.py --particles 50000 --steps 600 --target-cfl 5 --grid 40 --jacobi <20|40|50|100> --repeats 3 --tag jacobi<N>
# Volume study (density correction on by default from 859b31d; CG_DENSITY_CORRECTION=0 turns it off)
python tools/run_gpu_pair.py --experiment volume_cfl5_rtx4060 --tag vol_cfl5 --target-cfl 5 --steps 1800 --grid 40 --jacobi 40 --repeats 3
python tools/summarize_volume.py results/2026-12-04_volume_cfl5_rtx4060 --sample-every 100
# Figures 2 and 3 (Jacobi and volume plots, from the raw CSVs)
python tools/plot_report_figures.py
# CFL sweep
python tools/run_gpu_pair.py --experiment cfl_sweep_rtx4060 --tag cfl_sweep --target-cfl 1 2 5 8 10 --steps 1800 --grid 40 --jacobi 40 --particles 50000 --repeats 2 --keep-going
python tools/analyze_cfl_sweep.py results/2026-12-04_cfl_sweep_rtx4060
python tools/plot_rate_stability.py results/2026-12-04_cfl_sweep_rtx4060
# Density error vs a CFL 0.25 reference
python tools/run_gpu_pair.py --experiment density_ref_rtx4060 --tag ref --methods standard --target-cfl 0.25 --steps 1800 --grid 40 --jacobi 40 --repeats 2
python tools/compare_density_to_reference.py --reference results/2026-12-05_density_ref_rtx4060/raw/gpu_ref_r1_standard.csv --reference results/2026-12-05_density_ref_rtx4060/raw/gpu_ref_r2_standard.csv results/2026-12-04_cfl_sweep_rtx4060 --out results/2026-12-05_density_ref_rtx4060/derived
python tools/density_error_by_phase.py results/2026-12-05_density_ref_rtx4060/derived
# 1080p preview frame time (3 repeats per method, alternating)
build/Release/cg_particle_preview.exe --benchmark-preview 50000 3600 <csv> 40 <standard|st-flip> surface
python tools/summarize_preview.py results/2026-12-05_preview_1080p_rtx4060
# Particle-count sweep and VRAM (3 repeats, 6 at 500k; files preview_1080p_n<count>_r<repeat>_<method>.csv)
build/Release/cg_particle_preview.exe --benchmark-preview <50000|100000|250000|500000> 1800 <csv> 40 <standard|st-flip> surface
python tools/summarize_particle_sweep.py results/2026-12-05_particle_sweep_rtx4060
# Particle throughput and effective memory bandwidth (from the particle sweep)
python tools/summarize_throughput.py results/2026-12-05_particle_sweep_rtx4060
# Kinetic-energy loss (CFL sweep to ~2.2 s, plus a CFL 0.25 reference)
python tools/run_gpu_pair.py --experiment energy_cfl_sweep_rtx4060 --tag energy --target-cfl 1 2 5 8 10 --steps 420 220 120 120 120 --grid 40 --jacobi 40 --particles 50000 --repeats 2 --keep-going
python tools/run_gpu_pair.py --experiment energy_ref_rtx4060 --tag energy_ref --methods standard --target-cfl 0.25 --steps 1400 --grid 40 --jacobi 40 --particles 50000 --repeats 1
python tools/summarize_energy.py results/2026-12-05_energy_cfl_sweep_rtx4060 --reference results/2026-12-05_energy_ref_rtx4060/raw/gpu_energy_ref_r1_standard.csv
```

Detailed write-ups: `docs/st_flip_jacobi_experiment_summary.md`,
`docs/st_flip_volume_experiment_summary.md`, `docs/st_flip_cfl_sweep_summary.md`,
`docs/st_flip_density_and_1080p_summary.md`, `docs/st_flip_particle_sweep_summary.md`,
`docs/st_flip_metrics_summary.md`, `docs/st_flip_experimental_log.md`,
`docs/implementation_status.md`, `docs/pressure_solver.md`.
