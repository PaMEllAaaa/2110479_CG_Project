# ST-FLIP Experimental Log

**Document type:** Preliminary Experimental Results  
**Project:** ST-FLIP Fluid Simulation  
**Status:** Working prototype. Jacobi iteration study (Section 9) and CFL sweep (Section 9.5) run on the RTX 4060 with the current solver. Density-profile error against a CFL 0.25 reference (Section 9.6) and 1080p preview frame time (Section 9.7) measured on 2026-12-05.  
**Last updated:** 2026-12-05  

---

## 1. Overview

This document records the current implementation status and experimental results of the ST-FLIP fluid simulation project. The primary objective is to investigate whether temporal and phase-aware modifications to the FLIP pipeline can improve fluid simulation behavior—particularly pressure projection quality—while keeping computational overhead manageable.

The current implementation is a paper-inspired prototype. The results presented here should not be interpreted as a validated reproduction of a published method or as proof of physical accuracy.

## 2. Implementation Overview

The simulation uses a GPU-based particle-grid pipeline:

1. Grid clearing
2. Particle binning
3. Cell-centric Particle-to-Grid (P2G) gather
4. Grid normalization
5. Divergence computation
6. Pressure initialization
7. Iterative Jacobi pressure solve
8. Velocity projection
9. Velocity extrapolation, two layers from the fluid into the air (added 2026-12-04, commit `f08873a`)
10. Grid-to-Particle (G2P) transfer with a FLIP/PIC blend of $0.98$ (previously $0.95$)
11. Particle advection through the projected grid velocity with third-order Runge–Kutta (Ralston), sub-stepped so each sub-step has local CFL $\le 1$ (previously forward Euler with the particle's own velocity)

Steps 9–11 describe the current GPU solver. Sections 3–6 were measured before these changes, on a $24^3$ grid, and are kept as history; Section 9 uses the current solver on a $40^3$ grid. The standalone CPU benchmark (`cg_cpu_flip_benchmark`) was not updated and still uses a $0.95$ blend without extrapolation or RK3 advection.

The ST-FLIP implementation introduces several modifications to the standard pipeline:

* **Temporal residual carryover:** Carries temporal information between simulation steps.
* **Deterministic temporal jitter:** Introduces deterministic temporal variation in particle-grid transfer.
* **One-sided temporal P2G weights:** Modifies temporal weighting during particle-to-grid transfer.
* **Normalized spatial transfer weights:** Uses normalized poly6 spatial weights in P2G and G2P.
* **Phase-field estimation:** Derives a phase field from normalized P2G mass.
* **Phase-dependent pressure coefficients:** Uses the phase field to modify pressure-solver face coefficients.

The existing particle-occupancy classification is retained for distinguishing fluid, air, and solid cells. The phase field modifies pressure coefficients rather than replacing the fluid/air classification.

### 2.1 Phase-field normalization

The current implementation normalizes accumulated grid mass using a reference mass:

$$
m_{\mathrm{normalized}} = \frac{m_{\mathrm{grid}}}{\max(0.5m_{\mathrm{reference}}, \epsilon)}
$$

The phase field is then calculated as:

$$
\phi = \min\left(\sqrt{\max(m_{\mathrm{normalized}}, 0)}, 1\right)
$$

Therefore:

$$
0 \leq \phi \leq 1
$$

### 2.2 Pressure face coefficient

The phase-dependent pressure coefficient is:

$$
c_f = \frac{1}{\max\left(\frac{\phi_i + \phi_j}{2}, 0.5\right)}
$$

When the phase-dependent method is disabled, the coefficient is set to $1$. Given the phase-field range, the coefficient is bounded by:

$$
1 \leq c_f \leq 2
$$

The pressure Jacobi solver and velocity projection have been reviewed for consistency in their use of these face coefficients, pressure-gradient signs, and fluid/air/solid neighbor handling. This review establishes implementation-level consistency, not numerical convergence or physical correctness.

## 3. Primary Experimental Environment (Baseline & Ablation)

*Historical (previous solver).* The initial baseline and ablation GPU experiments were conducted under the following configuration, before velocity extrapolation, RK3 advection and the $0.98$ blend were added:

| Parameter | Value |
| --- | --- |
| **GPU** | NVIDIA RTX 4060 Laptop GPU |
| **Particle count** | $50,000$ |
| **Grid resolution** | $24 \times 24 \times 24$ |
| **Pressure iterations** | $40$ |
| **Scene** | 3D Dam Break with Cube and Cone |
| **Target CFL** | $5$ |
| **Baseline repetitions** | $3$ |
| **Baseline steps per run** | $100$ |

The baseline comparison and the ablation probes use the same general simulation scale. Individual experiment metadata should still be checked before making direct comparisons.

## 4. Baseline Comparison: Standard FLIP vs. ST-FLIP

The baseline experiment compares Standard FLIP against the full ST-FLIP configuration. Each method was evaluated over three runs, with $100$ simulation steps per run.

### 4.1 Performance and numerical results

| Metric | Standard FLIP | ST-FLIP |
| --- | ---: | ---: |
| GPU frame time | $17.09\text{ ms}$ | $19.03\text{ ms}$ |
| Host wall time | $89.15\text{ ms}$ | $95.47\text{ ms}$ |
| P2G gather time | $11.22\text{ ms}$ | $12.87\text{ ms}$ |
| Jacobi solver time | $0.799\text{ ms}$ | $0.860\text{ ms}$ |
| Pre-projection divergence RMS | $15.790$ | $14.415$ |
| Post-projection divergence RMS | $0.3431$ | $0.2466$ |
| Divergence reduction | $97.84\%$ | $98.26\%$ |
| Mean CFL | $3.047$ | $3.185$ |
| Volume-loss estimate | $60.24\%$ | $57.33\%$ |

### 4.2 Observations

Compared with Standard FLIP, the measured ST-FLIP results show:

* Approximately **$11.36\%$ higher GPU frame time**.
* Approximately **$14.61\%$ higher P2G gather time**.
* Approximately **$28.12\%$ lower post-projection divergence RMS**.
* Approximately **$8.72\%$ lower pre-projection divergence RMS**.
* A slightly higher divergence reduction percentage.

The post-projection divergence results were consistent across the three repetitions:

| Run | Standard FLIP | ST-FLIP |
| --- | ---: | ---: |
| 1 | $0.3461$ | $0.2461$ |
| 2 | $0.3368$ | $0.2468$ |
| 3 | $0.3463$ | $0.2470$ |

This indicates repeatable behavior under the tested configuration, although three repetitions are not sufficient to establish broad statistical significance.

### 4.3 Volume metric limitation

The reported volume-loss metric is based on an `occupied-cell-density-estimate`. It should not be interpreted as a direct measurement of physical mass conservation or exact fluid volume conservation.

The initial grid-volume estimate also differs from the analytic initial fluid volume:

* **Initial grid estimate:** $0.117932299$
* **Analytic initial volume:** $0.126502$

The difference is approximately $6.77\%$. Consequently, the volume-loss metric requires further investigation before it can be used to claim improved physical volume conservation.

*Update (2026-12-04, commit `5e8634b`):* the benchmark now also records a particle-density volume metric (`fluid_volume`, `fluid_volume_loss_percent`, `fluid_density_ratio`). It splats particles onto an $80^3$ sample grid with a poly6 kernel ($R = 0.04$), divides by the rest density, and counts samples at or above half rest density. Commit `8d6b889` fixed the container walls (the simulation keeps particles out of its outermost grid cells) and added a settled-layer upper bound on volume (`column_volume`), whose loss is a lower bound on the true loss. A CPU test reads the dam block within $1.5\%$ of its analytic volume and recovers known losses up to $20\%$ within $3$ points; larger losses are under-reported. The old column is renamed `occupied_cell_volume_loss_percent`. The CSVs in Sections 4–9 were written before this change and only contain the occupied-cell proxy; Section 9.4 uses the new metric.

## 5. ST-FLIP Ablation Study

Several single-run experiments were conducted to investigate the contribution of individual ST-FLIP components. Each probe used $50,000$ particles, a $24^3$ grid, target CFL $5$, and $40$ Jacobi iterations.

### 5.1 Results

| Configuration | Post-projection Divergence RMS | GPU Frame Time |
| --- | ---: | ---: |
| Temporal-only | $0.4128$ | $18.68\text{ ms}$ |
| ST without Phase | $0.5362$ | $17.51\text{ ms}$ |
| Linear-space Phase | $0.1259$ | $20.78\text{ ms}$ |
| Full Regularized | $0.1563$ | $18.81\text{ ms}$ |
| Full Occupancy Mask | $0.2434$ | $19.39\text{ ms}$ |

### 5.2 Observations

* **Temporal-only:** Produces a post-projection divergence RMS of $0.4128$. This result is lower than the ST-without-Phase probe ($0.5362$) but higher than the phase-based variants.
* **ST without Phase:** Produces the highest post-projection divergence RMS among the tested probes ($0.5362$), providing a useful reference for isolating the contribution of phase-dependent pressure coefficients.
* **Linear-space Phase:** Achieves the lowest post-projection divergence RMS ($0.1259$), but incurs the highest GPU frame time ($20.78\text{ ms}$). Compared with Full Regularized, it reduces measured divergence by approximately $19.5\%$, at the cost of approximately $10.5\%$ higher GPU frame time.
* **Full Regularized:** Achieves a post-projection divergence RMS of $0.1563$—an approximately $70.9\%$ reduction compared with ST without Phase. This supports further investigation of phase-dependent pressure coefficients, though it does not independently prove physical correctness.
* **Full Occupancy Mask:** Yields a post-projection divergence RMS of $0.2434$ (approximately $55.7\%$ higher than Full Regularized). However, initial grid-volume metadata differs between these probes, so the difference cannot yet be attributed exclusively to the occupancy-mask change.

### 5.3 Important experimental limitation

All five ablation probes are single-run experiments. Their results should be treated as directional evidence rather than statistically established comparisons. Additional repeated experiments under identical initial conditions and configurations are required before drawing stronger conclusions.

## 6. Density Profile Analysis

*Historical (previous solver, $24^3$ grid).* Three density-profile error datasets were computed for the ST-FLIP runs (`gpu_cfl5_final_r1` through `r3`), containing $100$ samples each ($300$ samples total). Each value is the total-variation difference between the 16-slice vertical particle profile of an ST-FLIP run and the Standard FLIP run of the same repeat, interpolated to the same simulation time:

| Statistic | Density Profile Error |
| --- | ---: |
| Mean | $2.169\%$ |
| Median | Approximately $1.70\%$ |
| 95th percentile | Approximately $5.57\%$ |
| Maximum | Approximately $7.91\%$ |

Standard FLIP was the reference here, so these numbers measure how far ST-FLIP is from Standard FLIP at the same target CFL of $5$, not how accurate either method is. Both methods ran at CFL $5$, so neither is a converged reference. The proposal's density criterion needs a low-CFL Standard FLIP reference (for example target CFL $0.25$) that both methods are compared against; `tools/compare_density_to_reference.py` does that comparison; the result is in Section 9.6 and supersedes the $2.17\%$ above.

## 7. Current Findings

Based on the baseline, ablation, and density-profile experiments, the following preliminary findings can be stated:

1. The ST-FLIP implementation is operational and demonstrates repeatable divergence reduction over Standard FLIP at $40$ Jacobi iterations.
2. ST-FLIP introduces measurable computational overhead, particularly in the P2G gather stage.
3. The ablation probes indicate that phase-dependent pressure modification has a substantial effect on post-projection divergence, with Linear-space Phase yielding the lowest divergence at higher frame cost.
4. The occupied-cell volume metric used in Sections 4–9.3 is not sufficient to establish physical volume or mass conservation. The particle-density metric (Section 4.3) is used in Section 9.4.

## 8. Limitations

The current experimental evaluation has several limitations:

* Ablation probes have only one repetition each.
* Density-profile error compares ST-FLIP with Standard FLIP at the same CFL; there is no low-CFL reference yet.
* The volume-loss metric is an occupied-cell-density estimate rather than a direct physical conservation measurement.
* The effect of occupancy-mask changes is confounded by differences in initial grid-volume metadata.
* Different realized CFL trajectories across runs prevent strictly isolated solver comparisons on identical particle states.

## 9. Completed Experiment: Jacobi Iteration Study

To determine whether the observed divergence improvements are sensitive to pressure-solver iteration count, a controlled Jacobi iteration study was conducted comparing Standard FLIP and ST-FLIP across four iteration levels ($20, 40, 50,$ and $100$).

### 9.1 Study Setup

* **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (device verified from each CSV's `# device=` line).
* **Configuration:** $50,000$ particles, $40 \times 40 \times 40$ grid ($\approx 6.6$ particles per initial fluid cell), Target CFL $5$, $600$ simulation steps per run.
* **Solver:** two-layer velocity extrapolation into air after projection, RK3 (Ralston) advection through the grid velocity with local CFL $\le 1$, FLIP/PIC blend $0.98$. Earlier sections (4–8) used the previous solver (forward-Euler particle advection, blend $0.95$, $24^3$ grid) and are not directly comparable.
* **Protocol:** $3$ repeats per configuration ($24$ runs total), alternating execution order between Standard FLIP and ST-FLIP.

This study replaces an earlier run of the same sweep that had executed on Intel UHD Graphics. Full details are in `docs/st_flip_jacobi_experiment_summary.md`.

### 9.2 Results (Mean across 3 Repeats × 600 Steps)

| Jacobi Iterations | Method | Post-Projection Divergence RMS | Jacobi GPU Time (ms) | P2G Gather Time (ms) | GPU Frame Time (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **20** | Standard FLIP | **$0.4499$** | **$2.826$** | $14.625$ | $35.262$ |
| | ST-FLIP | $1.0052$ *(+123.4%)* | $3.036$ | $10.202$ | **$32.536$** |
| **40** | Standard FLIP | $0.4592$ | **$6.044$** | $8.968$ | **$33.986$** |
| | ST-FLIP | **$0.3480$** *(-24.2%)* | $6.223$ | $9.753$ | $35.435$ |
| **50** | Standard FLIP | $0.3144$ | **$7.660$** | $8.799$ | **$35.708$** |
| | ST-FLIP | **$0.2041$** *(-35.1%)* | $7.814$ | $9.670$ | $36.915$ |
| **100** | Standard FLIP | $0.05135$ | **$15.157$** | $7.420$ | **$41.238$** |
| | ST-FLIP | **$0.04157$** *(-19.0%)* | $15.607$ | $8.195$ | $43.168$ |

### 9.3 Key Takeaways & Caveats

1. **Iteration Threshold Sensitivity:** ST-FLIP outperforms Standard FLIP in post-projection divergence at **$40$ ($-24.2\%$), $50$ ($-35.1\%$), and $100$ ($-19.0\%$) iterations**, reaching a minimum of $0.04157$ at $100$ iterations. At **$20$ iterations**, ST-FLIP degrades substantially ($+123.4\%$), so ST-FLIP needs at least $40$ pressure iterations to be effective.
2. **Linear Jacobi Cost:** Jacobi GPU time scales linearly with iteration count ($\approx 5.1\times\text{--}5.4\times$ from $20$ to $100$ iterations, about $0.15\text{ ms}$ per iteration on $40^3$). On this grid Jacobi is a large share of the frame ($\approx 37\%$ at $100$ iterations), so frame time rises at high iteration counts, while P2G gather still varies with the particle distribution.
3. **Realized CFL Divergence:** Despite a fixed Target CFL of $5$, realized mean CFL varied (e.g., at $20$ iterations Standard FLIP averaged $\approx 2.3$ vs. ST-FLIP $\approx 3.2$; at $100$ iterations $\approx 3.0$ vs. $\approx 2.8$). The lower realized CFL also explains why Standard FLIP's divergence at $20$ iterations is slightly below its value at $40$.
4. **Volume:** Grid-velocity RK advection lowered divergence but let particles bunch together, giving a thinner settled fluid layer than the earlier forward-Euler advection. The final occupied-cell volume-loss estimate was $\approx 58\text{--}81\%$, decreasing with more iterations.
5. **Recommended Operating Points:** **$50$ iterations** gives the largest ST-FLIP advantage and a good trade-off ($0.2041$ divergence at $7.81\text{ ms}$ Jacobi time); **$100$ iterations** is recommended when minimum divergence ($0.04157$) is prioritized.


### 9.4 Volume Loss at CFL 5 (particle-density metric)

$50{,}000$ particles, $40^3$ grid, target CFL $5$, $1{,}800$ steps, $40$ Jacobi iterations, $3$ alternating repeats per method on the RTX 4060 (commit `8d6b889`, `results/2026-12-04_volume_cfl5_rtx4060/`). Full write-up: `docs/st_flip_volume_experiment_summary.md`.

| Metric (mean of 3 repeats) | Standard FLIP | ST-FLIP |
| :--- | ---: | ---: |
| Final volume loss, particle-density metric | $73.24\%$ | $74.72\%$ |
| Final loss, settled-layer lower bound | $\ge 79.13\%$ | $\ge 81.16\%$ |
| Max loss over the run | $73.92\%$ | $74.77\%$ |
| First time loss $> 5\%$ | $0.173\text{ s}$ | $0.172\text{ s}$ |
| Realized mean CFL | $3.02$ | $3.34$ |

Both methods fail the $\le 5\%$ criterion. The water packs to about three times rest density in the six steps after it hits the floor and ends in a layer about $0.03$ deep instead of $0.15$. ST-FLIP ends $1.5$–$2$ points worse than Standard, consistently across repeats. Single scratch runs show the same end state with a pressure solve converged to divergence $2.5 \times 10^{-5}$ ($1{,}000$ Jacobi iterations) and at CFL $1$, so the cause is not pressure convergence or CFL alone; a density (volume) correction is the likely remedy.

**With density correction (commit `859b31d`, `results/2026-12-04_volume_cfl5_density_corr_rtx4060/`).** A position-only correction (solve $-\nabla^2 q = \max(\rho/\rho_0 - 1, 0)$, move particles by $-\nabla q$, capped at one cell per step), same setup:

| Metric (mean of 3 repeats) | Standard FLIP | ST-FLIP |
| :--- | ---: | ---: |
| Loss, mean of last 10% of steps (before → after) | $73.3\% \to 27.5\%$ | $74.7\% \to 23.6\%$ |
| Settled-layer bound, last 10% | $\ge 79.1\% \to \ge 30.2\%$ | $\ge 81.1\% \to \ge 26.6\%$ |
| Mean GPU frame time | $35.8 \to 47.8\text{ ms}$ | $35.8 \to 44.4\text{ ms}$ |
| Mean post-projection divergence RMS | $0.045 \to 2.35$ | $0.040 \to 2.64$ |

The correction removes about two-thirds of the loss, and ST-FLIP now ends about $4$ points better than Standard, but both still fail $\le 5\%$. It costs $\approx 4.8\text{ ms}$ per step, and the thicker, moving pool makes the 40-iteration pressure solve converge much less, so divergence numbers are only comparable at the same correction setting.

### 9.5 CFL Sweep, Max Stable CFL and Speedup

$50{,}000$ particles, $40^3$ grid, $40$ Jacobi iterations, density correction on, target CFL $1, 2, 5, 8, 10$, $1{,}800$ steps, $2$ alternating repeats per method on the RTX 4060 ($20$ runs; `results/2026-12-04_cfl_sweep_rtx4060/`, commit `999b8cc`). Full write-up: `docs/st_flip_cfl_sweep_summary.md`.

| Target CFL | Settled volume loss, Standard | Settled volume loss, ST-FLIP | GPU step, Standard | GPU step, ST-FLIP |
| ---: | ---: | ---: | ---: | ---: |
| $1$ | $14.3\%$ | $16.4\%$ | $39.5\text{ ms}$ | $40.7\text{ ms}$ |
| $2$ | $21.1\%$ | $21.2\%$ | $41.0\text{ ms}$ | $41.6\text{ ms}$ |
| $5$ | $27.1\%$ | $23.3\%$ | $48.1\text{ ms}$ | $44.0\text{ ms}$ |
| $8$ | $57.8\%$ | $27.4\%$ | $57.4\text{ ms}$ | $47.6\text{ ms}$ |
| $10$ | $71.8\%$ | $31.9\%$ | $64.8\text{ ms}$ | $51.1\text{ ms}$ |

* **Max stable target CFL is $10$ for both methods** (all repeats stable at every CFL), so C3 and its $\ge 10$ stretch goal are met. No CFL keeps volume loss $\le 5\%$.
* Above CFL $5$ Standard FLIP's volume loss roughly doubles while ST-FLIP's stays at $27$–$32\%$. Standard's step also slows because P2G (a gather) grows from $6.7$ to $33.8\text{ ms}$ as the compressed water packs more particles per cell.
* **Speedup per simulated second** (GPU time, steady-state estimate): ST-FLIP CFL $10$ vs Standard CFL $10$ is $1.21\times$, so C5 ($\ge 3\times$) fails; $1.35\times$ against Standard CFL $5$ at similar volume loss, and $2.6\times$ / $5.0\times$ against Standard CFL $2$ / $1$.
* All $20$ runs report $0$ validation errors and $0$ warnings.
* Absolute step times are measured at reduced GPU clocks (the first few dozen steps of each run are about $5\times$ faster across every pass); method ratios are comparable, absolute milliseconds overstate real-time cost.

### 9.6 Slice-Density Error vs. a CFL 0.25 Reference

Reference: Standard FLIP at target CFL $0.25$, $50{,}000$ particles, $40^3$ grid, $40$ Jacobi iterations, density correction on, $1{,}800$ steps ($3.35$ simulated seconds), $2$ repeats (`results/2026-12-05_density_ref_rtx4060/`, commit `4c62f93`, same build as the sweep). Candidates: all $20$ runs of Section 9.5. Metric: total-variation distance between the normalized $16$-slice vertical particle profiles, reference interpolated in time, over $0$–$3\text{ s}$. Full write-up: `docs/st_flip_density_and_1080p_summary.md`.

| Target CFL | Standard: mean / P95 error | ST-FLIP: mean / P95 error |
| ---: | ---: | ---: |
| $1$ | $6.5\%$ / $12.0\%$ | $6.5\%$ / $11.1\%$ |
| $2$ | $13.5\%$ / $21.6\%$ | $12.5\%$ / $20.7\%$ |
| $5$ | $27.2\%$ / $35.6\%$ | $23.6\%$ / $30.8\%$ |
| $8$ | $33.9\%$ / $46.3\%$ | $27.7\%$ / $36.9\%$ |
| $10$ | $44.9\%$ / $64.1\%$ | $29.7\%$ / $40.5\%$ |

* Noise floor (reference repeat $2$ vs $1$): $0.9\%$ mean, $2.1\%$ P95. The reference loses $2.8\%$ / $2.2\%$ volume by the end of its $3.35\text{ s}$ and reports $0$ validation errors.
* **C2 ($\le 5\%$) fails for both methods at every CFL**; only the first $0.5$–$1\text{ s}$ at CFL $1$ stays under $5\%$.
* **ST-FLIP is closer to the reference from CFL $2$ up**, by $3.6$ points at CFL $5$ and $15.2$ at CFL $10$. The error grows over time with the compression of the water layer (by-phase table: `derived/density_vs_reference_by_phase.csv`); Standard FLIP at CFL $10$ reaches $61\%$ in the $2$–$3\text{ s}$ window, ST-FLIP about $30\%$.

### 9.7 Frame Time at 1920×1080 (Preview Mode)

`--benchmark-preview`, verified $1920\times1080$ swapchain, one simulation step per frame at fixed $\Delta t = 1/60\text{ s}$ plus surface reconstruction and drawing, $50{,}000$ particles, $40^3$, $40$ Jacobi iterations, density correction on, $3$ repeats $\times$ $3{,}600$ frames per method after $120$ warm-up frames, GPU at $2.49$–$2.5\text{ GHz}$ (P0) throughout (`results/2026-12-05_preview_1080p_rtx4060/`).

| Method | Mean GPU frame | P95 | Max | Host loop |
| :-- | ---: | ---: | ---: | ---: |
| Standard FLIP | $7.89\text{ ms}$ | $8.76\text{ ms}$ | $11.3\text{ ms}$ | $114\text{ FPS}$ |
| ST-FLIP | $7.90\text{ ms}$ | $8.83\text{ ms}$ | $11.1\text{ ms}$ | $114\text{ FPS}$ |

* **C1 ($\le 16.6\text{ ms}$) passes for both methods** at $50$k particles on $40^3$, with about $2\times$ headroom; the two methods cost the same.
* **Benchmark-mode milliseconds (Sections 9.2–9.5) are about $4.5$–$7\times$ higher than preview.** Benchmark mode spends about $250\text{ ms}$ on the CPU per step (readback and volume metric), so the GPU idles and starts each step from a low-power state; every pass slows by a similar factor (Jacobi $7.0$ vs $1.0\text{ ms}$, density correction $5.2$ vs $0.77\text{ ms}$). Ratios measured within benchmark mode remain comparable.
* Limits: fixed $\Delta t$ rather than CFL $5$–$10$ (Standard's benchmark step grows $1.64\times$ from CFL $1$ to $10$, which would give roughly $13\text{ ms}$, an estimate); $50$k particles only; preview runs have validation off.

### 9.8 Particle-Count Sweep and GPU Memory (Ablation 3)

`--benchmark-preview` at a verified $1920\times1080$ swapchain, fixed $\Delta t = 1/60\text{ s}$, $40^3$ grid, $40$ Jacobi iterations, density correction on, $1{,}800$ frames after $120$ warm-up frames, $3$ repeats per count and method ($6$ at $500$k), alternating method order, GPU at P0 $2.5\text{ GHz}$ throughout (`results/2026-12-05_particle_sweep_rtx4060/`, commit `cd6d79a` plus uncommitted memory reporting in `src/particle_preview.cpp`). Full write-up: `docs/st_flip_particle_sweep_summary.md`.

| Particles | Standard: mean / P95 GPU frame | ST-FLIP: mean / P95 GPU frame | P2G (Std / ST) | App VRAM / system RAM | Process VRAM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| $50$k | $7.79$ / $8.56\text{ ms}$ | $7.94$ / $8.70\text{ ms}$ | $1.24$ / $1.29\text{ ms}$ | $75.3$ / $5.7\text{ MiB}$ | $282\text{ MiB}$ |
| $100$k | $9.47$ / $10.47\text{ ms}$ | $9.55$ / $10.56\text{ ms}$ | $1.90$ / $2.03\text{ ms}$ | $76.2$ / $7.2\text{ MiB}$ | $283\text{ MiB}$ |
| $250$k | $14.34$ / $16.14\text{ ms}$ | $14.57$ / $16.28\text{ ms}$ | $4.48$ / $4.60\text{ ms}$ | $79.1$ / $11.8\text{ MiB}$ | $287\text{ MiB}$ |
| $500$k | $24.76$ / $26.94\text{ ms}$ | $24.58$ / $26.71\text{ ms}$ | $11.36$ / $10.92\text{ ms}$ | $83.9$ / $19.4\text{ MiB}$ | $294\text{ MiB}$ |

* **C1 ($\le 16.6\text{ ms}$) holds up to $250$k particles** for both methods (P95 $16.1$–$16.5\text{ ms}$, little margin) and fails at $500$k ($\approx 25\text{ ms}$, $40$ FPS). Frame time grows $3.7$–$3.8\text{ ms}$ per $100$k particles on a fixed $5.6$–$5.8\text{ ms}$.
* **ST-FLIP and Standard cost the same at every count** ($-1\%$ to $+2\%$, inside the run spread) and use the same memory.
* **Per-particle passes dominate above $100$k** (P2G $\approx 2.2$, advection $0.9$, G2P $0.4$, density correction $0.3\text{ ms}$ per $100$k); grid, Jacobi and projection stay flat at $\approx 4.2\text{ ms}$.
* **Memory:** $52$ B per particle ($32$ B particle in system RAM, $20$ B of P2G buffers in VRAM); fixed $74\text{ MiB}$ VRAM, mostly the surface-mesh vertex buffer ($65\text{ MiB}$). Under $0.3\text{ GiB}$ per process at $500$k.
* **The mapped simulation buffers, including the particle buffer, are in system RAM** (the first `HOST_VISIBLE | HOST_COHERENT` type is on heap 1), so the GPU reads them over PCIe. At $500$k P2G gather varies from $4.2$ to $11.7\text{ ms}$ between launches but is constant within a run; this placement is the likely (untested) cause.
* One first-pass run (250k Standard r2) lost its swapchain after frame $600$ and repeated stale timestamps for $1{,}200$ frames; it was rerun and moved to `incomplete/`. The app now skips such frames (`# skipped_out_of_date_frames`), and the summarizer drops runs with more than $1\%$ repeated timestamps. Two $600$-frame first-pass runs of Section 9.7 show the same artefact; its reported $3{,}600$-frame runs are clean.

### 9.9 Kinetic-Energy Loss, Particle Throughput and Memory Bandwidth

Three proposal metrics without targets, for both methods. Full write-up: `docs/st_flip_metrics_summary.md`.

**CSV export (new).** `--benchmark` CSVs now have `kinetic_energy`, `potential_energy`, `mechanical_energy` (mean per unit mass, potential from the floor), `kinetic_energy_loss_percent` $= (E_0 - PE - KE)/(E_0 - PE)$ and `mechanical_energy_loss_percent` $= (E_0 - E)/E_0$. Both CSV modes have `particle_throughput_Mparticles_per_s` and `effective_bandwidth_GBps` (total and per pass group), plus a `# bandwidth_model=footprint-v2,...` header with the modelled bytes per step. The model (`tools/bandwidth_model.py`, `stepTrafficModel()` in the app) counts the footprint of every dispatch (each buffer element read or written once, particles as whole 32-byte structs), so the effective bandwidth is a lower bound and not DRAM traffic. The old `estimated_memory_bandwidth_GBps` column is removed.

**Throughput and bandwidth (1080p preview, from the Section 9.8 pass times, `tools/summarize_throughput.py`).**

| Particles | Throughput, Std / ST (Mparticles/s) | Effective bandwidth, Std / ST (GB/s) | Jacobi | G2P | P2G | Advection |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $50$k | $6.42$ / $6.30$ | $19.6$ / $19.2$ | $83$ | $16.3$ | $7.3$ | $6.3$ |
| $100$k | $10.56$ / $10.48$ | $17.7$ / $17.5$ | $83$ | $15.0$ | $7.5$ | $6.0$ |
| $250$k | $17.43$ / $17.16$ | $14.8$ / $14.5$ | $83$ | $15.0$ | $6.7$ | $6.3$ |
| $500$k | $20.19$ / $20.34$ | $11.6$ / $11.6$ | $88$ | $15.4$ | $4.9$ | $7.0$ |

* Nothing is near the $256\text{ GB/s}$ of VRAM. Jacobi runs at $83$–$88\text{ GB/s}$ on system-RAM buffers, so the grid is served from the $32\text{ MB}$ L2. The particle passes run at or below the PCIe 4.0 $\times 8$ rate ($\approx 15.8\text{ GB/s}$), consistent with the system-RAM particle buffer (Section 9.8).
* A $600$-frame check run with the new build exported $6.8$ Mparticles/s and $20.7\text{ GB/s}$ at $50$k under the earlier model ($20.8\text{ GB/s}$ under footprint-v2), matching the computed values.
* **Model revision (footprint-v2, after review).** `grid_normalize` now counts `grid_weights` as read-modify-write (it rewrites the `.w` phase weight) and `cell_type` as write-only, adding $12\text{ B}$ per cell ($0.77\text{ MB}$ per step at $40^3$). Effective bandwidth rises by about $0.1\text{ GB/s}$ and grid operations from $3.5$–$3.9$ to $3.7$–$4.2\text{ GB/s}$; the other pass groups are unchanged. Raw CSVs written before the change keep their footprint-v1 values.

**Kinetic-energy loss** (`results/2026-12-05_energy_cfl_sweep_rtx4060/`, `results/2026-12-05_energy_ref_rtx4060/`; benchmark mode, $50$k, $40^3$, Jacobi $40$, density correction on, target CFL $1/2/5/8/10$ with $420/220/120/120/120$ steps to $\approx 2.2\text{ s}$, $2$ repeats; reference Standard CFL $0.25$, $1{,}400$ steps; commit `5336496` plus uncommitted metric columns; $0$ validation errors in all $21$ runs).

| Target CFL | Free fall ($\approx 0.11\text{ s}$), Std / ST | $0.5\text{ s}$, Std / ST | $1\text{ s}$, Std / ST |
| ---: | ---: | ---: | ---: |
| $0.25$ (ref.) | $7.9\%$ | $68.2\%$ | $82.6\%$ |
| $1$ | $20.0$ / $23.9\%$ | $71.5$ / $67.5\%$ | $80.2$ / $77.9\%$ |
| $2$ | $31.0$ / $31.0\%$ | $76.6$ / $74.4\%$ | $85.9$ / $84.0\%$ |
| $5$ | $45.0$ / $44.6\%$ | $78.6$ / $76.5\%$ | $87.4$ / $85.7\%$ |
| $8$ | $45.0$ / $44.6\%$ | $74.1$ / $67.3\%$ | $80.5$ / $79.9\%$ |
| $10$ | $45.0$ / $44.6\%$ | $57.9$ / $61.2\%$ | $78.8$ / $73.8\%$ |

* Free-fall loss is numerical and depends on the step size only: gravity is applied before advection, so a step releases $g\Delta t^2$ of potential energy but adds $\tfrac12 g^2 \Delta t^2$ of kinetic energy.
* Up to CFL $5$ larger steps lose more (Standard $+3$ to $+10$ points over the reference at $0.5\text{ s}$), and ST-FLIP loses $2$–$4$ points less than Standard at the same CFL in both repeats.
* At CFL $8$–$10$ the compressed water releases extra potential energy (peak kinetic energy $55$–$62\%$ of $E_0$ vs $39\%$), so the metric reads low there and is not comparable.

## 10. Conclusion and Next Steps

The Jacobi iteration study (Section 9, current solver, $24$ runs on the RTX 4060) shows ST-FLIP with lower post-projection divergence RMS than Standard FLIP at $40$, $50$ and $100$ iterations ($19$–$35\%$ lower) and higher divergence at $20$ iterations. The earlier baseline and ablation results (Sections 4–6) used the previous solver and a $24^3$ grid and point the same way, but are not directly comparable.

Key findings so far:

* **Solver sensitivity:** ST-FLIP needs at least $40$ Jacobi iterations to reduce divergence relative to Standard FLIP; $50$ iterations is the best trade-off in Section 9, and $20$ iterations makes it worse.
* **Computational profile:** Jacobi time scales linearly with iteration count (about $0.15\text{ ms}$ per iteration on $40^3$) and is about $37\%$ of the GPU frame at $100$ iterations. ST-FLIP costs $3$–$5\%$ more GPU frame time than Standard at $40$–$100$ iterations.
* **Component impact (previous solver, single runs):** the ablation probes indicate that phase-dependent pressure coefficients drive most of the divergence reduction.
* **Volume (Section 9.4):** both methods fail the $\le 5\%$ target. With the density correction (`859b31d`) the loss is $27.5\%$ (Standard) and $23.6\%$ (ST-FLIP); without it, at CFL $5$ over $1{,}800$ steps the settled water lost $73.2\%$ (Standard) and $74.7\%$ (ST-FLIP) on the particle-density metric, and at least $79.1\%$ / $81.2\%$ by the settled-layer bound. The loss happens at the floor impact and is unchanged by a fully converged pressure solve.
* **Density error (Section 9.6):** both methods fail $\le 5\%$ against a CFL $0.25$ reference ($6.5\%$ at CFL $1$); ST-FLIP is closer at CFL $\ge 2$ ($29.7\%$ vs $44.9\%$ at CFL $10$).
* **1080p (Section 9.7):** both methods run at $7.9\text{ ms}$ per frame (P95 $8.8\text{ ms}$) in the preview, so C1 passes at $50$k particles; benchmark-mode milliseconds are $4.5$–$7\times$ inflated by GPU idle between steps.
* **Particle count and VRAM (Section 9.8):** C1 holds up to $250$k particles; both methods cost the same up to $500$k ($\approx 25\text{ ms}$) and use under $0.3\text{ GiB}$ of VRAM; P2G dominates at high counts and reads particles from system RAM.
* **Metrics without targets (Section 9.9):** throughput $6.4 \to 20$ Mparticles/s ($50$k $\to 500$k); effective bandwidth $11.6$–$19.6\text{ GB/s}$, with the particle passes at PCIe speed; kinetic-energy loss at $0.5\text{ s}$ grows with CFL up to $5$ and is $2$–$4$ points lower for ST-FLIP. VRAM is reported as a metric; the proposal sets no target.

### Not yet measured

These proposal criteria have no result yet:

1. 1080p frame time at CFL $5$–$10$ (the preview steps at a fixed $\Delta t$).
2. Volume loss and stability above $50$k particles (preview mode has no volume metric).

The CFL sweep, max stable CFL and speedup are in Section 9.5, the density error against a low-CFL reference in Section 9.6 (fails), 1080p frame time in Section 9.7 (passes at $50$k), and the particle-count sweep with VRAM in Section 9.8 (C1 holds up to $250$k).


### Reproducing the sweep and analysis tools

These commands produced the CFL sweep (Section 9.5, `results/2026-12-04_cfl_sweep_rtx4060/`) and the density reference (Section 9.6, `results/2026-12-05_density_ref_rtx4060/`): $50{,}000$ particles, a $40^3$ grid and $40$ Jacobi iterations (ST-FLIP's minimum effective count, and the setting of the CFL-5 volume measurement). The full list for every experiment is in Appendix A of `docs/report.md`.

```powershell
python tools\run_gpu_pair.py --experiment cfl_sweep_rtx4060 --tag cfl_sweep --target-cfl 1 2 5 8 10 --steps 1800 --grid 40 --jacobi 40 --particles 50000 --repeats 2 --keep-going
python tools\run_gpu_pair.py --experiment density_ref_rtx4060 --tag ref --methods standard --target-cfl 0.25 --steps 1800 --grid 40 --jacobi 40 --repeats 2
python tools\analyze_cfl_sweep.py results\2026-12-04_cfl_sweep_rtx4060
python tools\compare_density_to_reference.py --reference results\2026-12-05_density_ref_rtx4060\raw\gpu_ref_r1_standard.csv --reference results\2026-12-05_density_ref_rtx4060\raw\gpu_ref_r2_standard.csv results\2026-12-04_cfl_sweep_rtx4060 --out results\2026-12-05_density_ref_rtx4060\derived
python tools\analyze_speedup.py results\2026-12-04_cfl_sweep_rtx4060
```

* `analyze_cfl_sweep.py` calls a run *stable* if it wrote every step (the benchmark exits on non-finite particles or divergence), all values are finite, max particle speed stays below $10\text{ m/s}$, no particle leaves the P2G grid, and at most $0.5\%$ of particles are inside obstacles. The max stable CFL is the highest target CFL at which every repeat, and every lower CFL, is stable. It also reports the highest CFL that keeps particle-density volume loss at or below $5\%$, and realized mean and P95 CFL, because realized CFL differs from the target (Section 9.3).
* Comparisons use the first $3$ simulated seconds (the dam-break phase) by default. After the water settles the benchmark caps $\Delta t$ at $0.1\text{ s}$ at every CFL target, so whole-run averages would hide the difference between CFL targets. In the Section 9 runs only about $55$ steps fall in the first $3\text{ s}$ at CFL $5$; `--window` changes this.
* Step counts come from the Section 9 speed profile: about $200$ steps cover $3\text{ s}$ at CFL $1$ and about $870$ at CFL $0.25$, so $1{,}800$ steps cover the window at every target. The scripts report any run that ends before the window.
* `--keep-going` records a run that crashes in `manifest.json` (`params.failed_runs`) and continues, so one blow-up at CFL $10$ does not abort the sweep.

**Current status:** the Jacobi study is complete on the current solver. The CFL-5 volume-loss measurement is complete (Section 9.4) and fails the target. The CFL sweep and speedup (Section 9.5), the low-CFL density reference (Section 9.6, fails) and 1080p preview frame time (Section 9.7, passes at $50$k) are complete. The particle-count ablation and VRAM are complete (Section 9.8). Kinetic-energy loss, particle throughput and memory bandwidth are measured (Section 9.9).
