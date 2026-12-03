# ST-FLIP Experimental Log

**Document type:** Preliminary Experimental Results  
**Project:** ST-FLIP Fluid Simulation  
**Status:** Implementation complete; experimental evaluation ongoing

---

## 1. Overview

This document records the current implementation status and preliminary experimental results of the ST-FLIP fluid simulation project.

The primary objective is to investigate whether temporal and phase-aware modifications to the FLIP pipeline can improve fluid simulation behavior, particularly pressure projection quality, while keeping computational overhead manageable.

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
9. Grid-to-Particle (G2P) transfer
10. Particle advection

The ST-FLIP implementation introduces several modifications to the standard pipeline:

- **Temporal residual carryover:** Carries temporal information between simulation steps.
- **Deterministic temporal jitter:** Introduces deterministic temporal variation in particle-grid transfer.
- **One-sided temporal P2G weights:** Modifies temporal weighting during particle-to-grid transfer.
- **Normalized spatial transfer weights:** Uses normalized poly6 spatial weights in P2G and G2P.
- **Phase-field estimation:** Derives a phase field from normalized P2G mass.
- **Phase-dependent pressure coefficients:** Uses the phase field to modify pressure-solver face coefficients.

The existing particle-occupancy classification is retained for distinguishing fluid, air, and solid cells. The phase field modifies pressure coefficients rather than replacing the fluid/air classification.

### 2.1 Phase-field normalization

The current implementation normalizes accumulated grid mass using a reference mass:

\[
m_{\mathrm{normalized}} =
\frac{m_{\mathrm{grid}}}
{\max(0.5m_{\mathrm{reference}},\epsilon)}
\]

The phase field is then calculated as:

\[
\phi = \min\left(\sqrt{\max(m_{\mathrm{normalized}},0)},1\right)
\]

Therefore:

\[
0 \leq \phi \leq 1
\]

### 2.2 Pressure face coefficient

The phase-dependent pressure coefficient is:

\[
c_f = \frac{1}{\max\left(\frac{\phi_i+\phi_j}{2},0.5\right)}
\]

When the phase-dependent method is disabled, the coefficient is set to 1.

Given the phase-field range, the coefficient is bounded by:

\[
1 \leq c_f \leq 2
\]

The pressure Jacobi solver and velocity projection have been reviewed for consistency in their use of these face coefficients, pressure-gradient signs, and fluid/air/solid neighbor handling.

This review establishes implementation-level consistency, not numerical convergence or physical correctness.

## 3. Experimental Environment

The primary GPU experiments were conducted under the following configuration:

| Parameter | Value |
| --- | --- |
| GPU | NVIDIA RTX 4060 Laptop GPU |
| Particle count | 50,000 |
| Grid resolution | 24 × 24 × 24 |
| Pressure iterations | 40 |
| Scene | 3D Dam Break with Cube and Cone |
| Target CFL | 5 |
| Baseline repetitions | 3 |
| Baseline steps per run | 100 |

The baseline comparison and the ablation probes use the same general simulation scale. Individual experiment metadata should still be checked before making direct comparisons.

## 4. Baseline Comparison: Standard FLIP vs. ST-FLIP

The baseline experiment compares Standard FLIP against the full ST-FLIP configuration.

Each method was evaluated over three runs, with 100 simulation steps per run.

### 4.1 Performance and numerical results

| Metric | Standard FLIP | ST-FLIP |
| --- | ---: | ---: |
| GPU frame time | 17.09 ms | 19.03 ms |
| Host wall time | 89.15 ms | 95.47 ms |
| P2G gather time | 11.22 ms | 12.87 ms |
| Jacobi solver time | 0.799 ms | 0.860 ms |
| Pre-projection divergence RMS | 15.790 | 14.415 |
| Post-projection divergence RMS | 0.3431 | 0.2466 |
| Divergence reduction | 97.84% | 98.26% |
| Mean CFL | 3.047 | 3.185 |
| Volume-loss estimate | 60.24% | 57.33% |

### 4.2 Observations

Compared with Standard FLIP, the measured ST-FLIP results show:

- Approximately **11.36% higher GPU frame time**.
- Approximately **14.61% higher P2G gather time**.
- Approximately **28.12% lower post-projection divergence RMS**.
- Approximately **8.72% lower pre-projection divergence RMS**.
- A slightly higher divergence reduction percentage.

The post-projection divergence results were consistent across the three repetitions:

| Run | Standard FLIP | ST-FLIP |
| --- | ---: | ---: |
| 1 | 0.3461 | 0.2461 |
| 2 | 0.3368 | 0.2468 |
| 3 | 0.3463 | 0.2470 |

This indicates repeatable behavior under the tested configuration, although three repetitions are not sufficient to establish broad statistical significance.

### 4.3 Volume metric limitation

The reported volume-loss metric is based on an `occupied-cell-density-estimate`.

It should not be interpreted as a direct measurement of physical mass conservation or exact fluid volume conservation.

The initial grid-volume estimate also differs from the analytic initial fluid volume:

- Initial grid estimate: 0.117932299
- Analytic initial volume: 0.126502

The difference is approximately 6.77%.

Consequently, the volume-loss metric requires further investigation before it can be used to claim improved physical volume conservation.

## 5. ST-FLIP Ablation Study

Several single-run experiments were conducted to investigate the contribution of individual ST-FLIP components.

Each probe used 50,000 particles, a 24³ grid, target CFL 5, and 40 Jacobi iterations.

### 5.1 Results

| Configuration | Post-projection Divergence RMS | GPU Frame Time |
| --- | ---: | ---: |
| Temporal-only | 0.4128 | 18.68 ms |
| ST without Phase | 0.5362 | 17.51 ms |
| Linear-space Phase | 0.1259 | 20.78 ms |
| Full Regularized | 0.1563 | 18.81 ms |
| Full Occupancy Mask | 0.2434 | 19.39 ms |

### 5.2 Observations

**Temporal-only**

The temporal component alone produces a post-projection divergence RMS of 0.4128. This result is lower than the ST-without-Phase probe but higher than the two full phase-based variants.

**ST without Phase**

This configuration produces the highest post-projection divergence RMS among the tested probes (0.5362). It provides a useful reference for investigating the contribution of phase-dependent pressure coefficients.

**Linear-space Phase**

This configuration achieves the lowest post-projection divergence RMS (0.1259), but also has the highest GPU frame time (20.78 ms).

Compared with Full Regularized, it reduces the measured divergence by approximately 19.5%, at the cost of approximately 10.5% higher GPU frame time.

**Full Regularized**

The post-projection divergence RMS is 0.1563. Compared with ST without Phase, this represents an approximately 70.9% reduction.

This observation supports further investigation of the phase-dependent pressure coefficient, but does not independently prove that the phase field is physically correct.

**Full Occupancy Mask**

The post-projection divergence RMS is 0.2434, approximately 55.7% higher than Full Regularized.

However, the initial grid-volume metadata differs between these two probes. Therefore, the observed difference cannot yet be attributed exclusively to the occupancy-mask change.

### 5.3 Important experimental limitation

All five ablation probes are single-run experiments.

Their results should be treated as directional evidence rather than statistically established comparisons.

Additional repeated experiments under identical initial conditions and configurations are required before drawing stronger conclusions.

## 6. Density Profile Analysis

Three density-profile error datasets were collected from the ST-FLIP runs:

- `gpu_cfl5_final_r1_st-flip_density_profile_error.csv`
- `gpu_cfl5_final_r2_st-flip_density_profile_error.csv`
- `gpu_cfl5_final_r3_st-flip_density_profile_error.csv`

Each dataset contains 100 samples, giving 300 samples in total.

### 6.1 Results

| Statistic | Density Profile Error |
| --- | ---: |
| Mean | 2.169% |
| Median | Approximately 1.70% |
| 95th percentile | Approximately 5.57% |
| Maximum | Approximately 7.91% |

These measurements describe the observed ST-FLIP density-profile error under the tested setup.

A corresponding Standard FLIP density-profile baseline has not yet been collected. Therefore, these values cannot establish whether ST-FLIP improves density-profile accuracy over Standard FLIP.

## 7. Current Findings

Based on the available experiments, the following preliminary findings can be stated:

1. The ST-FLIP implementation is operational and has completed the current baseline and ablation experiments.
2. The baseline comparison shows lower post-projection divergence RMS for ST-FLIP than Standard FLIP under the tested configuration.
3. ST-FLIP introduces measurable computational overhead, particularly in P2G gather.
4. The ablation probes indicate that phase-dependent pressure modification may have a substantial effect on post-projection divergence.
5. Linear-space Phase produces the lowest measured divergence among the current probes, but with higher GPU frame time.
6. The density-profile measurements provide an initial characterization of ST-FLIP, but a Standard FLIP comparison is still missing.
7. The existing volume metric is not sufficient to establish physical volume or mass conservation.

These findings are preliminary and limited to the tested configurations.

## 8. Limitations

The current experimental evaluation has several limitations:

- Ablation probes have only one repetition each.
- Density-profile error has no Standard FLIP baseline.
- The volume-loss metric is an occupied-cell-density estimate, not a direct physical conservation measurement.
- The effect of occupancy-mask changes is confounded by differences in initial grid-volume metadata.
- The pressure solver has been checked for implementation consistency, but its convergence behavior has not yet been systematically evaluated.
- The current results do not establish that the implementation reproduces a published ST-FLIP method.
- The experiments do not yet establish general performance or numerical behavior across different particle counts, grid resolutions, or simulation durations.

## 9. Next Experiment: Jacobi Iteration Study

The next experiment will investigate the influence of the number of Jacobi pressure iterations on the numerical behavior and performance of Standard FLIP and ST-FLIP.

The purpose is to determine whether the current 40-iteration pressure solve is sufficient, or whether the observed divergence differences are sensitive to the number of pressure iterations.

The experiment should:

1. Test multiple Jacobi iteration counts, including the current 40-iteration baseline.
2. Keep particle count, grid resolution, initial conditions, CFL target, and other simulation parameters fixed.
3. Compare Standard FLIP and ST-FLIP under equivalent conditions.
4. Measure pre-projection and post-projection divergence RMS.
5. Record divergence reduction and Jacobi solver time.
6. Repeat each configuration to assess consistency.

The results will help distinguish improvements associated with the ST-FLIP modifications from differences caused by pressure-solver iteration count.

## 10. Conclusion

The current implementation and initial experiments provide evidence that ST-FLIP can reduce post-projection divergence RMS relative to Standard FLIP under the tested configuration.

This improvement comes with additional computational cost, primarily in the P2G gather stage.

The ablation results further suggest that phase-dependent pressure coefficients are an important component of the observed numerical behavior. However, the available single-run probes are insufficient to establish definitive causal conclusions.

The next priority is a controlled Jacobi iteration study, followed by longer-duration simulation tests and additional performance and volume diagnostics.

**Current status:** Implementation ready for continued experimental evaluation. Numerical validation and broader performance evaluation remain ongoing.
