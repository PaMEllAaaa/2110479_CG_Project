# ST-FLIP Experimental Log

**Document type:** Preliminary Experimental Results  
**Project:** ST-FLIP Fluid Simulation  
**Status:** Implementation complete; baseline, ablation, and Jacobi iteration studies completed  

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
9. Grid-to-Particle (G2P) transfer
10. Particle advection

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

The initial baseline and ablation GPU experiments were conducted under the following configuration:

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

Three density-profile error datasets were collected from the ST-FLIP runs (`gpu_cfl5_final_r1` through `r3`), containing $100$ samples each ($300$ samples total):

| Statistic | Density Profile Error |
| --- | ---: |
| Mean | $2.169\%$ |
| Median | Approximately $1.70\%$ |
| 95th percentile | Approximately $5.57\%$ |
| Maximum | Approximately $7.91\%$ |

A corresponding Standard FLIP density-profile baseline has not yet been collected. Therefore, these values provide an initial characterization of ST-FLIP under the tested setup, but cannot yet establish improved density-profile accuracy over Standard FLIP.

## 7. Current Findings

Based on the baseline, ablation, and density-profile experiments, the following preliminary findings can be stated:

1. The ST-FLIP implementation is operational and demonstrates repeatable divergence reduction over Standard FLIP at $40$ Jacobi iterations.
2. ST-FLIP introduces measurable computational overhead, particularly in the P2G gather stage.
3. The ablation probes indicate that phase-dependent pressure modification has a substantial effect on post-projection divergence, with Linear-space Phase yielding the lowest divergence at higher frame cost.
4. The existing volume metric is not sufficient to establish physical volume or mass conservation.

## 8. Limitations

The current experimental evaluation has several limitations:

* Ablation probes have only one repetition each.
* Density-profile error lacks a Standard FLIP baseline.
* The volume-loss metric is an occupied-cell-density estimate rather than a direct physical conservation measurement.
* The effect of occupancy-mask changes is confounded by differences in initial grid-volume metadata.
* Different realized CFL trajectories across runs prevent strictly isolated solver comparisons on identical particle states.

## 9. Completed Experiment: Jacobi Iteration Study

To determine whether the observed divergence improvements are sensitive to pressure-solver iteration count, a controlled Jacobi iteration study was conducted comparing Standard FLIP and ST-FLIP across four iteration levels ($20, 40, 50,$ and $100$).

### 9.1 Study Setup

* **Hardware:** Intel(R) UHD Graphics *(Note: Run on integrated graphics over longer trajectories; absolute timing metrics should not be directly compared to the RTX 4060 baseline in Section 4).*
* **Configuration:** $50,000$ particles, $24 \times 24 \times 24$ grid, Target CFL $5$, $600$ simulation steps per run.
* **Protocol:** $3$ repeats per configuration ($24$ runs total), alternating execution order between Standard FLIP and ST-FLIP.

### 9.2 Results (Mean across 3 Repeats × 600 Steps)

| Jacobi Iterations | Method | Post-Projection Divergence RMS | Jacobi GPU Time (ms) | P2G Gather Time (ms) | GPU Frame Time (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **20** | Standard FLIP | **$0.26636$** | **$0.542$** | $43.080$ | $48.615$ |
| | ST-FLIP | $0.61993$ *(+132.8%)* | $0.675$ | $35.196$ | **$41.985$** |
| **40** | Standard FLIP | $0.24262$ | $1.410$ | $34.167$ | $43.234$ |
| | ST-FLIP | **$0.14594$** *(-39.8%)* | **$1.361$** | $34.188$ | **$42.037$** |
| **50** | Standard FLIP | $0.15437$ | **$1.439$** | $33.035$ | $40.800$ |
| | ST-FLIP | **$0.07851$** *(-49.1%)* | $1.680$ | $30.044$ | **$38.179$** |
| **100** | Standard FLIP | $0.017997$ | **$2.884$** | $25.102$ | **$34.605$** |
| | ST-FLIP | **$0.005127$** *(-71.5%)* | $3.342$ | $26.962$ | $36.835$ |

### 9.3 Key Takeaways & Caveats

1. **Iteration Threshold Sensitivity:** ST-FLIP significantly outperforms Standard FLIP in post-projection divergence at **$40$ ($-39.8\%$), $50$ ($-49.1\%$), and $100$ ($-71.5\%$) iterations**, achieving a minimum divergence of $0.005127$ at $100$ iterations. However, at **$20$ iterations**, ST-FLIP degrades substantially ($+132.8\%$ higher divergence), indicating that ST-FLIP requires sufficient pressure-solver iterations ($\ge 40$) to remain effective.
2. **Linear Jacobi Cost vs. Non-Linear Frame Time:** Jacobi GPU time scales linearly with iteration count ($\approx 5.0\times\text{--}5.3\times$ increase from $20$ to $100$ iterations). However, total GPU frame time does not scale monotonically because **P2G gather** dominates execution time and fluctuates depending on particle spatial distribution along each trajectory.
3. **Realized CFL Divergence:** Despite a fixed Target CFL of $5$, realized mean CFL varied across runs (e.g., at $20$ iterations, Standard FLIP averaged $\approx 1.28\text{--}1.39$ vs. ST-FLIP at $\approx 2.90$; at $100$ iterations, Standard FLIP averaged $\approx 3.00$ vs. ST-FLIP at $\approx 2.14\text{--}2.19$). Thus, divergence differences reflect coupled trajectory dynamics rather than isolated solver behavior on identical particle states.
4. **Recommended Operating Points:** **$50$ iterations** offers the best trade-off between divergence quality ($0.07851$) and Jacobi solver overhead ($1.680\text{ ms}$), while **$100$ iterations** is recommended when minimum divergence ($0.005127$) is prioritized.

## 10. Conclusion and Next Steps

The completed baseline, ablation, and Jacobi iteration experiments provide strong empirical evidence that ST-FLIP reduces post-projection divergence RMS relative to Standard FLIP across medium-to-high iteration counts ($40\text{--}100$ iterations) and longer simulation horizons ($600$ steps).

Key findings across the project to date:

* **Solver Sensitivity:** ST-FLIP requires at least $40$ Jacobi iterations to realize its divergence-reduction benefits; $50$ iterations provides a practical performance-quality balance, while $20$ iterations is unstable/ineffective.
* **Computational Profile:** Jacobi pass overhead scales linearly with iteration count, whereas P2G gather remains the primary runtime bottleneck and varies with particle distribution.
* **Component Impact:** Ablation probes indicate that phase-dependent pressure coefficients are a primary driver of divergence reduction.

### Next Priorities

1. **Standard FLIP Density-Profile Baseline:** Collect corresponding density-profile error data for Standard FLIP to enable direct comparison with the existing ST-FLIP measurements (Section 6).
2. **Multi-Run Ablation Validation:** Repeat the ablation configurations (particularly *Linear-space Phase* vs. *Full Regularized*) across multiple runs with standardized initial grid volumes to confirm statistical significance.
3. **Scaling & Resolution Tests:** Evaluate numerical stability and GPU performance across higher grid resolutions (e.g., $48^3$, $64^3$) and larger particle counts.

**Current status:** Baseline, ablation, and Jacobi iteration studies completed. Further validation of density profiles, multi-run ablations, and resolution scaling is underway.
