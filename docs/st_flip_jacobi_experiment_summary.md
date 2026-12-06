# Experimental Summary: Jacobi Iteration Count — Standard FLIP vs. ST-FLIP

## 1. Objective

This experiment aims to investigate the impact of the Jacobi iteration count on pressure solve quality and computational cost in a GPU-based fluid simulation system, comparing two methods:

- **Standard FLIP**
- **ST-FLIP**

The primary metrics evaluated are post-velocity-projection divergence, Jacobi pass GPU execution time, and overall GPU frame time, in order to analyze the trade-off between simulation accuracy and computational cost.

---

## 2. Experimental Setup

| Parameter | Value |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU |
| **Particle Count** | $50,000$ |
| **Simulation Steps per Run** | $600$ |
| **Grid Resolution** | $40 \times 40 \times 40$ |
| **Particles per Initial Fluid Cell** | $\approx 6.6$ |
| **Target CFL** | $5$ |
| **Jacobi Iterations** | $20, 40, 50, 100$ |
| **Repeats per Method & Iteration Count** | $3$ |
| **Total CSV Files** | $24$ |
| **Data Rows per CSV** | $600$ |
| **Execution Order** | Alternating Standard / ST-FLIP across repeats |

Every run was executed on the **NVIDIA GeForce RTX 4060 Laptop GPU**; the `# device=` line of each CSV was checked by `tools/run_gpu_pair.py`, which aborts the sweep if a run lands on another GPU. The dataset comprises $4 \text{ Jacobi iteration levels} \times 2 \text{ methods} \times 3 \text{ repeats} = 24 \text{ files}$, with each file containing complete data for $600$ steps.

### 2.1 Solver Configuration

The runs use the solver after the following changes, which replace the configuration of the earlier (Intel UHD, $24^3$ grid) version of this experiment:

- **Velocity extrapolation:** after the pressure projection, face velocities are extrapolated two layers from the fluid into the air, so G2P and advection near the free surface read valid velocities.
- **Advection:** particles are advected through the projected grid velocity field with third-order Runge–Kutta (Ralston), sub-stepped so each sub-step satisfies a local CFL $\le 1$ (previously forward Euler with the particle's own velocity).
- **FLIP/PIC blend:** $0.98$ (previously $0.95$).
- **Particle density:** $50,000$ particles on a $40^3$ grid ($\approx 6.6$ particles per initial fluid cell) instead of $24^3$ ($\approx 29$ per cell).
- **Rendering only:** ST-FLIP particles are re-synchronized to the shared frame time before rendering; this does not affect the simulation or any metric below.

---

## 3. Experimental Results

The values below represent the mean of each metric within a single run ($600$ steps), averaged across the $3$ repeats.

| Jacobi Iterations | Method | Post-Projection Divergence RMS | GPU Frame Time (ms) | Jacobi GPU Time (ms) | P2G Gather GPU Time (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **20** | Standard | $0.4499$ | $35.262$ | $2.826$ | $14.625$ |
| **20** | ST-FLIP | $1.0052$ | $32.536$ | $3.036$ | $10.202$ |
| **40** | Standard | $0.4592$ | $33.986$ | $6.044$ | $8.968$ |
| **40** | ST-FLIP | $0.3480$ | $35.435$ | $6.223$ | $9.753$ |
| **50** | Standard | $0.3144$ | $35.708$ | $7.660$ | $8.799$ |
| **50** | ST-FLIP | $0.2041$ | $36.915$ | $7.814$ | $9.670$ |
| **100** | Standard | $0.05135$ | $41.238$ | $15.157$ | $7.420$ |
| **100** | ST-FLIP | $0.04157$ | $43.168$ | $15.607$ | $8.195$ |

The three repeats of each configuration agree closely: per-run mean divergence varies by less than about $1.5\%$ between repeats (for example $0.0416$, $0.0415$, $0.0417$ for ST-FLIP at $100$ iterations).

### 3.1 Comparison: ST-FLIP vs. Standard FLIP

| Jacobi Iterations | ST-FLIP Divergence vs. Standard | ST-FLIP GPU Frame Time vs. Standard | ST-FLIP Jacobi Time vs. Standard |
| :---: | :---: | :---: | :---: |
| **20** | $+123.4\%$ *(worse)* | $-7.7\%$ | $+7.4\%$ |
| **40** | $-24.2\%$ *(better)* | $+4.3\%$ | $+3.0\%$ |
| **50** | $-35.1\%$ *(better)* | $+3.4\%$ | $+2.0\%$ |
| **100** | $-19.0\%$ *(better)* | $+4.7\%$ | $+3.0\%$ |

Considering post-projection divergence alone, ST-FLIP outperforms Standard FLIP at $40$, $50$, and $100$ iterations, but yields roughly double the divergence at $20$ iterations. Therefore, it should not be concluded that ST-FLIP outperforms Standard FLIP across all Jacobi iteration levels. The advantage is largest at $50$ iterations ($-35.1\%$) and narrows at $100$ iterations ($-19.0\%$), where both methods are close to converged. ST-FLIP costs about $2$–$7\%$ more Jacobi time at the same iteration count.

### 3.2 Trend When Increasing Jacobi Iterations

- **Standard FLIP:**
  - $20$ iterations: $0.4499$
  - $40$ iterations: $0.4592$
  - $50$ iterations: $0.3144$
  - $100$ iterations: $0.05135$
- **ST-FLIP:**
  - $20$ iterations: $1.0052$
  - $40$ iterations: $0.3480$
  - $50$ iterations: $0.2041$
  - $100$ iterations: $0.04157$

Both methods show a clear downward trend in post-projection divergence as Jacobi iterations increase. Scaling from $20$ to $100$ iterations reduces divergence by approximately:

- **Standard FLIP:** $88.6\%$
- **ST-FLIP:** $95.9\%$

Standard FLIP at $40$ iterations is slightly higher than at $20$ iterations ($0.4592$ vs. $0.4499$). This is not a solver regression: the $20$-iteration Standard runs reached a much lower realized CFL ($\approx 2.3$ vs. $\approx 3.35$, see Section 4.2), so they solved an easier problem.

The $100$-iteration setting yields the lowest divergence in this experiment, with ST-FLIP averaging $0.04157$ compared to Standard FLIP at $0.05135$. Divergence at a given iteration count is higher than in the earlier $24^3$ experiment because Jacobi converges more slowly on the finer $40^3$ grid.

### 3.3 Computational Cost of the Jacobi Pass

GPU execution time for the Jacobi pass scales proportionally with the number of iterations:

- **Standard FLIP:** $2.826\text{ ms}$ at $20$ iterations $\rightarrow 15.157\text{ ms}$ at $100$ iterations
- **ST-FLIP:** $3.036\text{ ms}$ at $20$ iterations $\rightarrow 15.607\text{ ms}$ at $100$ iterations

Increasing iterations from $20$ to $100$ represents a $5\times$ increase in iteration count, resulting in an approximate $5.4\times$ increase in Jacobi GPU time for Standard FLIP and $5.1\times$ for ST-FLIP, consistent with linear scaling of about $0.15\text{ ms}$ per iteration on the $40^3$ grid.

---

## 4. Result Interpretation and Caveats

### 4.1 GPU Frame Time

On the $40^3$ grid the Jacobi pass is now a large share of the frame, so total GPU frame time rises with the iteration count at the high end (about $34$–$36\text{ ms}$ at $20$–$50$ iterations, $41$–$43\text{ ms}$ at $100$ iterations). **P2G gather time** still varies between configurations ($7.4$–$14.6\text{ ms}$) because its workload depends on the particle distribution along each trajectory, which partly masks the Jacobi cost at low iteration counts. When directly evaluating the computational cost of Jacobi iterations, **Jacobi GPU time** should serve as the primary metric, while **GPU frame time** should only be used for holistic context.

The projection pass time ($\approx 4.5$–$4.9\text{ ms}$) includes the two velocity-extrapolation passes.

### 4.2 Equal Target CFL Does Not Imply Equal Realized CFL

While every run was configured with a Target CFL of $5$, the actual realized **mean CFL** varied between Standard FLIP and ST-FLIP, as well as across iteration counts:

- **At $20$ iterations:** Standard FLIP averaged $\approx 2.29\text{--}2.37$, whereas ST-FLIP averaged $\approx 3.20\text{--}3.21$.
- **At $40$ iterations:** Both methods averaged $\approx 3.34\text{--}3.38$.
- **At $50$ iterations:** Standard FLIP averaged $\approx 3.40\text{--}3.43$, whereas ST-FLIP averaged $\approx 3.23\text{--}3.24$.
- **At $100$ iterations:** Standard FLIP averaged $\approx 2.96\text{--}3.01$, whereas ST-FLIP averaged $\approx 2.82\text{--}2.83$.

Consequently, even under identical initial configurations, simulation states and particle trajectories diverge across runs. The reported divergence values reflect empirical observations from each run rather than an isolated pressure-solver comparison on identical, strictly controlled particle states.

### 4.3 Occupancy Metrics Are Not Direct Measures of Mass Conservation

Metrics related to occupancy clipping or occupied-cell volume reflect grid distribution characteristics and occupancy counting as defined by the solver implementation. They should not be interpreted directly as physical mass loss or volume conservation error.

In this experiment, the final grid-mass volume / uncapped fluid volume was reported as $0.126502 / 0.126502$ across all runs; however, this metric alone is insufficient to confirm complete physical mass conservation of the system. The occupied-cell volume-loss estimate at the final step ranged from about $58\%$ (ST-FLIP, $100$ iterations) to $81\%$ (Standard, $20$ iterations), and decreased as the iteration count increased for both methods.

Advecting particles through the interpolated grid velocity (Section 2.1) lets particles bunch together more than the previous particle-velocity advection: in spot checks the settled fluid layer was noticeably thinner (top of the fluid near $y \approx 0.09$ instead of $\approx 0.14$), while post-projection divergence was several times lower. This volume behavior is a known property of grid-velocity advection in FLIP and is not corrected in this solver.

---

## 5. Conclusion

Based on the $24$ experimental runs on the RTX 4060, the key takeaways are:

1. Increasing Jacobi iterations reduces post-projection divergence in both Standard FLIP and ST-FLIP, achieving the lowest divergence at $100$ iterations.
2. ST-FLIP achieves lower post-projection divergence than Standard FLIP at $40$, $50$, and $100$ iterations ($24$–$35\%$ lower), but roughly doubles it at $20$ iterations.
3. Jacobi GPU time scales nearly linearly with the number of iterations, about $0.15\text{ ms}$ per iteration on a $40^3$ grid.
4. On the $40^3$ grid, Jacobi becomes a significant part of the frame (about $37\%$ of GPU frame time at $100$ iterations), but P2G gather variation and run-specific particle states still influence overall frame duration.
5. In terms of divergence quality, $100$ iterations yields the best results, at roughly twice the Jacobi cost of $50$ iterations.

### Recommendations for Selecting Iteration Counts

- **Prioritizing Minimum Divergence:** **$100$ iterations** provides the best accuracy in this dataset (ST-FLIP: $0.04157$ at $15.6\text{ ms}$ Jacobi time).
- **Balancing Divergence and Compute Cost:** **$50$ iterations** offers a compelling trade-off and is where ST-FLIP's advantage over Standard FLIP is largest: ST-FLIP achieves a mean post-projection divergence of $0.2041$ at a Jacobi GPU time of $7.81\text{ ms}$.
- **Not Recommended:** **$20$ iterations** is unsuitable as a default setting for ST-FLIP based on these results, due to its substantially higher post-projection divergence relative to Standard FLIP.

*Note: These recommendations are derived strictly from this experimental dataset. Final parameter selection should be validated across diverse simulation scenarios and stability tests.*

---

## 6. Scope of Experimental Results

This summary is based on $24$ CSV files in `results/2026-12-04_jacobi_rtx4060/raw/` (provenance in its `manifest.json`), covering $4$ Jacobi iteration counts, $2$ methods, and $3$ repeats per configuration, averaged over $600$ simulation steps per run, all on the NVIDIA GeForce RTX 4060 Laptop GPU. It replaces the earlier version of this experiment, which ran on Intel UHD Graphics with the previous solver configuration on a $24^3$ grid; those results are not comparable to these. These findings are suitable for analyzing relative trends within the same test suite, but GPU frame times should not be directly compared against external benchmarks where step counts, configurations, simulation states, or hardware/runtime environments differ.

The sweep can be reproduced with:

```
python tools/run_gpu_pair.py --particles 50000 --steps 600 --target-cfl 5 --grid 40 --jacobi <20|40|50|100> --repeats 3 --tag jacobi<N>
```
