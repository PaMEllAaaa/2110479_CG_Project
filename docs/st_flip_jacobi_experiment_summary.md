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
| **Particle Count** | $50,000$ |
| **Simulation Steps per Run** | $600$ |
| **Grid Resolution** | $24 \times 24 \times 24$ |
| **Target CFL** | $5$ |
| **Jacobi Iterations** | $20, 40, 50, 100$ |
| **Repeats per Method & Iteration Count** | $3$ |
| **Total CSV Files** | $24$ |
| **Data Rows per CSV** | $600$ |
| **Execution Order** | Alternating Standard / ST-FLIP across repeats |

Both methods were executed on the same GPU under this test suite, identified in the CSV logs as **Intel(R) UHD Graphics**. The dataset comprises $4 \text{ Jacobi iteration levels} \times 2 \text{ methods} \times 3 \text{ repeats} = 24 \text{ files}$, with each file containing complete data for $600$ steps.

---

## 3. Experimental Results

The values below represent the mean of each metric within a single run ($600$ steps), averaged across the $3$ repeats.

| Jacobi Iterations | Method | Post-Projection Divergence RMS | GPU Frame Time (ms) | Jacobi GPU Time (ms) | P2G Gather GPU Time (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **20** | Standard | $0.26636$ | $48.615$ | $0.542$ | $43.080$ |
| **20** | ST-FLIP | $0.61993$ | $41.985$ | $0.675$ | $35.196$ |
| **40** | Standard | $0.24262$ | $43.234$ | $1.410$ | $34.167$ |
| **40** | ST-FLIP | $0.14594$ | $42.037$ | $1.361$ | $34.188$ |
| **50** | Standard | $0.15437$ | $40.800$ | $1.439$ | $33.035$ |
| **50** | ST-FLIP | $0.07851$ | $38.179$ | $1.680$ | $30.044$ |
| **100** | Standard | $0.017997$ | $34.605$ | $2.884$ | $25.102$ |
| **100** | ST-FLIP | $0.005127$ | $36.835$ | $3.342$ | $26.962$ |

### 3.1 Comparison: ST-FLIP vs. Standard FLIP

| Jacobi Iterations | ST-FLIP Divergence vs. Standard | ST-FLIP GPU Frame Time vs. Standard | ST-FLIP Jacobi Time vs. Standard |
| :---: | :---: | :---: | :---: |
| **20** | $+132.8\%$ *(worse)* | $-13.6\%$ | $+24.5\%$ |
| **40** | $-39.8\%$ *(better)* | $-2.8\%$ | $-3.5\%$ |
| **50** | $-49.1\%$ *(better)* | $-6.4\%$ | $+16.8\%$ |
| **100** | $-71.5\%$ *(better)* | $+6.4\%$ | $+15.9\%$ |

Considering post-projection divergence alone, ST-FLIP outperforms Standard FLIP at $40$, $50$, and $100$ iterations, but yields significantly higher divergence at $20$ iterations. Therefore, it should not be concluded that ST-FLIP outperforms Standard FLIP across all Jacobi iteration levels.

### 3.2 Trend When Increasing Jacobi Iterations

- **Standard FLIP:**
  - $20$ iterations: $0.26636$
  - $40$ iterations: $0.24262$
  - $50$ iterations: $0.15437$
  - $100$ iterations: $0.017997$
- **ST-FLIP:**
  - $20$ iterations: $0.61993$
  - $40$ iterations: $0.14594$
  - $50$ iterations: $0.07851$
  - $100$ iterations: $0.005127$

Both methods exhibit a clear downward trend in post-projection divergence as Jacobi iterations increase. Scaling from $20$ to $100$ iterations reduces divergence by approximately:

- **Standard FLIP:** $93.2\%$
- **ST-FLIP:** $99.2\%$

The $100$-iteration setting yields the lowest divergence in this experiment, with ST-FLIP averaging $0.005127$ compared to Standard FLIP at $0.017997$.

### 3.3 Computational Cost of the Jacobi Pass

GPU execution time for the Jacobi pass scales proportionally with the number of iterations:

- **Standard FLIP:** $0.542\text{ ms}$ at $20$ iterations $\rightarrow 2.884\text{ ms}$ at $100$ iterations
- **ST-FLIP:** $0.675\text{ ms}$ at $20$ iterations $\rightarrow 3.342\text{ ms}$ at $100$ iterations

Increasing iterations from $20$ to $100$ represents a $5\times$ increase in iteration count, resulting in an approximate $5.3\times$ increase in Jacobi GPU time for Standard FLIP and $5.0\times$ for ST-FLIP, aligning with expected linear scaling per iteration.

---

## 4. Result Interpretation and Caveats

### 4.1 GPU Frame Time Does Not Scale Linearly with Jacobi Iterations

Although Jacobi pass time increases with iteration count, the average total GPU frame time does not rise monotonically. Notably, **P2G gather time** fluctuates considerably across test cases.

Because P2G gather accounts for the largest portion of frame execution time in this dataset—and its workload varies based on particle distribution and state along each simulation trajectory—one should **not** conclude that increasing Jacobi iterations makes the overall frame faster. When directly evaluating the computational cost of Jacobi iterations, **Jacobi GPU time** should serve as the primary metric, while **GPU frame time** should only be used for holistic context.

### 4.2 Equal Target CFL Does Not Imply Equal Realized CFL

While every run was configured with a Target CFL of $5$, the actual realized **mean CFL** varied between Standard FLIP and ST-FLIP, as well as across iteration counts:

- **At $20$ iterations:** Standard FLIP averaged $\approx 1.28\text{--}1.39$, whereas ST-FLIP averaged $\approx 2.90$.
- **At $40$ iterations:** Standard FLIP averaged $\approx 2.94\text{--}2.95$, whereas ST-FLIP averaged $\approx 3.11$.
- **At $50$ iterations:** Both methods averaged $\approx 3.0$.
- **At $100$ iterations:** Standard FLIP averaged $\approx 2.98\text{--}3.01$, whereas ST-FLIP averaged $\approx 2.14\text{--}2.19$.

Consequently, even under identical initial configurations, simulation states and particle trajectories diverge across runs. The reported divergence values reflect empirical observations from each run rather than an isolated pressure-solver comparison on identical, strictly controlled particle states.

### 4.3 Occupancy Metrics Are Not Direct Measures of Mass Conservation

Metrics related to occupancy clipping or occupied-cell volume reflect grid distribution characteristics and occupancy counting as defined by the solver implementation. They should not be interpreted directly as physical mass loss or volume conservation error.

In this experiment, the final grid-mass volume / uncapped fluid volume was reported as $0.126502 / 0.126502$ across all runs; however, this metric alone is insufficient to confirm complete physical mass conservation of the system.

---

## 5. Conclusion

Based on the $24$ experimental runs, the key takeaways are:

1. Increasing Jacobi iterations reduces post-projection divergence in both Standard FLIP and ST-FLIP, achieving the lowest divergence at $100$ iterations.
2. ST-FLIP achieves lower post-projection divergence than Standard FLIP at $40$, $50$, and $100$ iterations, but performs significantly worse than Standard FLIP at $20$ iterations.
3. Jacobi GPU time scales nearly linearly with the number of iterations.
4. Total GPU frame time does not isolate Jacobi overhead directly, as P2G gather time and run-specific particle states heavily influence overall frame duration.
5. In terms of divergence quality, $100$ iterations yields the best results, trading off higher Jacobi pass execution time compared to $50$ iterations.

### Recommendations for Selecting Iteration Counts

- **Prioritizing Minimum Divergence:** **$100$ iterations** provides the best accuracy in this dataset.
- **Balancing Divergence and Compute Cost:** **$50$ iterations** offers a compelling trade-off, where ST-FLIP achieves a mean post-projection divergence of $0.07851$ at a Jacobi GPU time of $1.680\text{ ms}$ (compared to $0.005127$ and $3.342\text{ ms}$ at $100$ iterations).
- **Not Recommended:** **$20$ iterations** is unsuitable as a default setting for ST-FLIP based on these results, due to its substantially higher post-projection divergence relative to Standard FLIP.

*Note: These recommendations are derived strictly from this experimental dataset. Final parameter selection should be validated across diverse simulation scenarios and stability tests.*

---

## 6. Scope of Experimental Results

This summary is based on $24$ CSV files from `jacobi.zip`, covering $4$ Jacobi iteration counts, $2$ methods, and $3$ repeats per configuration, averaged over $600$ simulation steps per run. These findings are suitable for analyzing relative trends within the same test suite, but GPU frame times should not be directly compared against external benchmarks where step counts, configurations, simulation states, or hardware/runtime environments differ.
