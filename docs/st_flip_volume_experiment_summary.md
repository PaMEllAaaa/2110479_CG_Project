# Experimental Summary: Volume Loss at CFL 5 — Standard FLIP vs. ST-FLIP

## 1. Result in one paragraph

Both methods lose most of their volume. Over 1,800 steps at target CFL $5$ the
settled water ends at **$73.2\%$ loss for Standard FLIP and $74.7\%$ for
ST-FLIP** on the particle-density metric, and the settled-layer bound says the
true loss is **at least $79.1\%$ and $81.2\%$**. The proposal target is
$E_v \le 5\%$ (stretch $\le 2\%$), so neither method meets it, by more than an
order of magnitude. ST-FLIP is $1.5$–$2$ points worse than Standard FLIP,
consistently across the three repeats. Almost all of the loss happens in the
first $0.35\text{ s}$, when the dam hits the floor, and it never recovers.
Scratch diagnostics (Section 6) show the end state does not depend on how well
the pressure is converged and is reached at CFL $1$ too, only more slowly.

**After the density correction (Section 7, commit `859b31d`):** the loss
falls to **$27.5\%$ (Standard) and $23.6\%$ (ST-FLIP)**, mean of the last
10% of steps, with frame time up from $35.8$ to $44$–$48\text{ ms}$. Still
above the $5\%$ target.

Data: `results/2026-12-04_volume_cfl5_rtx4060/` (before) and
`results/2026-12-04_volume_cfl5_density_corr_rtx4060/` (after) (each with raw CSVs, `manifest.json`,
`derived/volume_summary.csv`, `derived/volume_timeseries.csv`).

---

## 2. Volume metric

The proposal defines $E_v = |V_t - V_0| / V_0 \times 100\%$ in a closed
container. FLIP particles carry mass, not volume, so their count never changes;
volume is lost when particles pack more densely than at rest and the region
they fill shrinks. The metric measures that region
(`src/fluid_volume.h`, commits `5e8634b` and `8d6b889`).

### 2.1 Particle-density iso-volume (`fluid_volume`, primary)

1. Splat every particle onto an $80^3$ sample grid with a poly6 kernel of
   radius $R = 0.04$ (about $3$ rest particle spacings), giving a number
   density $n(\mathbf{x})$.
2. Divide by the density a resting fluid would give at the same sample,
   $n_0 K(\mathbf{x})$: $n_0 = N / V_\text{analytic}$ is the rest number
   density and $K$ is the kernel integrated over the part of its support that
   lies inside the container and outside the cube and cone. Without $K$ the
   water touching the floor, walls or obstacles would read at half density.
3. Count the free samples with $\phi = n / (n_0 K) \ge 0.5$, the
   half-density iso-surface a renderer extracts:
   $V_t = (\text{fluid samples}) \cdot h^3$.

The container interior is $[h_g, 1 - h_g]^3$ with $h_g = 1/40$, because the
simulation keeps particles out of its outermost grid cells; $80$ samples per
axis puts those walls on sample faces. $V_0$ is measured with the same
estimator on the initial particles.

**Why this metric.** It measures what the proposal asks for (the space the
water occupies) from the particles alone, so it does not depend on the
simulation's own fluid/air cell flags. It is the same quantity a surface
renderer would show, but without the extra smoothing and the coarse $40^3$
surface grid. A marching-cubes volume of the rendered mesh was the
alternative; it shares the half-density definition but adds the render blur
and grid resolution as error sources.

**Why the old proxy was invalid.** `occupied_cell_volume_loss_percent` caps
each $40^3$ cell at its rest particle count. With $\approx 6$ particles per
cell, random placement alone pushes many cells over the cap, so it read
$15\%$ low before the first step ($V_0 = 0.1077$ vs. $0.1265$ analytic), and
it cannot tell a dense cell from a compressed one.

### 2.2 Settled-layer bound (`column_volume`, cross-check)

For each sample column, the free space from the floor up to the highest
particle centre in the $3 \times 3$ neighbouring columns, plus half the rest
particle spacing. Once the water has settled nothing can lie above that, so
this volume is an upper bound and the loss it implies
(`column_volume_loss_percent`, relative to the analytic $V_0$) is a **lower
bound on the true loss**. During the splash, spray lifts the column tops and
the value goes negative; only the settled values are used.

### 2.3 Validation (`tests/fluid_volume_test.cpp`)

Synthetic particle sets with a known volume, $50{,}000$ particles at rest
density:

| Case | True | Iso metric | Column bound |
| :--- | ---: | ---: | ---: |
| Initial dam block | $0.12650$ | $-1.50\%$ | n/a |
| Resting floor layer, $0.15$ thick, touching all walls and both obstacles | $0.12863$ | $-0.62\%$ | $+3.7\%$ (over, as it must) |

The same layer's particles squeezed into a thinner layer (known loss):

| Layer thickness | True loss | Iso metric loss | Column-bound loss |
| ---: | ---: | ---: | ---: |
| $0.1425$ | $5.2\%$ | $4.7\%$ | $1.4\%$ |
| $0.135$ | $10.4\%$ | $9.2\%$ | $6.6\%$ |
| $0.12$ | $20.5\%$ | $17.7\%$ | $16.6\%$ |
| $0.0975$ | $35.6\%$ | $32.8\%$ | $31.6\%$ |
| $0.075$ | $50.6\%$ | $43.2\%$ | $46.5\%$ |
| $0.0525$ | $65.5\%$ | $58.8\%$ | $61.3\%$ |
| $0.03$ | $80.4\%$ | $67.3\%$ | $76.0\%$ |

Near the $5\%$ criterion the iso metric is within about $1$ point, so it can
decide pass/fail. Its iso level is half the *rest* density, so strongly
compressed water reads too large: both measures **under-report** large losses.
The settled water in this experiment is about $0.03$ thick (Section 4), the
last row, where the bound is the closer of the two. The kernel radius and
sample count matter little at rest density (block $-1.4$ to $-2.9\%$, layer
$-0.3$ to $-2.9\%$ over $R = 0.03$–$0.05$ and $80^3$/$120^3$ samples).

---

## 3. Setup

| Parameter | Value |
| :--- | :--- |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (checked per CSV by `run_gpu_pair.py`) |
| Commit | `8d6b889` (clean tree, recorded in `manifest.json` before the runs) |
| Particles / grid | $50{,}000$ / $40^3$ ($\approx 6.6$ per initial fluid cell) |
| Steps | $1{,}800$ per run ($\approx 117$–$127$ simulated seconds) |
| Target CFL | $5$ (realized mean $3.02$ Standard, $3.34$ ST-FLIP; max $6.40$ / $6.26$) |
| Jacobi iterations | $40$ |
| Solver | 2-layer velocity extrapolation, RK3 grid advection, FLIP $0.98$ |
| Repeats | $3$ per method, alternating order |
| Command | `python tools/run_gpu_pair.py --experiment volume_cfl5_rtx4060 --tag vol_cfl5 --target-cfl 5 --steps 1800 --grid 40 --jacobi 40 --repeats 3` |
| Summary | `python tools/summarize_volume.py results/2026-12-04_volume_cfl5_rtx4060 --sample-every 100` |

The exe predates the validation-message counter (merged later as `3551ee1`),
so these CSVs have no validation columns.

---

## 4. Results

Mean of $3$ repeats (range in brackets).

| Metric | Standard FLIP | ST-FLIP |
| :--- | ---: | ---: |
| $V_0$ (iso metric) | $0.12461$ ($-1.5\%$ vs analytic) | same |
| **Final loss, iso metric** | **$73.24\%$** ($73.17$–$73.32$) | **$74.72\%$** ($74.68$–$74.77$) |
| Mean loss, last $10\%$ of steps | $73.26\%$ | $74.69\%$ |
| Max loss over the run | $73.92\%$ | $74.77\%$ |
| **Final loss, settled-layer lower bound** | **$\ge 79.13\%$** ($79.12$–$79.14$) | **$\ge 81.16\%$** ($80.76$–$81.60$) |
| Mean density ratio in the fluid, final | $3.56$ | $3.68$ |
| First time loss $> 5\%$ | $0.173\text{ s}$ (step 3) | $0.172\text{ s}$ (step 3) |
| Highest particle at the end, $y$ | $0.055$–$0.058$ | $0.053$–$0.058$ |
| Occupied-cell proxy, final (legacy) | $77.6\%$ | $80.2\%$ |
| Mean GPU frame time | $35.8\text{ ms}$ | $35.8\text{ ms}$ |

**Geometry check.** Inside the walls the free floor area is about $0.83$, so
the analytic volume would stand about $0.15$ deep (top near $y \approx 0.17$).
At the end every particle is below $y \approx 0.058$, i.e. within $0.033$ of
the floor at $y = 0.025$: the water occupies at most about a fifth of its
starting volume, which matches the $\ge 79\%$ bound.

### 4.1 When the volume is lost (Standard FLIP, repeat 1)

| Step | Time (s) | dt (s) | Iso loss | Density ratio |
| ---: | ---: | ---: | ---: | ---: |
| 2 | $0.110$ | $0.100$ | $2.6\%$ | $0.98$ |
| 3 | $0.173$ | $0.063$ | $16.2\%$ | $1.13$ |
| 5 | $0.252$ | $0.037$ | $39.8\%$ | $1.57$ |
| 7 | $0.316$ | $0.031$ | $62.7\%$ | $2.46$ |
| 8 | $0.346$ | $0.030$ | $68.2\%$ | $2.82$ |
| 30 | $0.99$ | $0.027$ | $66.4\%$ | $2.65$ |
| 100 | $4.61$ | $0.072$ | $73.7\%$ | $3.54$ |
| 1800 | $127.2$ | | $73.3\%$ | $3.57$ |

The block's lower face reaches the floor at about $0.16\text{ s}$. Within the
next six steps the water packs to nearly three times rest density and stays
there; the rest of the run adds a few points as it settles. ST-FLIP follows
the same curve (`derived/volume_timeseries.csv`). Step 2 uses the $0.1\text{ s}$
dt cap because the particles start at rest.

### 4.2 Standard FLIP vs. ST-FLIP

ST-FLIP ends $1.5$ points worse on the iso metric and $2.0$ points worse on
the bound; the ranges of the three repeats do not overlap, so the difference
is consistent, but it is small next to the loss itself. ST-FLIP also ran at a
higher realized CFL ($3.34$ vs. $3.02$ mean), so this is not a comparison at
equal time step.

---

## 5. Against the proposal

| Criterion | Target | Standard FLIP | ST-FLIP |
| :--- | :--- | :--- | :--- |
| Volume loss $E_v$, closed container | $\le 5\%$ (stretch $\le 2\%$) | **fail**, $73$–$79\%$ | **fail**, $75$–$81\%$ |

---

## 6. Scratch diagnostics (single runs, `results/_scratch/`, not committed)

These short Standard FLIP runs used the same exe, to see what drives the loss.

| Run | Steps | Simulated time | Iso loss at end | Bound at end | Post-projection divergence RMS |
| :--- | ---: | ---: | ---: | ---: | ---: |
| CFL $5$, Jacobi $40$ | $300$ | settled | $73.6\%$ | $\ge 79.3\%$ | $0.22$ |
| CFL $5$, Jacobi $200$ | $300$ | settled | $72.5\%$ | $\ge 79.1\%$ | $0.034$ |
| CFL $5$, Jacobi $1000$ | $300$ | settled | $72.5\%$ | $\ge 79.2\%$ | $0.000025$ |
| CFL $1$, Jacobi $40$ | $600$ | $9.1\text{ s}$ | $71.8\%$ | $\ge 78.8\%$ | |
| CFL $0.5$, Jacobi $40$ | $600$ | $1.8\text{ s}$ (still splashing) | $26.4\%$, rising | n/a | |

- **Not a pressure-convergence problem.** Converging the pressure solve to a
  divergence of $2.5 \times 10^{-5}$ leaves the loss unchanged. The grid
  velocity is divergence-free per cell, but the fluid region is "any cell with
  a particle", so particles can keep packing into fewer cells without the grid
  seeing any divergence.
- **CFL sets how fast, not how much.** At CFL $1$ the loss builds over
  seconds instead of one impact and ends in the same place ($\approx 72\%$).
- **Likely remedy:** a density (volume) correction, which standard FLIP
  solvers use for exactly this: e.g. a pressure source term proportional to
  the local particle over-density, or a particle position correction /
  separation pass after advection. The earlier forward-Euler advection kept a
  thicker layer (top near $y \approx 0.14$ vs. $0.09$ per the Jacobi rerun
  notes), so checking the pre-`f08873a` solver with this metric would show how
  much the RK3 change contributed.

## 7. After: density correction (commit `859b31d`)

`results/2026-12-04_volume_cfl5_density_corr_rtx4060/`: same setup as
Section 3 (50,000 particles, $40^3$, target CFL $5$, $1{,}800$ steps, Jacobi
$40$, 3 repeats per method, RTX 4060), with the density correction on.

**What the correction does.** Each step, after P2G, it computes the
over-density $s = \max(\rho/\rho_0 - 1, 0)$ per fluid cell from the particle
count (smoothed 1-2-1 over the $3\times3\times3$ non-solid neighbourhood),
solves $-\nabla^2 q = s$ with $20$ Jacobi iterations ($q = 0$ in air,
Neumann at solids), and moves every particle by $-\nabla q$, capped at one
cell per step. Velocities are not changed. Both methods use the same
correction. `CG_DENSITY_CORRECTION=0` or the ImGui checkbox turns it off.

| Metric (mean of 3 repeats) | Standard before | Standard after | ST-FLIP before | ST-FLIP after |
| :--- | ---: | ---: | ---: | ---: |
| Volume loss, mean of last 10% of steps | $73.3\%$ | $27.5\%$ | $74.7\%$ | $23.6\%$ |
| Volume loss at step 1,800 (range) | $73.2\%$ | $31.6\%$ ($26.2$–$37.2$) | $74.7\%$ | $24.6\%$ ($22.4$–$26.2$) |
| Settled-layer bound, last 10% | $\ge 79.1\%$ | $\ge 30.2\%$ | $\ge 81.1\%$ | $\ge 26.6\%$ |
| Max loss over the run | $73.9\%$ | $48.6\%$ | $74.8\%$ | $37.0\%$ |
| Final density ratio $\rho/\rho_0$ | $3.56$ | $1.44$ | $3.68$ | $1.32$ |
| Mean GPU frame time | $35.8\text{ ms}$ | $47.8\text{ ms}$ | $35.8\text{ ms}$ | $44.4\text{ ms}$ |
| Density-correction pass | — | $4.75\text{ ms}$ | — | $4.83\text{ ms}$ |
| Mean post-projection divergence RMS | $0.045$ | $2.35$ | $0.040$ | $2.64$ |
| Realized mean CFL | $3.02$ | $4.67$ | $3.34$ | $4.55$ |

- **Loss drops by about two-thirds but still fails the target.** About
  $24$–$28\%$ instead of $73$–$75\%$, against the $\le 5\%$ target. The
  settled-layer bound agrees ($\ge 27$–$30\%$), so the improvement is real and
  not a metric artefact. The water now settles in a layer about three
  sixteenths of the box deep (particles in the bottom three height slices)
  instead of a film in the bottom slice.
- **The step-1,800 value fluctuates** because the corrected pool keeps
  sloshing, so the last-10% mean is the better number. On it, ST-FLIP is now
  about $4$ points *better* than Standard; before, it was $1.5$ points worse.
- **Frame time rises $8$–$12\text{ ms}$ ($+24$–$33\%$).** About $4.8\text{ ms}$ is
  the correction itself; the rest is the thicker pool (more fluid cells and
  more motion). The higher realized CFL is the same effect: the water moves
  more instead of lying flat.
- **Post-projection divergence is about $55\times$ higher.** The 40 pressure
  Jacobi iterations converge much less on the thicker, moving pool. This
  matters for the divergence criterion: compare divergence only between runs
  with the same correction setting.

**What limits it (300-step Standard scratch runs, not committed).** The step
cap is the main lever: half a cell gives $\approx 55\%$, one cell
$\approx 25\%$. More correction iterations, a gain of 2, fluid-only smoothing,
more pressure iterations, and running the correction at the end of the step
(after advection, with its own particle count) each changed the loss by under
$2$ points. Lower CFL helps: CFL $1$ reaches $\approx 15.5\%$, CFL $2$
$\approx 21\%$. The remaining loss looks like the per-step compression that
a capped, position-only correction cannot fully undo. Options to go further:
a density source term in the pressure solve (so velocities stop compressing
the fluid), more correction passes per step, or a lower target CFL.
