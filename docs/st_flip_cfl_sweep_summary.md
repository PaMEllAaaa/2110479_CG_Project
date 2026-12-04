# CFL Sweep: Standard FLIP vs ST-FLIP (RTX 4060)

**Date:** 2026-12-04/05
**Data:** `results/2026-12-04_cfl_sweep_rtx4060/` (20 runs, commit `999b8cc`)
**Derived:** `results/2026-12-04_cfl_sweep_rtx4060/derived/` (`cfl_sweep_runs.csv`,
`cfl_sweep_summary.csv`, `cfl_dt_vs_volume.svg`, `cfl_dt_vs_frame_time.svg`,
`speedup_costs.csv`, `speedup_summary.csv`)

## 1. Setup

| Setting | Value |
| :-- | :-- |
| Scene | 3D dam break with cube and cone, 1×1×1 domain |
| Particles / grid | 50,000 / 40³ |
| Steps per run | 1,800 (30–106 simulated seconds depending on CFL and method) |
| Pressure solve | 40 Jacobi iterations |
| Density correction | ON (default since `859b31d`) |
| Target CFL | 1, 2, 5, 8, 10 |
| Repeats | 2 per method and CFL, alternating method order |
| Device | NVIDIA GeForce RTX 4060 Laptop GPU |

Command:

```powershell
python tools\run_gpu_pair.py --experiment cfl_sweep_rtx4060 --tag cfl_sweep --target-cfl 1 2 5 8 10 --steps 1800 --grid 40 --jacobi 40 --particles 50000 --repeats 2 --keep-going
```

Analysis:

```powershell
python tools\analyze_cfl_sweep.py results\2026-12-04_cfl_sweep_rtx4060
python tools\analyze_speedup.py results\2026-12-04_cfl_sweep_rtx4060
```

## 2. Stability and volume loss

"Stable" (see `tools/benchmark_runs.py`): every step written, all values
finite, max particle speed < 10 m/s, no particle outside the grid, ≤ 0.5% of
particles inside obstacles. Volume loss is the particle-density metric;
"at 3 s" is the dam-break phase, "tail" is the mean of the last 10% of steps
(settled water). Means of 2 repeats.

| Target CFL | Method | Stable | Realized mean / P95 CFL | Mean dt, first 3 s (s) | Loss at 3 s | Tail loss (min–max) | Mean GPU step (ms) |
| --: | :-- | :-: | --: | --: | --: | --: | --: |
| 1 | Standard | 2/2 | 0.88 / 1.00 | 0.0074 | 13.8% | 14.3% (14.2–14.5) | 39.5 |
| 1 | ST-FLIP | 2/2 | 0.86 / 1.04 | 0.0070 | 13.0% | 16.4% (16.4–16.5) | 40.7 |
| 2 | Standard | 2/2 | 1.74 / 2.08 | 0.0148 | 21.3% | 21.1% (20.9–21.3) | 41.0 |
| 2 | ST-FLIP | 2/2 | 1.72 / 2.11 | 0.0146 | 20.8% | 21.2% (21.1–21.3) | 41.6 |
| 5 | Standard | 2/2 | 4.68 / 5.37 | 0.0332 | 29.3% | 27.1% (25.5–28.8) | 48.1 |
| 5 | ST-FLIP | 2/2 | 4.55 / 5.40 | 0.0324 | 28.0% | 23.3% (23.2–23.3) | 44.0 |
| 8 | Standard | 2/2 | 7.31 / 8.23 | 0.0411 | 54.0% | 57.8% (56.9–58.8) | 57.4 |
| 8 | ST-FLIP | 2/2 | 7.39 / 8.50 | 0.0444 | 32.4% | 27.4% (27.2–27.6) | 47.6 |
| 10 | Standard | 2/2 | 8.66 / 9.46 | 0.0508 | 69.5% | 71.8% (71.5–72.0) | 64.8 |
| 10 | ST-FLIP | 2/2 | 9.28 / 10.5 | 0.0484 | 31.8% | 31.9% (31.4–32.4) | 51.1 |

* **Max stable target CFL: 10 for both methods** (every repeat at every CFL
  passed). This meets C3 (≥ 5) and the ≥ 10 stretch goal for both.
* **Max CFL within 5% volume loss: none** for either method (C4 stays a fail;
  even CFL 1 loses 13–16%).
* Up to CFL 5 the two methods lose about the same volume (ST-FLIP 4 points
  better at CFL 5, 2 points worse at CFL 1). Above CFL 5 they split: Standard
  FLIP jumps to 58% at CFL 8 and 72% at CFL 10, while ST-FLIP rises only to
  27% and 32%. **ST-FLIP's rate-stability advantage shows up in volume
  preservation at large time steps, not in blow-up resistance**, since
  neither method blows up.
* Repeats agree closely (tail loss within 0.3–3.3 points).
* Vulkan validation: all 20 runs report `validation_errors=0,
  validation_warnings=0` (one loader `general_message` each, the OBS hook
  duplicate-layer notice).

Rate-stability curves (both in `derived/`):

* `cfl_dt_vs_volume.svg`: mean dt in the first 3 s vs volume loss at 3 s.
* `cfl_dt_vs_frame_time.svg`: mean dt vs mean GPU step time.

## 3. Why Standard FLIP gets slower per step at high CFL

Per-pass GPU means (repeat 1, steps 100–1,800):

| Pass (ms) | Std CFL 1 | ST CFL 1 | Std CFL 10 | ST CFL 10 |
| :-- | --: | --: | --: | --: |
| P2G | 6.7 | 7.6 | **33.8** | 17.8 |
| Grid operations | 8.3 | 8.3 | 8.3 | 8.2 |
| Pressure solve | 6.9 | 6.9 | 6.8 | 6.8 |
| Projection | 5.0 | 5.0 | 5.1 | 5.0 |
| G2P | 2.8 | 2.8 | 1.6 | 2.5 |
| Advection | 5.6 | 5.6 | 5.0 | 7.0 |
| Density correction | 4.9 | 4.9 | 4.7 | 4.8 |

Only P2G changes much. P2G is a gather whose cost grows with the number of
particles per cell, and Standard FLIP at CFL 10 has packed its particles into
about a quarter of the original volume (72% loss), so each cell holds about
four times as many particles. The extra frame time is a consequence of the
compression, not a property of the method.

## 4. Speedup per simulated second (C5)

Cost = GPU ms per simulated second over the dam-break phase. Two estimates:

* **Window (`analyze_speedup.py`):** sum of GPU step times over the first 3
  simulated seconds. At CFL ≥ 8 the window holds only about 60 steps, and the
  first 15–60 steps of each run execute about 5× faster than the rest (every
  pass, including the fixed-size pressure solve, drops from ≈ 9 ms to ≈ 50 ms
  per step at once: a GPU clock/power-state change, see Section 5). That makes
  this estimate noisy (ST-FLIP CFL 10: 229 vs 815 ms/s between repeats).
* **Steady state:** mean GPU step over the whole run ÷ mean dt in the first
  3 s. Uses all 1,800 steps of timing, so it is the more reliable number.

| Comparison | Steady-state GPU speedup | Window GPU speedup (range) | Volume loss, tail (Std / ST) |
| :-- | --: | --: | :-- |
| ST-FLIP CFL 10 vs Standard CFL 10 (both at max stable CFL: the proposal's definition) | **1.21×** | 1.60× (0.89–4.14) | 71.8% / 31.9% |
| ST-FLIP CFL 8 vs Standard CFL 5 (similar volume loss, ≈ 27%) | 1.35× | 1.46× (1.31–1.63) | 27.1% / 27.4% |
| ST-FLIP CFL 10 vs Standard CFL 2 | 2.62× | 4.83× (3.01–11.3) | 21.1% / 31.9% |
| ST-FLIP CFL 10 vs Standard CFL 1 | 5.02× | 9.79× (6.14–22.8) | 14.3% / 31.9% |
| Same CFL, ST-FLIP vs Standard, CFL 1 / 2 / 5 | 0.91× / 0.97× / 1.07× | – | – |

**C5 (≥ 3×) fails** under the proposal's definition: Standard FLIP is itself
stable at CFL 10, so ST-FLIP can only win through cheaper steps, about 1.2×.
The ≥ 3× figures appear only against Standard at CFL 1–2, which is not
Standard's max stable CFL. The more defensible claim is about quality per
cost: at CFL 10, ST-FLIP is 1.2× cheaper per simulated second *and* keeps
more than twice as much water (32% vs 72% loss); matching Standard's CFL-5
volume loss, ST-FLIP runs at CFL 8 for 1.35× less GPU time.

Host wall time is not used: it includes the per-step metric readback and is
3–6× the GPU time with large run-to-run variation.

## 5. Caveat: absolute frame times are measured at low GPU clocks

In every run the first few dozen steps take ≈ 9 ms, then every pass slows
down by about 5× together (pressure solve 1.0 → 6.8 ms for the same 40
iterations on the same grid). That pattern points to the GPU clocking down,
most likely because the benchmark is CPU-bound (host time is 3–6× GPU time,
mostly the per-step volume metric), so the GPU sits idle between steps and the
driver lowers its clocks. Ratios between methods stay comparable because both
run under the same conditions, but the absolute 40–65 ms step times here (and
in the Jacobi and volume studies) likely overstate the real-time cost. For the
1080p frame-time criterion (C1), measure in preview mode, where the GPU is
kept busy, or compute the volume metric only every N steps.

**Confirmed 2026-12-05:** in the 1080p preview the same configuration runs at
7.9 ms per frame for both methods with the GPU held at 2.5 GHz (P0), and the
pressure solve takes 1.0 ms, matching these first fast steps. See
`docs/st_flip_density_and_1080p_summary.md` Section 2.

## 6. Summary against the proposal

| Criterion | Target | Standard FLIP | ST-FLIP | Status |
| :-- | :-- | :-- | :-- | :-: |
| C3 Max stable CFL | ≥ 5 (stretch ≥ 10) | 10 | 10 | **Pass** (stretch met by both) |
| C4 Volume loss | ≤ 5% | 14–72% (CFL 1–10) | 16–32% (CFL 1–10) | **Fail** |
| C5 Speedup | ≥ 3× | baseline | 1.21× at CFL 10 vs 10 | **Fail** |
| C6 Validation errors | 0 | 0 (10 runs) | 0 (10 runs) | **Pass** |
