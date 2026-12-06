# Proposal Metrics: Kinetic-Energy Loss, Particle Throughput, Memory Bandwidth (RTX 4060)

**Date:** 2026-12-05
**Data:** `results/2026-12-05_energy_cfl_sweep_rtx4060/`, `results/2026-12-05_energy_ref_rtx4060/` (energy);
`results/2026-12-05_particle_sweep_rtx4060/derived/particle_sweep_throughput.csv` (throughput, bandwidth)
**Analysis:** `tools/summarize_energy.py`, `tools/summarize_throughput.py`, `tools/bandwidth_model.py`

The proposal lists three metrics that had no measurement yet: kinetic-energy
loss (accuracy and stability), particle throughput in Mparticles/s, and memory
bandwidth in the automated CSV export. VRAM is a measured metric with no
target (Section 5). None of these has a pass/fail target; they are reported
for both methods.

## 1. What the CSVs now export

Build: `src/particle_preview.cpp` (uncommitted on top of `2dff938`). New columns:

| Column | Mode | Meaning |
| :-- | :-- | :-- |
| `kinetic_energy`, `potential_energy`, `mechanical_energy` | `--benchmark` | mean per particle, per unit mass (J/kg); potential measured from the floor (top of the one-cell wall) |
| `kinetic_energy_loss_percent` | `--benchmark` | $(E_0 - PE - KE)/(E_0 - PE)$: share of the potential energy released so far that is not kinetic energy now; `NA` until 0.1% of $E_0$ is released |
| `mechanical_energy_loss_percent` | `--benchmark` | $(E_0 - KE - PE)/E_0$ |
| `particle_throughput_Mparticles_per_s` | both | particles / GPU frame time |
| `effective_bandwidth_GBps` | both | modelled bytes of one step / GPU time of the simulation passes |
| `<group>_effective_GBps` | both | the same per pass group (p2g, grid_operations, pressure_solve, projection, g2p, advection, density_correction) |

A new `# bandwidth_model=footprint-v2,model_step_bytes=...` header line gives
the byte model of the run, total, per heap and per group. The benchmark CSV
header also records `energy_e0` and `energy_pe0`. The old
`estimated_memory_bandwidth_GBps` column (a per-particle constant that assumed
54 gather visits and ignored density correction and extrapolation) is gone.

## 2. Memory-bandwidth model

Vulkan has no portable memory counters, so bandwidth is modelled:
effective bandwidth = bytes a pass must touch / its GPU time. Each dispatch
counts the footprint of the buffers it binds: an element read counts once,
written once, read-modify-write twice; a particle access counts the whole
32-byte struct (one memory sector). Repeated reads inside one dispatch (the
26–27 neighbour bins each P2G gather cell walks, the RK3 sub-steps of
advection) are served by the caches and not counted. The numbers are
therefore a **lower bound** on the rate the kernels move data, and they are
not DRAM traffic. `tools/bandwidth_model.py` and `stepTrafficModel()` in the
app implement the same model; a 60-step check run's header (149.20 MB per step at
50k) matches the Python value. Version footprint-v2 (after review) counts
`grid_weights` in `grid_normalize` as read-modify-write, since the pass
rewrites the `.w` phase weight, and `cell_type` there as write-only; that
adds 12 B per cell (0.77 MB per step at 40³) to footprint-v1. CSVs written
before the change carry `footprint-v1` in their header.

Per step at 40³, Jacobi 40, density correction on:

| Particles | Bytes per step | in host-visible (system RAM) buffers | in VRAM buffers |
| --: | --: | --: | --: |
| 50k | 149 MB | 146 MB | 3.0 MB |
| 100k | 164 MB | 159 MB | 5.0 MB |
| 250k | 208 MB | 197 MB | 11.0 MB |
| 500k | 282 MB | 261 MB | 21.0 MB |

The fixed 135 MB is the grid passes (Jacobi alone is 82 MB: 40 iterations ×
32 B × 64,000 cells); each particle adds about 296 B.

Hardware reference: RTX 4060 Laptop, 128-bit GDDR6 at 16 Gbps = 256 GB/s
VRAM, 32 MB L2, PCIe 4.0 ×8 (≈ 15.8 GB/s per direction; `nvidia-smi` reports
max gen 4, width 8 on this laptop).

## 3. Particle throughput and effective bandwidth (1080p preview)

Computed from the particle-count sweep (`--benchmark-preview`, fixed dt 1/60,
40³, Jacobi 40, density correction on, GPU at P0 2.5 GHz), whose CSVs predate
the new columns, using the mean pass times:
`python tools/summarize_throughput.py results/2026-12-05_particle_sweep_rtx4060`.

| Particles | Throughput, Std / ST (Mparticles/s, whole frame) | Throughput, simulation passes only | Effective bandwidth, Std / ST (GB/s) |
| --: | --: | --: | --: |
| 50k | 6.42 / 6.30 | 6.56 / 6.43 | 19.6 / 19.2 |
| 100k | 10.56 / 10.48 | 10.77 / 10.69 | 17.7 / 17.5 |
| 250k | 17.43 / 17.16 | 17.73 / 17.45 | 14.8 / 14.5 |
| 500k | 20.19 / 20.34 | 20.46 / 20.62 | 11.6 / 11.6 |

Per pass group, Standard (ST-FLIP is within 2.5 GB/s of these in every cell):

| Particles | P2G | Grid ops | Pressure (Jacobi) | Projection + extrap. | G2P | Advection | Density corr. |
| --: | --: | --: | --: | --: | --: | --: | --: |
| 50k | 7.3 | 3.7 | 83.1 | 13.3 | 16.3 | 6.3 | 33.5 |
| 100k | 7.5 | 3.9 | 83.0 | 12.4 | 15.0 | 6.0 | 30.6 |
| 250k | 6.7 | 4.1 | 83.1 | 14.4 | 15.0 | 6.3 | 27.5 |
| 500k | 4.9 | 4.2 | 87.6 | 15.1 | 15.4 | 7.0 | 27.0 |

- **Throughput grows with particle count** (6.4 → 20 Mparticles/s) because the
  ~5.7 ms of grid work is fixed; it flattens above 250k as per-particle passes
  take over. Both methods are the same within 2%.
- **Effective bandwidth falls** from 19.6 to 11.6 GB/s as the share of
  particle passes grows, and every figure is far below the 256 GB/s of VRAM.
  The simulation is not VRAM-bandwidth bound.
- **The grid passes run from L2.** Jacobi reaches 83–88 GB/s on buffers that
  live in *system RAM*, more than five times the PCIe link, which is only
  possible because the 64,000-cell grid (about 2 MB per pass) stays in the
  32 MB L2 between iterations. Grid clear and normalize, which write
  host-visible buffers, reach only 3.7–4.2 GB/s.
- **The particle passes run at PCIe speed.** G2P (15–16 GB/s, reads and
  writes) runs at about the PCIe 4.0 ×8 rate; P2G (5–7.5 GB/s, falling to 4.9 at 500k) and advection
  (6–7 GB/s) are below it. All three read and write the particle buffer,
  which is in system RAM (Section 5.7 of the report). This is direct evidence
  for moving the particle buffer to device-local memory.
- **Check of the new columns.** A 600-frame `--benchmark-preview` run per
  method at 50k with the new build (`results/_scratch/metrics/`, not kept)
  exported 6.81 / 6.78 Mparticles/s and 20.7 / 20.6 GB/s (Standard / ST; 20.8 / 20.7 under footprint-v2),
  Jacobi 82.9 GB/s, G2P 17.2 / 17.4 GB/s, P2G 7.5 / 7.6 GB/s, in line with
  the values computed from the sweep.
- **Benchmark mode is not comparable.** In `--benchmark` the GPU clocks down
  between steps (memory clock 405 MHz, PCIe gen 1 at idle), so the same
  columns there read about 5× lower. Use the preview numbers.

## 4. Kinetic-energy loss (dam break, CFL 1–10)

### 4.1 Setup

`--benchmark` dam break, 50k particles, 40³, Jacobi 40, density correction
ON, target CFL 1/2/5/8/10, 2 repeats per method (20 runs), step counts chosen
so every run reaches about 2.2 simulated seconds (420/220/120/120/120 steps).
Reference: Standard FLIP at target CFL 0.25, 1 run, 1,400 steps (1.98 s).
Build: commit `5336496` plus the uncommitted metric columns (no simulation
change). All 21 runs: every step written, 0 validation errors and warnings.

```powershell
python tools\run_gpu_pair.py --experiment energy_cfl_sweep_rtx4060 --tag energy --target-cfl 1 2 5 8 10 --steps 420 220 120 120 120 --grid 40 --jacobi 40 --particles 50000 --repeats 2 --keep-going
python tools\run_gpu_pair.py --experiment energy_ref_rtx4060 --tag energy_ref --methods standard --target-cfl 0.25 --steps 1400 --grid 40 --jacobi 40 --particles 50000 --repeats 1
python tools\summarize_energy.py results\2026-12-05_energy_cfl_sweep_rtx4060 --reference results\2026-12-05_energy_ref_rtx4060\raw\gpu_energy_ref_r1_standard.csv
```

The metric is the share of released potential energy that is not kinetic
energy, $(E_0 - PE - KE)/(E_0 - PE)$ (Section 1). The dam block starts 0.095
above the floor, so it falls freely until about 0.12–0.14 s; an ideal
integrator keeps the loss at 0 in that phase. After the impact real water
also dissipates most of its energy, so later values are compared between
methods and with the small-step reference, not with 0.

### 4.2 Results (mean of 2 repeats; repeats agree within 0.3 points except Standard CFL 8 at 0.5 s, 7.2 points)

| Target CFL | Method | KE loss, free fall (≈ 0.11 s) | KE loss 0.25 s | KE loss 0.5 s | KE loss 1 s | Excess over ref. at 0.5 s / 1 s | Mechanical-energy loss at 1 s | Peak KE / $E_0$ |
| --: | :-- | --: | --: | --: | --: | --: | --: | --: |
| 0.25 | Reference (Std) | 7.9% | 38.1% | 68.2% | 82.6% | – | 56.3% | 39.0% |
| 1 | Standard | 20.0% | 36.8% | 71.5% | 80.2% | +3.3 / −2.4 | 58.4% | 40.6% |
| 1 | ST-FLIP | 23.9% | 31.3% | 67.5% | 77.9% | −0.7 / −4.7 | 56.0% | 44.2% |
| 2 | Standard | 31.0% | 36.9% | 76.6% | 85.9% | +8.5 / +3.3 | 68.0% | 43.1% |
| 2 | ST-FLIP | 31.0% | 34.7% | 74.4% | 84.0% | +6.2 / +1.4 | 65.6% | 44.4% |
| 5 | Standard | 45.0% | 36.3% | 78.6% | 87.4% | +10.4 / +4.8 | 73.8% | 49.2% |
| 5 | ST-FLIP | 44.6% | 35.9% | 76.5% | 85.7% | +8.3 / +3.1 | 71.7% | 49.2% |
| 8 | Standard | 45.0% | 32.2% | 74.1% | 80.5% | +5.9 / −2.1 | 70.1% | 56.9% |
| 8 | ST-FLIP | 44.6% | 31.7% | 67.3% | 79.9% | −0.9 / −2.7 | 67.7% | 55.0% |
| 10 | Standard | 45.0% | 31.6% | 57.9% | 78.8% | −10.3 / −3.8 | 69.6% | 62.0% |
| 10 | ST-FLIP | 44.6% | 29.5% | 61.2% | 73.8% | −7.0 / −8.8 | 63.7% | 61.4% |

Free-fall values are the last step at or before 0.13 s (r1; r2 is the same).
Data: `derived/energy_summary.csv`, `energy_runs.csv`, `energy_timeseries.csv`,
`energy_ke_loss.svg`.

### 4.3 Findings

- **Free fall exposes the time-integration loss.** Before the impact the loss
  is purely numerical, and it depends only on the step size: 8% at CFL 0.25
  (21 steps), 20–24% at CFL 1, 31% at CFL 2 and 45% at CFL ≥ 5, where the
  first 0.11 s is only two steps (0.01 s, then the 0.1 s cap). Gravity is
  added to the grid velocity before advection, so each step lowers the water
  by $g\,\Delta t^2$ but gives it only $\tfrac12 g^2\Delta t^2$ of kinetic
  energy; with few steps a large share of the released energy is never
  kinetic. The two methods match at CFL ≥ 2 (same steps), as expected, since
  ST-FLIP changes the transfer, not the force integration; at CFL 1 they
  took 5 and 6 steps to 0.13 s, hence 20.0% vs 23.9%.
- **Up to CFL 5, larger steps damp more, and ST-FLIP damps slightly less.**
  At 0.5 s the loss grows from 68% (reference) to 72/77/79% for Standard at
  CFL 1/2/5; ST-FLIP is 2–4 points lower at every CFL ≤ 5 (68/74/77%), and
  2.1–2.4 points lower in mechanical-energy loss at 1 s. The ST-FLIP
  advantage is small but consistent across both repeats.
- **Above CFL 5 the metric is confounded by volume loss.** At CFL 8–10 the
  compressed water sinks into a thinner layer (Section 5.3 of the report:
  58–72% volume loss for Standard), which releases extra potential energy;
  peak kinetic energy rises from 39% of $E_0$ (reference) to 62%. The loss
  then reads lower than the reference, which is not less damping, so
  CFL 8–10 values should not be read as an improvement.
- **After 1 s both methods have dissipated 74–87% of the released energy**
  at every CFL, against 83% for the reference: most of the energy is lost at
  the floor impact, as in a real dam break, and the larger steps add at
  most about 5 points on top of it by 1 s (up to 10 points at 0.5 s) in the
  CFL ≤ 5 range.
- No proposal target exists for this metric. In short, FLIP 0.98 with RK3
  advection loses little extra energy to grid damping; the largest numerical
  loss is the first-order force integration at large steps.

### 4.4 Limits

- One reference run; its spread is not measured (the sweep repeats agree
  within 0.3 points).
- Benchmark mode, so the throughput and bandwidth columns of these runs are
  clock-down values (about 1.3–1.6 Mparticles/s and 3.7–4.7 GB/s) and are not
  reported as results.
- ST-FLIP particles carry a time residual, so their positions are not all at
  the same simulated time; the effect on the energy is small (residual below
  one step) but not removed.
- The energy is per unit mass with equal particle masses; the density
  correction moves particles without changing velocity, which changes
  potential energy and is counted in the loss.

## 5. VRAM

VRAM is a metric in the proposal, without a target. The measured values
(report Section 5.7, `docs/st_flip_particle_sweep_summary.md`) are 75.3 MiB of
app device-local memory at 50k and 83.9 MiB at 500k (52 B per particle plus a
fixed 74 MiB, mostly the surface-mesh buffer), and under 0.3 GiB for the
whole process. Both methods use the same amount.
