# Results

Raw benchmark data, one folder per experiment.

```
results/
  <YYYY-MM-DD>_<experiment>/
    manifest.json   commit, dirty state, device, command, parameters, file list
    raw/            CSVs exactly as the benchmark wrote them; never edit by hand
    derived/        files computed from raw/ (e.g. *_density_profile_error.csv)
  legacy/           older ad-hoc runs; local only, git-ignored
  _scratch/         throwaway runs; git-ignored
```

| Folder | Contents |
| --- | --- |
| `2026-12-05_energy_cfl_sweep_rtx4060/` | Kinetic-energy loss: `--benchmark` dam break with the energy columns, target CFL 1/2/5/8/10 with 420/220/120/120/120 steps (about 2.2 simulated seconds each), Standard vs ST-FLIP, 2 repeats, 50k particles, 40^3 grid, Jacobi 40, density correction on, RTX 4060 Laptop, commit `5336496` plus uncommitted metric columns in `src/particle_preview.cpp` (see `manifest.json`). `derived/` from `tools/summarize_energy.py`. Summary: `docs/st_flip_metrics_summary.md`. |
| `2026-12-05_energy_ref_rtx4060/` | Reference for the row above: Standard FLIP at target CFL 0.25, 1 run, 1,400 steps (1.98 s), same build. |
| `2026-12-05_particle_sweep_rtx4060/` | Particle-count sweep (Ablation 3) and GPU memory: `--benchmark-preview` at 1920x1080, 50k/100k/250k/500k particles, Standard vs ST-FLIP, 3 repeats x 1,800 frames (6 at 500k), 40^3 grid, Jacobi 40, density correction on, RTX 4060 Laptop, commit `cd6d79a` plus uncommitted memory reporting in `src/particle_preview.cpp` (see `manifest.json`). Memory is in each CSV's `# vram_*` line. `raw/gpu_clocks*.csv` is the `nvidia-smi` log. `derived/` from `tools/summarize_particle_sweep.py`; `derived/particle_sweep_throughput.csv` (throughput, effective bandwidth) from `tools/summarize_throughput.py`. Summary: `docs/st_flip_particle_sweep_summary.md`, `docs/st_flip_metrics_summary.md`. |
| `2026-12-05_preview_1080p_rtx4060/` | 1080p frame time in `--benchmark-preview` (visible 1920x1080 window, fixed dt 1/60, surface rendering), Standard vs ST-FLIP, 3 repeats x 3,600 frames (plus a first pass of 3 x 600), 50k particles, 40^3 grid, Jacobi 40, density correction on, RTX 4060 Laptop, same build as the CFL sweep. `raw/gpu_clocks*.csv` is the `nvidia-smi` clock log. `derived/` from `tools/summarize_preview.py`. Summary: `docs/st_flip_density_and_1080p_summary.md`. |
| `2026-12-05_density_ref_rtx4060/` | Low-CFL reference: Standard FLIP at target CFL 0.25, 2 repeats, 1,800 steps (3.35 s), otherwise as the CFL sweep, commit `4c62f93` (same build). `derived/` holds the slice-density error of every CFL-sweep run against it, from `tools/compare_density_to_reference.py` and `tools/density_error_by_phase.py`. Summary: `docs/st_flip_density_and_1080p_summary.md`. |
| `2026-12-04_cfl_sweep_rtx4060/` | CFL sweep, target CFL 1/2/5/8/10, Standard vs ST-FLIP, 2 repeats, 50k particles, 40^3 grid, 1,800 steps, Jacobi 40, density correction on, RTX 4060 Laptop, commit `999b8cc`. `derived/` from `tools/analyze_cfl_sweep.py` and `tools/analyze_speedup.py`. Summary: `docs/st_flip_cfl_sweep_summary.md`. |
| `2026-12-04_volume_cfl5_density_corr_rtx4060/` | Same as the row below with the density correction on (commit `859b31d`): the "after" for the volume-loss comparison. `derived/` from `tools/summarize_volume.py`. Summary: `docs/st_flip_volume_experiment_summary.md` Section 7. |
| `2026-12-04_volume_cfl5_rtx4060/` | Volume loss, Standard vs ST-FLIP, 3 repeats, 50k particles, 40^3 grid, target CFL 5, 1,800 steps, Jacobi 40, RTX 4060 Laptop, commit `8d6b889`. `derived/` from `tools/summarize_volume.py`. Summary: `docs/st_flip_volume_experiment_summary.md`. |
| `2026-12-04_jacobi_rtx4060/` | Jacobi 20/40/50/100 sweep, Standard vs ST-FLIP, 3 repeats, 50k particles, 40^3 grid, target CFL 5, 600 steps, RTX 4060 Laptop. Summary: `docs/st_flip_jacobi_experiment_summary.md`. |

`legacy/2026-12-02_03/` holds ad-hoc runs from before the RK3 solver change
(commit `f08873a`), with mixed grids, CFL targets and devices. It is not
comparable with the experiments above, so it is kept on disk but not
committed.

## Running a new experiment

GPU pairs (Standard and ST-FLIP, alternating order) write straight into a new
experiment folder and record the manifest automatically:

```powershell
python tools\run_gpu_pair.py --experiment cfl01_grid40 --tag cfl01 --target-cfl 0.1 --grid 40 --jacobi 40 --repeats 3
make.bat bench-pair-gpu 50000 600 0.1 cfl01_grid40 40 40 3
```

The first command creates
`results/<today>_cfl01_grid40/raw/gpu_cfl01_r{1..3}_{standard,st-flip}.csv`
and `manifest.json`; `make.bat` uses its tag argument as both the folder name
and the file prefix. The script refuses to reuse a folder that already has
CSVs, and records the commit *before* the runs start, so commit your code
first; uncommitted changes are listed under `git.dirty_files`.

For other benchmarks (`make.bat bench-flow`, `bench-cpu`, `bench-preview`),
write CSVs into `results/<date>_<name>/raw/` yourself, then build the manifest:

```powershell
python tools\results_manifest.py results\2026-12-05_cpu_baseline --param grid=40 --note "why this run exists"
```

Density-profile comparisons of files in `raw/` go to `derived/` by default:

```powershell
python tools\compare_density_profiles.py results\<exp>\raw\gpu_x_r1_standard.csv results\<exp>\raw\gpu_x_r1_st-flip.csv
python tools\results_manifest.py results\<exp>
```

Re-running `results_manifest.py` on a folder keeps its existing commit, notes
and parameters and refreshes the file list.

## CFL sweep, density reference and speedup

`run_gpu_pair.py` takes several `--target-cfl` values (files become
`gpu_<tag>_cfl<value>_r<N>_<method>.csv`, with `0.25` written as `0p25`),
`--methods standard` to run one method only, and `--keep-going` to record a
crashed run in `manifest.json` (`params.failed_runs`) and carry on:

```powershell
python tools
un_gpu_pair.py --experiment cfl_sweep_rtx4060 --tag sweep --target-cfl 1 2 5 8 10 --steps 600 --grid 40 --jacobi 40 --repeats 3 --keep-going
python tools
un_gpu_pair.py --experiment density_ref_rtx4060 --tag ref --methods standard --target-cfl 0.25 --steps 1800 --grid 40 --jacobi 40 --repeats 2
```

The analysis scripts write to the experiment's `derived/` folder (or `--out`)
and print Markdown tables:

| Script | Output |
| --- | --- |
| `tools/analyze_cfl_sweep.py <exp>` | `cfl_sweep_runs.csv`, `cfl_sweep_summary.csv`, `cfl_dt_vs_volume.svg`, `cfl_dt_vs_frame_time.svg`; max stable CFL and max CFL within 5% volume loss per method |
| `tools/compare_density_to_reference.py --reference <ref r1> --reference <ref r2> <exp>` | `density_vs_reference_runs.csv`, `density_vs_reference_summary.csv`, per-run series in `density_vs_reference/`; noise floor from the extra reference repeats |
| `tools/analyze_speedup.py <exp>` | `speedup_costs.csv`, `speedup_summary.csv`; ms per simulated second (host and GPU), ST-FLIP at its max stable CFL vs Standard at its max stable CFL, or `--candidate-cfl` / `--baseline-cfl` |

All three compare the first 3 simulated seconds by default (`--window`),
because after the dam break settles dt is capped at 0.1 s at every CFL. The
stability rules and other definitions are in each script's docstring and in
`docs/st_flip_experimental_log.md`, Section 10. Volume columns need CSVs
written after commit `8d6b889` (`5e8634b` treated the one-cell solid walls as
fluid space and under-reads settled loss); older CSVs show `n/a`. Run the scripts after
all runs have finished: a run that is still being written counts as stopped
early.

## Size

CSVs are plain text in git (the largest is about 0.5 MB, a 24-run sweep about
6 MB). `.gitattributes` fixes their line endings to LF and hides them from
diffs. Zip archives are ignored: they duplicate `raw/` and add a new binary
blob to history on every rerun. Consider Git LFS only if a single experiment
grows past roughly 50 MB.
