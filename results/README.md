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

## Size

CSVs are plain text in git (the largest is about 0.5 MB, a 24-run sweep about
6 MB). `.gitattributes` fixes their line endings to LF and hides them from
diffs. Zip archives are ignored: they duplicate `raw/` and add a new binary
blob to history on every rerun. Consider Git LFS only if a single experiment
grows past roughly 50 MB.
