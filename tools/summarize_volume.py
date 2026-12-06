"""Summarise particle-density volume loss for one GPU experiment folder.

Reads results/<exp>/raw/gpu_*_r<N>_<method>.csv (written by
run_gpu_pair.py with the fluid_volume and column_volume columns, commit
8d6b889 or later), and writes

  derived/volume_summary.csv     one row per run
  derived/volume_timeseries.csv  per-method mean loss at fixed steps

then prints a Markdown table of per-method means across repeats.
"""

import argparse
import csv
import re
import statistics
from pathlib import Path

RUN_NAME = re.compile(r"gpu_(?P<tag>.+)_r(?P<repeat>\d+)_(?P<method>[a-z-]+)\.csv$")
LOSS_THRESHOLD = 5.0


def read_run(path):
    header = {}
    rows = []
    with path.open(encoding="utf-8") as handle:
        lines = [line for line in handle]
    for line in lines:
        if line.startswith("#"):
            for item in line[1:].strip().split(","):
                if "=" in item:
                    key, value = item.split("=", 1)
                    header[key.strip()] = value.strip()
    reader = csv.DictReader(line for line in lines if not line.startswith("#"))
    for row in reader:
        rows.append(row)
    if not rows or "column_volume_loss_percent" not in rows[0]:
        raise SystemExit(f"{path} has no fluid_volume/column_volume columns "
                         "(made before commit 8d6b889)")
    return header, rows


def summarise(path):
    match = RUN_NAME.search(path.name)
    if not match:
        raise SystemExit(f"Unexpected file name: {path.name}")
    header, rows = read_run(path)
    loss = [float(r["fluid_volume_loss_percent"]) for r in rows]
    cfl = [float(r["cfl"]) for r in rows]
    tail = loss[-max(1, len(loss) // 10):]
    first_over = next(
        (float(r["simulation_time_sec"]) for r, v in zip(rows, loss)
         if v > LOSS_THRESHOLD), None)
    v0 = float(header["fluid_volume_v0"])
    analytic = float(header["analytic_initial_volume"])
    return {
        "file": path.name,
        "method": match["method"],
        "repeat": int(match["repeat"]),
        "steps": len(rows),
        "simulated_time_sec": float(rows[-1]["simulation_time_sec"]),
        "mean_cfl": statistics.fmean(cfl),
        "max_cfl": max(cfl),
        "steps_cfl_over_5": sum(c > 5.0 for c in cfl),
        "fluid_volume_v0": v0,
        "v0_vs_analytic_percent": 100.0 * (v0 - analytic) / analytic,
        "final_fluid_volume": float(rows[-1]["fluid_volume"]),
        "final_loss_percent": loss[-1],
        "last10pct_mean_loss_percent": statistics.fmean(tail),
        "max_loss_percent": max(loss),
        "mean_loss_percent": statistics.fmean(loss),
        "first_time_loss_over_5pct_sec": first_over,
        "final_density_ratio": float(rows[-1]["fluid_density_ratio"]),
        "final_column_volume": float(rows[-1]["column_volume"]),
        "final_column_loss_percent": float(
            rows[-1]["column_volume_loss_percent"]),
        "last10pct_mean_column_loss_percent": statistics.fmean(
            float(r["column_volume_loss_percent"])
            for r in rows[-max(1, len(rows) // 10):]),
        "final_occupied_cell_loss_percent": float(
            rows[-1]["occupied_cell_volume_loss_percent"]),
        "mean_gpu_frame_ms": statistics.fmean(
            float(r["gpu_frame_time_ms"]) for r in rows),
    }, loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path)
    parser.add_argument("--sample-every", type=int, default=50)
    args = parser.parse_args()
    raw = sorted((args.experiment_dir / "raw").glob("gpu_*.csv"))
    if not raw:
        raise SystemExit(f"No CSVs in {args.experiment_dir / 'raw'}")
    derived = args.experiment_dir / "derived"
    derived.mkdir(exist_ok=True)

    summaries = []
    series = {}
    for path in raw:
        summary, loss = summarise(path)
        summaries.append(summary)
        series.setdefault(summary["method"], []).append(loss)

    with (derived / "volume_summary.csv").open("w", newline="",
                                               encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)

    methods = sorted(series)
    length = min(len(run) for runs in series.values() for run in runs)
    with (derived / "volume_timeseries.csv").open("w", newline="",
                                                  encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["step"] + [f"{m}_mean_loss_percent" for m in methods]
                        + [f"{m}_min_loss_percent" for m in methods]
                        + [f"{m}_max_loss_percent" for m in methods])
        steps = list(range(args.sample_every, length + 1, args.sample_every))
        if 1 not in steps:
            steps.insert(0, 1)
        for step in steps:
            values = [[run[step - 1] for run in series[m]] for m in methods]
            writer.writerow(
                [step]
                + [f"{statistics.fmean(v):.4f}" for v in values]
                + [f"{min(v):.4f}" for v in values]
                + [f"{max(v):.4f}" for v in values])

    columns = ["simulated_time_sec", "mean_cfl", "max_cfl",
               "v0_vs_analytic_percent", "final_loss_percent",
               "last10pct_mean_loss_percent", "max_loss_percent",
               "final_density_ratio", "final_column_loss_percent",
               "last10pct_mean_column_loss_percent",
               "first_time_loss_over_5pct_sec",
               "final_occupied_cell_loss_percent", "mean_gpu_frame_ms"]
    print("| metric | " + " | ".join(methods) + " |")
    print("| --- | " + " | ".join("---:" for _ in methods) + " |")
    for column in columns:
        cells = []
        for method in methods:
            values = [s[column] for s in summaries
                      if s["method"] == method and s[column] is not None]
            if not values:
                cells.append("n/a")
                continue
            cells.append(f"{statistics.fmean(values):.3f} "
                         f"({min(values):.3f}-{max(values):.3f})")
        print(f"| {column} | " + " | ".join(cells) + " |")
    print(f"\nWrote {derived / 'volume_summary.csv'} and "
          f"{derived / 'volume_timeseries.csv'}")


if __name__ == "__main__":
    main()
