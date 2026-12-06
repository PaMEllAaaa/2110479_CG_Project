"""Particle throughput (Mparticles/s) and effective memory bandwidth for the
particle-count sweep.

Reads ``derived/particle_sweep_summary.csv`` (from
``summarize_particle_sweep.py``) and writes
``derived/particle_sweep_throughput.csv`` with, per (count, method):

  throughput_frame_Mps   particles / mean GPU frame time (simulation step,
                         surface reconstruction and drawing)
  throughput_sim_Mps     particles / mean GPU time of the simulation passes
  model_step_MB          bytes one step touches (tools/bandwidth_model.py,
                         footprint model; MB = 10^6 bytes)
  effective_GBps         model_step_MB / simulation GPU time
  <group>_GBps           the same per pass group

The sweep CSVs were written before the app exported these columns, so the
numbers are computed from the mean pass times; newer CSVs carry the same
values per frame (particle_throughput_Mparticles_per_s,
effective_bandwidth_GBps, <group>_effective_GBps).

Usage::

    python tools/summarize_throughput.py results/2026-12-05_particle_sweep_rtx4060
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bandwidth_model import (GROUPS, MODEL_VERSION, gbps,  # noqa: E402
                             group_bytes, step_bytes)
from benchmark_runs import write_csv  # noqa: E402

GRID_CELLS = 40 ** 3
JACOBI = 40


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--cells", type=int, default=GRID_CELLS)
    parser.add_argument("--jacobi", type=int, default=JACOBI)
    args = parser.parse_args(argv)
    derived = args.experiment / "derived"
    with (derived / "particle_sweep_summary.csv").open(encoding="utf-8") as f:
        summary = list(csv.DictReader(f))
    rows = []
    for r in summary:
        n = int(r["particles"])
        frame_ms = float(r["mean_gpu_frame_ms"])
        sim_ms = float(r["mean_sim_gpu_ms"])
        total, host, device = step_bytes(n, args.cells, args.jacobi)
        groups = group_bytes(n, args.cells, args.jacobi)
        row = {
            "particles": n,
            "method": r["method"],
            "bandwidth_model": MODEL_VERSION,
            "mean_gpu_frame_ms": frame_ms,
            "mean_sim_gpu_ms": sim_ms,
            "throughput_frame_Mps": n / (frame_ms * 1e3),
            "throughput_sim_Mps": n / (sim_ms * 1e3),
            "model_step_MB": total / 1e6,
            "model_host_visible_MB": host / 1e6,
            "model_device_local_MB": device / 1e6,
            "effective_GBps": gbps(total, sim_ms),
        }
        for g in GROUPS:
            row[f"{g}_GBps"] = gbps(groups[g], float(r[f"mean_{g}_ms"]))
        rows.append(row)
    write_csv(derived / "particle_sweep_throughput.csv", rows)

    print("| particles | method | Mparticles/s (frame) | Mparticles/s (sim) "
          "| MB/step | effective GB/s | " + " | ".join(GROUPS) + " |")
    print("| --: | --- | --: | --: | --: | --: |" + " --: |" * len(GROUPS))
    for row in rows:
        print(f"| {row['particles']} | {row['method']} | "
              f"{row['throughput_frame_Mps']:.2f} | "
              f"{row['throughput_sim_Mps']:.2f} | "
              f"{row['model_step_MB']:.0f} | {row['effective_GBps']:.1f} | "
              + " | ".join(f"{row[f'{g}_GBps']:.1f}" for g in GROUPS)
              + " |")
    print(f"Wrote {derived / 'particle_sweep_throughput.csv'}")


if __name__ == "__main__":
    main()
