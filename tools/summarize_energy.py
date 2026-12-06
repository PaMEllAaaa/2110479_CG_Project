"""Kinetic-energy loss of the dam break, per method and target CFL.

Reads benchmark CSVs that have the energy columns (``cg_particle_preview
--benchmark`` from the build that added them) and writes to ``--out``:

  energy_runs.csv      one row per run: losses at fixed simulated times
  energy_summary.csv   mean of repeats per (target CFL, method), and the
                       excess over the reference run when one is given
  energy_timeseries.csv  kinetic-energy loss of every run vs simulated time
  energy_ke_loss.svg   kinetic-energy loss at 0.5 s vs target CFL

Definitions (per unit mass, mean over particles, potential from the floor):

  kinetic_energy_loss_percent   = (E0 - PE - KE) / (E0 - PE)
      share of the potential energy released so far that is not kinetic
      energy now. An ideal inviscid fluid would keep it at 0 until the water
      hits the floor; after the impact real water also dissipates energy,
      so the useful comparison is between methods and against a small-step
      reference, not against 0.
  mechanical_energy_loss_percent = (E0 - KE - PE) / E0

The excess over the reference (Standard FLIP at CFL 0.25) is the part of the
loss caused by the large time step, i.e. the extra grid damping and
time-integration error.

Usage::

    python tools/summarize_energy.py results/2026-12-05_energy_cfl_sweep_rtx4060 \\
        --reference results/2026-12-05_energy_ref_rtx4060/raw/gpu_energy_ref_r1_standard.csv
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bandwidth_model import MODEL_VERSION, step_bytes  # noqa: E402
from benchmark_runs import (load_run, mean, svg_scatter,  # noqa: E402
                            value_at_time, write_csv)

TIMES = (0.25, 0.5, 1.0, 2.0)
KE = "kinetic_energy_loss_percent"
ME = "mechanical_energy_loss_percent"


def bandwidth_rescale(run):
    """Factor that converts the run's recorded bandwidth to MODEL_VERSION."""
    if run.header.get("bandwidth_model") == MODEL_VERSION:
        return 1.0
    cells = 1
    for size in run.header["grid"].split("x"):
        cells *= int(size)
    total, _, _ = step_bytes(
        int(run.header["particle_count"]), cells,
        int(run.header["pressure_iterations"]),
        run.header.get("density_correction", "on") == "on")
    return total / float(run.header["model_step_bytes"])


def run_record(run):
    rec = {"run": run.name, "method": run.method, "repeat": run.repeat,
           "target_cfl": run.target_cfl, "steps": len(run.rows),
           "end_time_s": run.end_time}
    for t in TIMES:
        ke = value_at_time(run, KE, t) if run.end_time >= t else None
        me = value_at_time(run, ME, t) if run.end_time >= t else None
        rec[f"ke_loss_{t:g}s"] = ke
        rec[f"mech_loss_{t:g}s"] = me
    # Peak kinetic energy as a share of E0 (how much of the potential energy
    # the flow ever holds as motion at once).
    e0 = float(run.header["energy_e0"])
    rec["peak_ke_fraction_percent"] = 100.0 * max(
        r["kinetic_energy"] for r in run.rows) / e0
    rec["mean_gpu_frame_ms"] = mean(run.column("gpu_frame_time_ms"))
    if run.has("effective_bandwidth_GBps"):
        # Bandwidth is model bytes / GPU time, so a run written under an
        # older byte model is rescaled to the current one (raw/ stays as
        # recorded; its header names the model it used).
        scale = bandwidth_rescale(run)
        rec["bandwidth_model"] = MODEL_VERSION
        rec["mean_effective_bandwidth_GBps"] = scale * mean(
            [v for v in run.column("effective_bandwidth_GBps") if v == v])
        rec["mean_throughput_Mps"] = mean(
            run.column("particle_throughput_Mparticles_per_s"))
    return rec


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--reference", type=Path, nargs="*", default=[])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    out = args.out or args.experiment / "derived"
    out.mkdir(parents=True, exist_ok=True)
    runs = [load_run(p) for p in sorted((args.experiment / "raw")
                                        .glob("gpu_*.csv"))]
    runs = [r for r in runs if r.has(KE)]
    refs = [load_run(p) for p in args.reference]
    records = [run_record(r) for r in runs]
    ref_records = [run_record(r) for r in refs]
    write_csv(out / "energy_runs.csv", records + ref_records)

    keys = [k for k in records[0] if k.startswith(("ke_", "mech_", "peak_",
                                                   "mean_"))]
    ref_mean = {k: mean([r[k] for r in ref_records if r[k] is not None])
                for k in keys} if ref_records else {}
    groups = defaultdict(list)
    for rec in records:
        groups[(rec["target_cfl"], rec["method"])].append(rec)
    summary = []
    for (cfl, method), members in sorted(groups.items()):
        row = {"target_cfl": cfl, "method": method, "runs": len(members)}
        for k in keys:
            values = [m[k] for m in members if m[k] is not None]
            row[k] = mean(values) if values else None
            row[f"{k}_range"] = (max(values) - min(values)) if values else None
        for t in TIMES:
            k = f"ke_loss_{t:g}s"
            if ref_mean.get(k) is not None and row[k] is not None:
                row[f"ke_excess_{t:g}s"] = row[k] - ref_mean[k]
        summary.append(row)
    if ref_records:
        summary.insert(0, {"target_cfl": refs[0].target_cfl,
                           "method": "reference-" + refs[0].method,
                           "runs": len(ref_records), **ref_mean})
    write_csv(out / "energy_summary.csv", summary)

    series = []
    for run in runs + refs:
        for row in run.rows:
            series.append({"run": run.name, "method": run.method,
                           "target_cfl": run.target_cfl,
                           "simulation_time_sec": row["simulation_time_sec"],
                           "kinetic_energy": row["kinetic_energy"],
                           "potential_energy": row["potential_energy"],
                           KE: row[KE], ME: row[ME]})
    write_csv(out / "energy_timeseries.csv", series)

    label = {"standard": "Standard FLIP", "st-flip": "ST-FLIP"}
    chart = {}
    for method in sorted({r["method"] for r in summary
                          if not r["method"].startswith("reference")}):
        chart[label.get(method, method)] = [
            (r["target_cfl"], r["ke_loss_0.5s"], "") for r in summary
            if r["method"] == method]
    if ref_mean.get("ke_loss_0.5s") is not None:
        chart["reference (Std, CFL 0.25)"] = [
            (1, ref_mean["ke_loss_0.5s"], ""),
            (10, ref_mean["ke_loss_0.5s"], "")]
    svg_scatter(out / "energy_ke_loss.svg",
                "Kinetic-energy loss at t = 0.5 s vs target CFL",
                "target CFL", "KE loss (% of released PE)", chart)

    head = " | ".join(f"KE loss {t:g} s" for t in TIMES)
    print(f"| CFL | method | runs | {head} | mech. loss 1 s | peak KE/E0 |")
    print("| --: | --- | --: |" + " --: |" * (len(TIMES) + 2))
    fmt = lambda v: "NA" if v is None or v != v else f"{v:.1f}%"  # noqa: E731
    for r in summary:
        print(f"| {r['target_cfl']:g} | {r['method']} | {r['runs']} | "
              + " | ".join(fmt(r.get(f"ke_loss_{t:g}s")) for t in TIMES)
              + f" | {fmt(r.get('mech_loss_1s'))} | "
              f"{fmt(r.get('peak_ke_fraction_percent'))} |")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
