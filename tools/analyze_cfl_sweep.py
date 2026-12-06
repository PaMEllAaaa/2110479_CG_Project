"""CFL sweep: max stable CFL and rate-stability curves for each method.

Reads every gpu_*.csv in the given experiment folders (their raw/), groups the
runs by method and the *target* CFL in each CSV header, and writes to
<first experiment>/derived/ (or --out):

  cfl_sweep_runs.csv       one row per run: completion, stability verdict and
                           reasons, realized CFL, dt, volume loss, timings
  cfl_sweep_summary.csv    one row per (method, target CFL), means over repeats
  cfl_dt_vs_volume.svg     mean dt in the window vs particle-density volume loss
  cfl_dt_vs_frame_time.svg mean dt in the window vs mean GPU frame time

and prints Markdown tables plus the max stable CFL per method.

Definitions
-----------
* Stable run: see benchmark_runs.StabilityLimits (completed every step, all
  values finite, max speed below a limit, no particle lost from the grid,
  almost none inside obstacles). A run the driver recorded as failed
  (run_gpu_pair.py --keep-going) is unstable.
* Max stable CFL: the highest target CFL at which every repeat is stable *and*
  every lower target CFL in the sweep is stable too.
* Max CFL within the volume limit: the same, but each run must also keep the
  particle-density volume loss (mean of the last 10% of steps) at or below
  --volume-limit (default 5%, the proposal's criterion).
* The window (--window seconds of simulated time, default 3) is the dam-break
  phase used for dt and volume comparisons. After the water settles the
  benchmark's dt is capped at 0.1 s whatever the CFL target, so whole-run means
  hide the difference between CFL targets.

Target CFL is what the run asked for; realized CFL (max_speed * dt * grid) can
differ, so both are reported.
"""

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_runs import (VOLUME_COLUMN, StabilityLimits, assess,  # noqa: E402
                            cumulative_until, derived_dir, fmt, load_experiment,
                            mean, percentile, rows_until, svg_scatter,
                            tail_mean, value_at_time, write_csv)


def config_key(run):
    """Settings that must match for runs to be pooled across repeats."""
    h = run.header
    return (f"particles={h.get('particle_count', '?')} grid={h.get('grid', '?')} "
            f"jacobi={h.get('pressure_iterations', '?')}")


def mixed_configs(records):
    """(method, cfl) groups whose runs used different settings."""
    configs = defaultdict(set)
    for rec in records:
        configs[(rec["method"], rec["target_cfl"])].add(rec["config"])
    return {key: sorted(value) for key, value in configs.items() if len(value) > 1}


def run_record(run, limits, window):
    stable, volume_ok, reasons = assess(run, limits)
    rec = {
        "file": run.name,
        "method": run.method,
        "target_cfl": run.target_cfl,
        "repeat": run.repeat,
        "config": config_key(run),
        "steps_expected": run.expected_steps,
        "steps_done": len(run.rows),
        "stable": stable,
        "volume_ok": volume_ok,
        "reasons": "; ".join(reasons),
    }
    if not run.rows:
        return rec
    in_window = rows_until(run, window)
    cfl = run.column("cfl")
    has_volume = run.has(VOLUME_COLUMN)
    gpu_window = cumulative_until(run, "gpu_frame_time_ms", window)
    rec.update({
        "simulated_time_sec": run.end_time,
        "reaches_window": run.end_time >= window,
        "steps_in_window": len(in_window),
        "mean_dt_window": (window / len(in_window)
                           if in_window and run.end_time >= window else None),
        "mean_dt": run.end_time / len(run.rows),
        "mean_cfl": mean(cfl),
        "p95_cfl": percentile(cfl, 0.95),
        "max_cfl": max(cfl),
        "max_speed": max(run.column("max_speed")),
        "volume_loss_at_window_percent": (
            value_at_time(run, VOLUME_COLUMN, window) if has_volume else None),
        "volume_loss_tail_percent": (
            tail_mean(run, VOLUME_COLUMN) if has_volume else None),
        "volume_loss_max_percent": (
            max(run.column(VOLUME_COLUMN)) if has_volume else None),
        "mean_post_projection_divergence_rms": mean(
            run.column("post_projection_divergence_rms")),
        "mean_gpu_frame_ms": mean(run.column("gpu_frame_time_ms")),
        "mean_host_wall_ms": mean(run.column("host_wall_time_ms")),
        "gpu_ms_per_sim_sec_window": (gpu_window / window
                                      if gpu_window is not None else None),
    })
    return rec


SUMMARY_FIELDS = ("mean_dt_window", "mean_dt", "mean_cfl", "p95_cfl", "max_cfl",
                  "volume_loss_at_window_percent", "volume_loss_tail_percent",
                  "mean_post_projection_divergence_rms", "mean_gpu_frame_ms",
                  "gpu_ms_per_sim_sec_window")


def summarize(records):
    groups = defaultdict(list)
    for rec in records:
        groups[(rec["method"], rec["target_cfl"])].append(rec)
    summary = []
    for (method, cfl), recs in sorted(groups.items()):
        volume_flags = [r["volume_ok"] if r["stable"] else False for r in recs]
        all_stable = all(r["stable"] for r in recs)
        row = {
            "method": method,
            "target_cfl": cfl,
            "runs": len(recs),
            "stable_runs": sum(bool(r["stable"]) for r in recs),
            "all_stable": all_stable,
            # An unstable run fails the volume check too; None = no volume data.
            "all_volume_ok": (False if any(v is False for v in volume_flags)
                              else None if any(v is None for v in volume_flags)
                              else True),
        }
        for name in SUMMARY_FIELDS:
            values = [r.get(name) for r in recs if r.get(name) is not None]
            row[name] = mean(values) if values else None
            row[name + "_min"] = min(values) if values else None
            row[name + "_max"] = max(values) if values else None
        summary.append(row)
    return summary


def max_cfl(summary, method, key):
    """Highest target CFL where this and every lower CFL pass ``key``."""
    best = None
    for row in sorted((r for r in summary if r["method"] == method),
                      key=lambda r: r["target_cfl"]):
        if not row[key]:
            break
        best = row["target_cfl"]
    return best


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="+", type=Path,
                        help="Experiment folders (or CSV files)")
    parser.add_argument("--window", type=float, default=3.0,
                        help="Simulated seconds used for dt/volume/cost (default 3)")
    parser.add_argument("--volume-limit", type=float, default=5.0)
    parser.add_argument("--max-speed", type=float, default=10.0)
    parser.add_argument("--max-obstacle-fraction", type=float, default=0.005)
    parser.add_argument("--out", type=Path, help="Output folder (default: derived/)")
    args = parser.parse_args(argv)

    limits = StabilityLimits(max_speed=args.max_speed,
                             max_obstacle_fraction=args.max_obstacle_fraction,
                             volume_limit_percent=args.volume_limit)
    runs = load_experiment(args.experiments)
    records = [run_record(run, limits, args.window) for run in runs]
    records.sort(key=lambda r: (r["method"], r["target_cfl"], r["repeat"]))
    summary = summarize(records)
    out = derived_dir(args.experiments, args.out)
    write_csv(out / "cfl_sweep_runs.csv", records)
    write_csv(out / "cfl_sweep_summary.csv", summary)

    methods = sorted({r["method"] for r in summary})
    curves_volume = {m: [(r["mean_dt_window"], r["volume_loss_at_window_percent"],
                          f"CFL {r['target_cfl']:g}")
                         for r in summary if r["method"] == m] for m in methods}
    curves_time = {m: [(r["mean_dt_window"], r["mean_gpu_frame_ms"],
                        f"CFL {r['target_cfl']:g}")
                       for r in summary if r["method"] == m] for m in methods}
    svg_scatter(out / "cfl_dt_vs_volume.svg",
                f"Volume loss at t={args.window:g} s vs mean dt",
                f"mean dt over first {args.window:g} s (s)",
                "particle-density volume loss (%)", curves_volume)
    svg_scatter(out / "cfl_dt_vs_frame_time.svg", "GPU frame time vs mean dt",
                f"mean dt over first {args.window:g} s (s)",
                "mean GPU frame time (ms)", curves_time)

    print("| method | target CFL | stable | realized mean / p95 CFL | "
          f"mean dt (first {args.window:g} s) | volume loss at {args.window:g} s | "
          "tail volume loss | GPU frame (ms) |")
    print("| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |")
    for row in summary:
        print(f"| {row['method']} | {row['target_cfl']:g} | "
              f"{row['stable_runs']}/{row['runs']} | "
              f"{fmt(row['mean_cfl'], 3)} / {fmt(row['p95_cfl'], 3)} | "
              f"{fmt(row['mean_dt_window'])} | "
              f"{fmt(row['volume_loss_at_window_percent'], 3)}% | "
              f"{fmt(row['volume_loss_tail_percent'], 3)}% | "
              f"{fmt(row['mean_gpu_frame_ms'], 4)} |")
    for (method, cfl), configs in sorted(mixed_configs(records).items()):
        print(f"warning: {method} at CFL {cfl:g} pools runs with different "
              f"settings: {', '.join(configs)}")
    print()
    for method in methods:
        stable = max_cfl(summary, method, "all_stable")
        volume = max_cfl(summary, method, "all_volume_ok")
        print(f"{method}: max stable target CFL = {fmt(stable)}; "
              f"max target CFL within {args.volume_limit:g}% volume loss = "
              f"{fmt(volume)}")
    for rec in records:
        if not rec["stable"]:
            print(f"unstable: {rec['file']}: {rec['reasons']}")
        elif rec.get("reaches_window") is False:
            print(f"note: {rec['file']} ends at {rec['simulated_time_sec']:.3g} s, "
                  f"before the {args.window:g} s window")
    print(f"\nWrote {out / 'cfl_sweep_runs.csv'}, {out / 'cfl_sweep_summary.csv'} "
          "and two SVG charts")
    return records, summary


if __name__ == "__main__":
    main()
