"""Speedup as wall time per simulated second: ST-FLIP vs Standard FLIP.

For every run, the cost of simulating the first --window seconds is

    cost = (sum of per-step time over steps up to t = window) / window

in milliseconds per simulated second; the step that crosses the window counts
for the fraction of its dt inside it. Two timings are reported:

* host:  host_wall_time_ms (submit + wait + metric readback; the particle-
         density volume metric is measured after it and is excluded)
* gpu:   gpu_frame_time_ms (device timestamps of the simulation passes)

Speedup = cost(baseline) / cost(candidate), where by default the baseline is
Standard FLIP at its max stable target CFL and the candidate is ST-FLIP at its
max stable target CFL, both found with the stability rules of
analyze_cfl_sweep.py. Pass --baseline-cfl / --candidate-cfl to pick other
points, e.g. ST-FLIP at CFL 10 vs Standard at CFL 2.

Writes <first experiment>/derived/speedup_costs.csv (cost per method and
target CFL) and speedup_summary.csv, and prints Markdown tables.

A fixed window matters: after the dam break settles, dt hits the
benchmark's 0.1 s cap at any CFL target, so whole-run averages understate the
difference between CFL targets.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_cfl_sweep import max_cfl, mixed_configs, run_record, summarize  # noqa: E402
from benchmark_runs import (StabilityLimits, cumulative_until,  # noqa: E402
                            derived_dir, fmt, load_experiment, mean, write_csv)

TIMINGS = {"host": "host_wall_time_ms", "gpu": "gpu_frame_time_ms"}


def costs_by_point(runs, window, stable_files):
    """{(method, cfl): {"host": [ms/s per run], "gpu": [...], "skipped": [...]}}"""
    points = defaultdict(lambda: {"host": [], "gpu": [], "skipped": []})
    for run in runs:
        point = points[(run.method, run.target_cfl)]
        if run.name not in stable_files:
            point["skipped"].append(f"{run.name} (unstable)")
            continue
        totals = {k: cumulative_until(run, col, window)
                  for k, col in TIMINGS.items()}
        if any(v is None for v in totals.values()):
            point["skipped"].append(
                f"{run.name} (ends at {run.end_time:.3g} s < {window:g} s)")
            continue
        for key, total in totals.items():
            point[key].append(total / window)
    return points


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="+", type=Path)
    parser.add_argument("--window", type=float, default=3.0,
                        help="Simulated seconds to time (default 3)")
    parser.add_argument("--baseline-method", default="standard")
    parser.add_argument("--candidate-method", default="st-flip")
    parser.add_argument("--baseline-cfl", type=float,
                        help="Default: the baseline's max stable target CFL")
    parser.add_argument("--candidate-cfl", type=float,
                        help="Default: the candidate's max stable target CFL")
    parser.add_argument("--allow-unstable", action="store_true",
                        help="Also time runs that fail the stability rules")
    parser.add_argument("--max-speed", type=float, default=10.0)
    parser.add_argument("--max-obstacle-fraction", type=float, default=0.005)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    limits = StabilityLimits(max_speed=args.max_speed,
                             max_obstacle_fraction=args.max_obstacle_fraction)
    runs = load_experiment(args.experiments)
    records = [run_record(run, limits, args.window) for run in runs]
    summary = summarize(records)
    stable_files = {r["file"] for r in records
                    if r["stable"] or args.allow_unstable}

    def pick(method, given):
        if given is not None:
            return given
        found = max_cfl(summary, method, "all_stable")
        if found is None:
            raise SystemExit(f"{method} has no stable target CFL; pass the CFL "
                             "explicitly with --allow-unstable to time it anyway")
        return found

    for (method, cfl), configs in sorted(mixed_configs(records).items()):
        print(f"warning: {method} at CFL {cfl:g} pools runs with different "
              f"settings: {', '.join(configs)}")
    base_cfl = pick(args.baseline_method, args.baseline_cfl)
    cand_cfl = pick(args.candidate_method, args.candidate_cfl)

    points = costs_by_point(runs, args.window, stable_files)
    cost_rows = []
    for (method, cfl), point in sorted(points.items()):
        row = {"method": method, "target_cfl": cfl, "timed_runs": len(point["gpu"])}
        for key in TIMINGS:
            values = point[key]
            row[f"{key}_ms_per_sim_sec"] = mean(values) if values else None
            row[f"{key}_min"] = min(values) if values else None
            row[f"{key}_max"] = max(values) if values else None
        row["skipped"] = "; ".join(point["skipped"])
        cost_rows.append(row)

    out = derived_dir(args.experiments, args.out)
    write_csv(out / "speedup_costs.csv", cost_rows)

    def lookup(method, cfl):
        for row in cost_rows:
            if row["method"] == method and abs(row["target_cfl"] - cfl) < 1e-9:
                return row
        return None

    base = lookup(args.baseline_method, base_cfl)
    cand = lookup(args.candidate_method, cand_cfl)
    summary_rows = []
    for key in TIMINGS:
        b = base and base[f"{key}_ms_per_sim_sec"]
        c = cand and cand[f"{key}_ms_per_sim_sec"]
        speedup = b / c if b and c else None
        # Range: slowest baseline vs fastest candidate and vice versa.
        low = (base[f"{key}_min"] / cand[f"{key}_max"]) if speedup else None
        high = (base[f"{key}_max"] / cand[f"{key}_min"]) if speedup else None
        summary_rows.append({
            "timing": key,
            "window_sec": args.window,
            "baseline": f"{args.baseline_method}@CFL{base_cfl:g}",
            "candidate": f"{args.candidate_method}@CFL{cand_cfl:g}",
            "baseline_ms_per_sim_sec": b,
            "candidate_ms_per_sim_sec": c,
            "speedup": speedup,
            "speedup_low": low,
            "speedup_high": high,
        })
    write_csv(out / "speedup_summary.csv", summary_rows)

    print(f"Cost of the first {args.window:g} simulated seconds (ms per simulated s)")
    print("| method | target CFL | runs | host | GPU |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for row in cost_rows:
        print(f"| {row['method']} | {row['target_cfl']:g} | {row['timed_runs']} | "
              f"{fmt(row['host_ms_per_sim_sec'], 4)} | "
              f"{fmt(row['gpu_ms_per_sim_sec'], 4)} |")
    print()
    for row in summary_rows:
        print(f"{row['timing']}: {row['candidate']} vs {row['baseline']}: "
              f"speedup {fmt(row['speedup'], 3)}x "
              f"(range {fmt(row['speedup_low'], 3)}-{fmt(row['speedup_high'], 3)})")
    for row in cost_rows:
        if row["skipped"]:
            print(f"skipped at {row['method']} CFL {row['target_cfl']:g}: "
                  f"{row['skipped']}")
    print(f"\nWrote {out / 'speedup_costs.csv'} and {out / 'speedup_summary.csv'}")
    return cost_rows, summary_rows


if __name__ == "__main__":
    main()
