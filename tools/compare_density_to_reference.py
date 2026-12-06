"""Density-profile error of each method and CFL against a low-CFL reference.

The reference is a Standard FLIP run at a low target CFL (for example 0.25),
run long enough to cover the comparison window. Each candidate run (any
method, any CFL) is compared at its own simulation times with the reference
profile interpolated in time, using the total-variation error of the 16
vertical particle-slice counts from compare_density_profiles.py:

    error(t) = 0.5 * sum_i |ref_i(t)/sum(ref) - cand_i(t)/sum(cand)| * 100

Only times inside [--start, --window] seconds are used. With several
reference repeats, the first one is the reference and the others are compared
against it to give a noise floor (the error two runs of the *same* setup
already have, from GPU atomics ordering).

Writes to <first candidate experiment>/derived/ (or --out):

  density_vs_reference_runs.csv     one row per candidate run
  density_vs_reference_summary.csv  one row per (method, target CFL)
  density_vs_reference/<run>.csv    per-time error for each candidate run

Usage::

    python tools/compare_density_to_reference.py \\
        --reference results/<date>_density_ref/raw/gpu_ref_cfl0p25_r1_standard.csv \\
        --reference results/<date>_density_ref/raw/gpu_ref_cfl0p25_r2_standard.csv \\
        results/<date>_cfl_sweep
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_runs import (derived_dir, fmt, load_experiment, load_run,  # noqa: E402
                            mean, percentile, write_csv)
from compare_density_profiles import compare_profiles, load_profiles  # noqa: E402


def compare_in_window(reference_path, candidate_path, start, end):
    """Return [(time, step, error%)] inside [start, end], or raise ValueError."""
    comparisons = compare_profiles(load_profiles(reference_path),
                                   load_profiles(candidate_path))
    return [c for c in comparisons if start <= c[0] <= end]


def stats(comparisons):
    errors = [c[2] for c in comparisons]
    return {
        "samples": len(errors),
        "covered_until_sec": max(c[0] for c in comparisons) if comparisons else None,
        "mean_error_percent": mean(errors) if errors else None,
        "p95_error_percent": percentile(errors, 0.95) if errors else None,
        "max_error_percent": max(errors) if errors else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("candidates", nargs="+", type=Path,
                        help="Experiment folders or CSV files to compare")
    parser.add_argument("--reference", action="append", type=Path, required=True,
                        help="Low-CFL Standard CSV; repeat for more repeats "
                        "(the first is the reference)")
    parser.add_argument("--start", type=float, default=0.0,
                        help="Start of the comparison window (s)")
    parser.add_argument("--window", type=float, default=3.0,
                        help="End of the comparison window (s, default 3)")
    parser.add_argument("--limit", type=float, default=5.0,
                        help="Error limit reported as pass/fail (default 5%%)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    reference = args.reference[0].resolve()
    ref_run = load_run(reference)
    if ref_run.method != "standard":
        print(f"warning: reference method is '{ref_run.method}', not standard")
    if ref_run.end_time < args.window:
        print(f"warning: reference ends at {ref_run.end_time:.3g} s, before the "
              f"{args.window:g} s window; later candidate times are dropped")
    print(f"Reference: {reference.name} (target CFL {ref_run.target_cfl:g}, "
          f"{len(ref_run.rows)} steps, {ref_run.end_time:.3g} s)")

    out = derived_dir(args.candidates, args.out)
    noise = []
    for other in args.reference[1:]:
        result = stats(compare_in_window(reference, other, args.start, args.window))
        noise.append(result)
        print(f"Noise floor {other.name}: mean {fmt(result['mean_error_percent'])}%"
              f", p95 {fmt(result['p95_error_percent'])}%")

    records = []
    for run in load_experiment(args.candidates):
        if run.path.resolve() in {p.resolve() for p in args.reference}:
            continue
        rec = {"file": run.name, "method": run.method,
               "target_cfl": run.target_cfl, "repeat": run.repeat}
        try:
            comparisons = compare_in_window(reference, run.path, args.start,
                                            args.window)
        except (ValueError, OSError, KeyError) as error:
            rec.update(stats([]))
            rec["note"] = str(error)
            records.append(rec)
            continue
        rec.update(stats(comparisons))
        if rec["covered_until_sec"] is not None and \
                rec["covered_until_sec"] < 0.95 * args.window:
            rec["note"] = (f"only covers {rec['covered_until_sec']:.3g} s of the "
                           f"{args.window:g} s window")
        records.append(rec)
        series = out / "density_vs_reference" / (run.path.stem + ".csv")
        series.parent.mkdir(parents=True, exist_ok=True)
        with series.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["simulation_time_sec", "candidate_step",
                             "slice_profile_error_percent"])
            writer.writerows(comparisons)
    if not records:
        raise SystemExit("No candidate runs besides the reference")
    records.sort(key=lambda r: (r["method"], r["target_cfl"], r["repeat"]))

    groups = defaultdict(list)
    for rec in records:
        groups[(rec["method"], rec["target_cfl"])].append(rec)
    summary = []
    for (method, cfl), recs in sorted(groups.items()):
        means = [r["mean_error_percent"] for r in recs
                 if r["mean_error_percent"] is not None]
        p95s = [r["p95_error_percent"] for r in recs
                if r["p95_error_percent"] is not None]
        row = {
            "method": method, "target_cfl": cfl, "runs": len(recs),
            "compared_runs": len(means),
            "mean_error_percent": mean(means) if means else None,
            "mean_error_min": min(means) if means else None,
            "mean_error_max": max(means) if means else None,
            "p95_error_percent": mean(p95s) if p95s else None,
            "max_error_percent": max((r["max_error_percent"] for r in recs
                                      if r["max_error_percent"] is not None),
                                     default=None),
        }
        row["mean_within_limit"] = (row["mean_error_percent"] <= args.limit
                                    if means else None)
        summary.append(row)
    if noise:
        summary.append({
            "method": "reference-noise", "target_cfl": ref_run.target_cfl,
            "runs": len(noise), "compared_runs": len(noise),
            "mean_error_percent": mean([n["mean_error_percent"] for n in noise]),
            "p95_error_percent": mean([n["p95_error_percent"] for n in noise]),
            "max_error_percent": max(n["max_error_percent"] for n in noise),
        })

    write_csv(out / "density_vs_reference_runs.csv", records)
    write_csv(out / "density_vs_reference_summary.csv", summary)

    print(f"\nWindow {args.start:g}-{args.window:g} s, limit {args.limit:g}%")
    print("| method | target CFL | runs | mean error (range) | mean P95 | max |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for row in summary:
        spread = ""
        if row.get("mean_error_min") is not None:
            spread = (f" ({fmt(row['mean_error_min'], 3)}-"
                      f"{fmt(row['mean_error_max'], 3)})")
        print(f"| {row['method']} | {fmt(row['target_cfl'])} | "
              f"{row['compared_runs']}/{row['runs']} | "
              f"{fmt(row['mean_error_percent'], 3)}%{spread} | "
              f"{fmt(row['p95_error_percent'], 3)}% | "
              f"{fmt(row['max_error_percent'], 3)}% |")
    for rec in records:
        if rec.get("note"):
            print(f"note: {rec['file']}: {rec['note']}")
    print(f"\nWrote {out / 'density_vs_reference_runs.csv'} and "
          f"{out / 'density_vs_reference_summary.csv'}")
    return records, summary


if __name__ == "__main__":
    main()
