"""Split the slice-density error vs the low-CFL reference into time phases.

Reads the per-run time series that compare_density_to_reference.py wrote to
``<derived>/density_vs_reference/*.csv`` and writes
``<derived>/density_vs_reference_by_phase.csv``: the mean error of each
(method, target CFL) in each phase, averaged over repeats.

Default phases: 0-0.5 s (column collapse), 0.5-1 s (run-up and impact on
the far wall), 1-2 s (sloshing), 2-3 s (settling).

Usage::

    python tools/density_error_by_phase.py results/2026-12-05_density_ref_rtx4060/derived
"""

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_runs import mean, write_csv  # noqa: E402

PHASES = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 3.0))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("derived", type=Path)
    args = parser.parse_args(argv)
    per_key = defaultdict(lambda: defaultdict(list))
    for path in sorted((args.derived / "density_vs_reference").glob("*.csv")):
        match = re.search(r"cfl([\d.p]+)_r\d+_(.+)\.csv$", path.name)
        if not match:
            continue
        key = (match.group(2), float(match.group(1).replace("p", ".")))
        with path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        for start, end in PHASES:
            errors = [float(r["slice_profile_error_percent"]) for r in rows
                      if start <= float(r["simulation_time_sec"]) < end]
            per_key[key][(start, end)].append(mean(errors))
    out = []
    for (method, cfl), phases in sorted(per_key.items()):
        row = {"method": method, "target_cfl": cfl}
        for (start, end), values in phases.items():
            row[f"mean_error_{start:g}_{end:g}s_percent"] = mean(values)
        out.append(row)
    write_csv(args.derived / "density_vs_reference_by_phase.csv", out)
    names = [k for k in out[0] if k.startswith("mean_error")]
    print("| method | CFL | " + " | ".join(n[11:-8] for n in names) + " |")
    for row in out:
        print(f"| {row['method']} | {row['target_cfl']:g} | " +
              " | ".join(f"{row[n]:.1f}%" for n in names) + " |")


if __name__ == "__main__":
    main()
