"""Summarize --benchmark-preview CSVs (sustained 1080p frame time).

Reads every ``preview_*.csv`` in ``<experiment>/raw/`` and writes

  derived/preview_runs.csv     one row per run
  derived/preview_summary.csv  one row per (frames, method), mean of repeats

Frame time is the GPU timestamp span of one preview frame (one simulation
step plus surface reconstruction and drawing). A run passes the 60 FPS
criterion when its P95 GPU frame time is at most 16.6 ms and the swapchain
was exactly 1920x1080.

Usage::

    python tools/summarize_preview.py results/2026-12-05_preview_1080p_rtx4060
"""

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_runs import mean, percentile, write_csv  # noqa: E402

LIMIT_MS = 16.6
SIM_GROUPS = ("p2g", "grid_operations", "pressure_solve", "projection",
              "g2p", "advection", "density_correction")
RENDER_PASSES = ("surface_clear", "surface_splat", "surface_blur",
                 "surface_extract", "environment_draw", "surface_draw")


def load(path):
    header = {}
    rows = []
    with path.open(encoding="utf-8") as handle:
        lines = []
        for line in handle:
            if line.startswith("#"):
                for key, value in re.findall(r"(\w+)=([^,\n]*)", line):
                    header.setdefault(key, value)
            else:
                lines.append(line)
    for row in csv.reader(lines):
        rows.append(row)
    names = rows[0]
    # Group columns repeat some pass names (projection, g2p, ...); the
    # group block starts at p2g_gpu_ms, so index the last occurrence.
    index = {name: i for i, name in enumerate(names)}
    data = [[float(v) if v not in ("NA", "") else None for v in r]
            for r in rows[1:]]
    return header, index, data


def summarize_run(path):
    header, index, data = load(path)
    col = lambda name: [r[index[name]] for r in data]  # noqa: E731
    gpu = col("gpu_frame_ms")
    host = col("host_frame_ms")
    sim = [sum(r[index[f"{g}_gpu_ms"]] for g in SIM_GROUPS) for r in data]
    render = [sum(r[index[f"{p}_gpu_ms"]] for p in RENDER_PASSES)
              for r in data]
    match = re.match(r"preview_1080p_(?:(\d+)f_)?r(\d+)_(.+)\.csv", path.name)
    frames = int(match.group(1)) if match and match.group(1) else len(data)
    out = {
        "run": path.name,
        "method": match.group(3) if match else header.get("method"),
        "repeat": match.group(2) if match else "",
        "frames": frames,
        "resolution": header.get("resolution"),
        "device": header.get("device"),
        "mean_gpu_frame_ms": mean(gpu),
        "p50_gpu_frame_ms": percentile(gpu, 0.50),
        "p95_gpu_frame_ms": percentile(gpu, 0.95),
        "max_gpu_frame_ms": max(gpu),
        "mean_host_frame_ms": mean(host),
        "host_fps": 1000.0 / mean(host),
        "mean_sim_gpu_ms": mean(sim),
        "mean_render_gpu_ms": mean(render),
    }
    for group in SIM_GROUPS:
        out[f"mean_{group}_ms"] = mean(col(f"{group}_gpu_ms"))
    out["pass_c1"] = (out["resolution"] == "1920x1080"
                      and out["p95_gpu_frame_ms"] <= LIMIT_MS)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args(argv)
    runs = [summarize_run(p)
            for p in sorted((args.experiment / "raw").glob("preview_*.csv"))]
    if not runs:
        parser.error("no preview_*.csv in raw/")
    derived = args.experiment / "derived"
    derived.mkdir(exist_ok=True)
    write_csv(derived / "preview_runs.csv", runs)

    groups = defaultdict(list)
    for run in runs:
        groups[(run["frames"], run["method"])].append(run)
    summary = []
    numeric = [k for k, v in runs[0].items()
               if isinstance(v, float) and k != "pass_c1"]
    for (frames, method), members in sorted(groups.items()):
        row = {"frames": frames, "method": method, "runs": len(members),
               "all_1920x1080": all(m["resolution"] == "1920x1080"
                                    for m in members),
               "all_pass_c1": all(m["pass_c1"] for m in members)}
        for key in numeric:
            row[key] = mean([m[key] for m in members])
        row["min_mean_gpu_frame_ms"] = min(m["mean_gpu_frame_ms"]
                                           for m in members)
        row["max_mean_gpu_frame_ms"] = max(m["mean_gpu_frame_ms"]
                                           for m in members)
        summary.append(row)
    write_csv(derived / "preview_summary.csv", summary)

    print("| frames | method | runs | mean GPU (range) | P95 GPU | sim | "
          "render | host FPS | C1 |")
    print("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | :-: |")
    for row in summary:
        print(f"| {row['frames']} | {row['method']} | {row['runs']} | "
              f"{row['mean_gpu_frame_ms']:.2f} ms "
              f"({row['min_mean_gpu_frame_ms']:.2f}-"
              f"{row['max_mean_gpu_frame_ms']:.2f}) | "
              f"{row['p95_gpu_frame_ms']:.2f} ms | "
              f"{row['mean_sim_gpu_ms']:.2f} ms | "
              f"{row['mean_render_gpu_ms']:.2f} ms | "
              f"{row['host_fps']:.0f} | "
              f"{'pass' if row['all_pass_c1'] else 'FAIL'} |")
    print(f"Wrote {derived / 'preview_runs.csv'} and "
          f"{derived / 'preview_summary.csv'}")


if __name__ == "__main__":
    main()
