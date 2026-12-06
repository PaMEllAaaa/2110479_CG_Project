"""Summarize the particle-count sweep (Ablation 3): frame time, per-pass GPU
time and GPU memory per particle count and method.

Reads every ``preview_1080p_n<count>_r<repeat>_<method>.csv`` in
``<experiment>/raw/`` (written by ``--benchmark-preview``) and writes

  derived/particle_sweep_runs.csv     one row per run
  derived/particle_sweep_summary.csv  one row per (count, method), mean of repeats
  derived/particle_sweep_passes.csv   mean GPU ms of every pass per (count, method)
  derived/particle_sweep_scaling.csv  linear fit of time and memory vs count
  derived/particle_sweep_frame_time.svg  mean GPU frame time vs particle count
  derived/particle_sweep_p2g.svg         P2G, advection and G2P time vs count
  derived/particle_sweep_memory.svg      GPU memory vs particle count

Frame time is the GPU timestamp span of one preview frame (one simulation
step at a fixed dt of 1/60 s, surface reconstruction and drawing), as in
``summarize_preview.py``. Memory comes from the ``# vram_*`` header line the
app writes after warm-up (needs a build with that line):

  app_device_local_bytes   this app's vkAllocateMemory calls on the
                           DEVICE_LOCAL heap (VRAM)
  app_host_visible_bytes   the same on the other heap (system RAM that the
                           GPU reads over PCIe; the mapped particle and grid
                           buffers live here)
  budget_device_local_usage_bytes  VK_EXT_memory_budget per-process VRAM
                           usage, including driver-owned memory such as the
                           swapchain images

Usage::

    python tools/summarize_particle_sweep.py results/2026-12-05_particle_sweep_rtx4060
"""

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_runs import mean, percentile, svg_scatter, write_csv  # noqa: E402
from summarize_preview import (LIMIT_MS, RENDER_PASSES,  # noqa: E402
                               SIM_GROUPS, load)

NAME = re.compile(r"preview_1080p_n(\d+)_r(\d+)_(.+)\.csv")
PASSES = ("grid_clear", "p2g_bin", "p2g_gather", "grid_normalize",
          "density_correction", "divergence", "pressure_clear", "jacobi",
          "projection", "g2p", "advection") + RENDER_PASSES
MEMORY = ("app_device_local_bytes", "app_host_visible_bytes",
          "budget_device_local_usage_bytes", "budget_host_usage_bytes")
MIB = 1024.0 * 1024.0
STALE_LIMIT = 0.01  # a run with more repeated-timestamp frames is dropped


def pass_column(index, name):
    """Index of the per-pass column (the first occurrence of the name)."""
    return min(i for n, i in index.items() if n == f"{name}_gpu_ms")


def summarize_run(path):
    match = NAME.match(path.name)
    header, index, data = load(path)
    # load() indexes the last occurrence of a repeated name; the per-pass
    # block comes first, so look the pass columns up in the header row.
    with path.open(encoding="utf-8") as handle:
        names = next(line for line in handle
                     if not line.startswith("#")).strip().split(",")
    first = {}
    for i, name in enumerate(names):
        first.setdefault(name, i)
    col = lambda i: [r[i] for r in data]  # noqa: E731
    gpu = col(index["gpu_frame_ms"])
    host = col(index["host_frame_ms"])
    sim = [sum(r[index[f"{g}_gpu_ms"]] for g in SIM_GROUPS) for r in data]
    render = [sum(r[first[f"{p}_gpu_ms"]] for p in RENDER_PASSES)
              for r in data]
    # A frame whose swapchain was out of date submitted nothing, so builds
    # before skipped_out_of_date_frames repeat the previous GPU timestamps.
    repeated = sum(1 for a, b in zip(gpu, gpu[1:]) if a == b)
    out = {
        "run": path.name,
        "particles": int(match.group(1)),
        "repeat": int(match.group(2)),
        "method": match.group(3),
        "frames": len(data),
        "repeated_timing_frames": repeated,
        "valid": repeated <= STALE_LIMIT * len(data),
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
        out[f"mean_{group}_ms"] = mean(col(index[f"{group}_gpu_ms"]))
    for name in PASSES:
        out[f"pass_{name}_ms"] = mean(col(first[f"{name}_gpu_ms"]))
    for key in MEMORY:
        value = header.get(f"vram_{key}")
        out[key] = float(value) if value not in (None, "NA") else None
    out["pass_c1"] = (out["resolution"] == "1920x1080"
                      and out["p95_gpu_frame_ms"] <= LIMIT_MS)
    return out


def linear_fit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return slope, my - slope * mx


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args(argv)
    paths = sorted(p for p in (args.experiment / "raw").glob("preview_*.csv")
                   if NAME.match(p.name))
    if not paths:
        parser.error("no preview_1080p_n<count>_r<repeat>_<method>.csv in raw/")
    runs = sorted((summarize_run(p) for p in paths),
                  key=lambda r: (r["particles"], r["method"], r["repeat"]))
    derived = args.experiment / "derived"
    derived.mkdir(exist_ok=True)
    write_csv(derived / "particle_sweep_runs.csv", runs)

    for run in runs:
        if not run["valid"]:
            print(f"Skipping {run['run']}: {run['repeated_timing_frames']} "
                  "frames repeat the previous GPU timestamps")
    groups = defaultdict(list)
    for run in (r for r in runs if r["valid"]):
        groups[(run["particles"], run["method"])].append(run)
    numeric = [k for k, v in runs[0].items()
               if isinstance(v, float) and k != "pass_c1"]
    summary = []
    for (count, method), members in sorted(groups.items()):
        row = {"particles": count, "method": method, "runs": len(members),
               "all_1920x1080": all(m["resolution"] == "1920x1080"
                                    for m in members),
               "all_pass_c1": all(m["pass_c1"] for m in members)}
        for key in numeric:
            values = [m[key] for m in members if m[key] is not None]
            row[key] = mean(values) if values else None
        row["min_mean_gpu_frame_ms"] = min(m["mean_gpu_frame_ms"]
                                           for m in members)
        row["max_mean_gpu_frame_ms"] = max(m["mean_gpu_frame_ms"]
                                           for m in members)
        summary.append(row)
    methods = sorted({r["method"] for r in summary})
    base = {m: next(r for r in summary if r["method"] == m) for m in methods}
    for row in summary:
        b = base[row["method"]]
        row["frame_ms_vs_smallest"] = (row["mean_gpu_frame_ms"]
                                       / b["mean_gpu_frame_ms"])
        other = [r for r in summary if r["particles"] == row["particles"]
                 and r["method"] == "standard"]
        row["frame_ms_vs_standard"] = (row["mean_gpu_frame_ms"]
                                       / other[0]["mean_gpu_frame_ms"]
                                       if other else None)
    summary_keys = ["particles", "method", "runs", "all_1920x1080",
                    "all_pass_c1", "mean_gpu_frame_ms",
                    "min_mean_gpu_frame_ms", "max_mean_gpu_frame_ms",
                    "p95_gpu_frame_ms", "max_gpu_frame_ms",
                    "mean_host_frame_ms", "host_fps", "mean_sim_gpu_ms",
                    "mean_render_gpu_ms", "frame_ms_vs_smallest",
                    "frame_ms_vs_standard"]
    summary_keys += [f"mean_{g}_ms" for g in SIM_GROUPS] + list(MEMORY)
    write_csv(derived / "particle_sweep_summary.csv",
              [{k: r[k] for k in summary_keys} for r in summary])
    write_csv(derived / "particle_sweep_passes.csv",
              [{"particles": r["particles"], "method": r["method"],
                **{p: r[f"pass_{p}_ms"] for p in PASSES}} for r in summary])

    scaling = []
    for method in methods:
        rows = [r for r in summary if r["method"] == method]
        xs = [r["particles"] / 1e5 for r in rows]
        for key, unit in [("mean_gpu_frame_ms", "ms"),
                          ("mean_sim_gpu_ms", "ms"),
                          ("mean_render_gpu_ms", "ms"),
                          *[(f"mean_{g}_ms", "ms") for g in SIM_GROUPS],
                          ("app_device_local_bytes", "bytes"),
                          ("app_host_visible_bytes", "bytes"),
                          ("budget_device_local_usage_bytes", "bytes")]:
            ys = [r[key] for r in rows]
            if any(y is None for y in ys) or len(xs) < 2:
                continue
            slope, intercept = linear_fit(xs, ys)
            if unit == "bytes":
                scaling.append({"method": method, "quantity": key,
                                "unit": "bytes",
                                "per_particle": slope / 1e5,
                                "fixed": intercept})
            else:
                scaling.append({"method": method, "quantity": key,
                                "unit": "ms",
                                "per_100k_particles": slope,
                                "fixed": intercept})
    write_csv(derived / "particle_sweep_scaling.csv", scaling)

    label = {"standard": "Standard FLIP", "st-flip": "ST-FLIP"}
    svg_scatter(derived / "particle_sweep_frame_time.svg",
                "1080p GPU frame time vs particle count (40^3 grid)",
                "particles (thousands)", "mean GPU frame time (ms)",
                {**{label.get(m, m): [(r["particles"] / 1e3,
                                       r["mean_gpu_frame_ms"], "")
                                      for r in summary if r["method"] == m]
                    for m in methods},
                 "16.6 ms budget": [(50, LIMIT_MS, ""), (500, LIMIT_MS, "")]})
    passes = {}
    for m in methods:
        for g in ("p2g", "advection", "g2p", "grid_operations",
                  "density_correction"):
            passes[f"{label.get(m, m)} {g}"] = [
                (r["particles"] / 1e3, r[f"mean_{g}_ms"], "")
                for r in summary if r["method"] == m]
    svg_scatter(derived / "particle_sweep_p2g.svg",
                "Per-pass GPU time vs particle count (Standard FLIP)",
                "particles (thousands)", "mean GPU time (ms)",
                {k: v for k, v in passes.items() if "Standard" in k})
    memory = {}
    for key, name in [("app_device_local_bytes", "app VRAM"),
                      ("app_host_visible_bytes", "app host-visible"),
                      ("budget_device_local_usage_bytes",
                       "process VRAM (budget)")]:
        memory[name] = [(r["particles"] / 1e3, r[key] / MIB, "")
                        for r in summary
                        if r["method"] == methods[0] and r[key] is not None]
    svg_scatter(derived / "particle_sweep_memory.svg",
                f"GPU memory vs particle count ({label.get(methods[0])})",
                "particles (thousands)", "MiB", memory)

    print("| particles | method | runs | mean GPU frame (range) | P95 | sim | "
          "render | host FPS | vs Standard | C1 |")
    print("| --: | --- | --: | --: | --: | --: | --: | --: | --: | :-: |")
    for r in summary:
        vs = r["frame_ms_vs_standard"]
        vs_text = f"{vs:.3f}" if vs is not None else "NA"
        print(f"| {r['particles']} | {r['method']} | {r['runs']} | "
              f"{r['mean_gpu_frame_ms']:.2f} ms "
              f"({r['min_mean_gpu_frame_ms']:.2f}-"
              f"{r['max_mean_gpu_frame_ms']:.2f}) | "
              f"{r['p95_gpu_frame_ms']:.2f} | {r['mean_sim_gpu_ms']:.2f} | "
              f"{r['mean_render_gpu_ms']:.2f} | {r['host_fps']:.0f} | "
              f"{vs_text} | {'pass' if r['all_pass_c1'] else 'FAIL'} |")
    print()
    print("| particles | method | " + " | ".join(SIM_GROUPS) + " |")
    print("| --: | --- |" + " --: |" * len(SIM_GROUPS))
    for r in summary:
        print(f"| {r['particles']} | {r['method']} | "
              + " | ".join(f"{r[f'mean_{g}_ms']:.2f}" for g in SIM_GROUPS)
              + " |")
    print()
    print("| particles | method | app VRAM MiB | app host-visible MiB | "
          "process VRAM MiB | process host MiB |")
    print("| --: | --- | --: | --: | --: | --: |")
    for r in summary:
        cells = [f"{r[k] / MIB:.1f}" if r[k] is not None else "NA"
                 for k in MEMORY]
        print(f"| {r['particles']} | {r['method']} | " + " | ".join(cells)
              + " |")
    print()
    for s in scaling:
        if s["unit"] == "ms":
            print(f"{s['method']:9s} {s['quantity']:28s} "
                  f"{s['per_100k_particles']:.3f} ms per 100k, "
                  f"fixed {s['fixed']:.2f} ms")
        else:
            print(f"{s['method']:9s} {s['quantity']:28s} "
                  f"{s['per_particle']:.1f} B per particle, "
                  f"fixed {s['fixed'] / MIB:.1f} MiB")
    print(f"Wrote {derived}")


if __name__ == "__main__":
    main()
