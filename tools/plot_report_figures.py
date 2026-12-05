"""Report figures for the Jacobi study (5.1) and the volume study (5.2).

Reads the raw benchmark CSVs (no GPU needed) and writes two SVGs in the
style of plot_rate_stability.py:

  results/2026-12-04_jacobi_rtx4060/derived/jacobi_divergence_time.svg
      (a) post-projection divergence RMS and (b) Jacobi GPU time vs the
      Jacobi iteration count, Standard FLIP vs ST-FLIP. Each point is the
      mean over 3 repeats of the per-run mean over 600 steps (the numbers in
      the report's Section 5.1 table); whiskers are min-max across repeats.

  results/2026-12-04_volume_cfl5_density_corr_rtx4060/derived/volume_loss_timeseries.svg
      particle-density volume loss vs simulated time (log scale) at CFL 5,
      both methods, with and without density correction. Each curve is the
      mean of 3 repeats, interpolated onto a common time grid.

Usage::

    python tools/plot_report_figures.py
"""

import argparse
import math
import re
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_runs import load_run, mean  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
JACOBI_DIR = ROOT / "results/2026-12-04_jacobi_rtx4060"
VOLUME_DIR = ROOT / "results/2026-12-04_volume_cfl5_rtx4060"
VOLUME_DC_DIR = ROOT / "results/2026-12-04_volume_cfl5_density_corr_rtx4060"

METHODS = [  # (method key, label, color, marker)
    ("standard", "Standard FLIP", "#257de0", "circle"),
    ("st-flip", "ST-FLIP", "#f47230", "square"),
]
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
FONT = "Segoe UI, Helvetica, Arial, sans-serif"


def marker(shape, x, y, color, tip):
    title = f"<title>{tip}</title>"
    if shape == "circle":
        return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" '
                f'stroke="white" stroke-width="2">{title}</circle>')
    return (f'<rect x="{x - 4.5:.1f}" y="{y - 4.5:.1f}" width="9" height="9" rx="1.5" '
            f'fill="{color}" stroke="white" stroke-width="2">{title}</rect>')


def svg_open(width, height, title, subtitle):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" font-family="{FONT}" font-size="12">',
            f'<rect width="{width}" height="{height}" fill="white"/>',
            f'<text x="18" y="24" font-size="15" font-weight="600" fill="{INK}">{title}</text>',
            f'<text x="18" y="43" fill="{INK2}">{subtitle}</text>']


def legend(s, entries, y=66, x0=18, spacing=150):
    for k, (label, color, dash, shape) in enumerate(entries):
        x = x0 + k * spacing
        s.append(f'<line x1="{x}" y1="{y}" x2="{x + 26}" y2="{y}" stroke="{color}" '
                 f'stroke-width="2" stroke-dasharray="{dash}"/>')
        if shape:
            s.append(marker(shape, x + 13, y, color, label))
        s.append(f'<text x="{x + 33}" y="{y + 4}" fill="{INK}">{label}</text>')


# --- Jacobi study ----------------------------------------------------------

JACOBI_RUN = re.compile(r"gpu_jacobi(?P<n>\d+)_r\d+_")


def jacobi_points():
    """{method: [(iterations, {key: (mean, min, max)})]} over repeats."""
    per = {}
    for path in sorted((JACOBI_DIR / "raw").glob("gpu_jacobi*.csv")):
        run = load_run(path)
        n = int(JACOBI_RUN.search(path.name)["n"])
        values = {k: mean([v for v in run.column(k) if v == v])
                  for k in ("post_projection_divergence_rms", "jacobi_gpu_ms")}
        per.setdefault(run.method, {}).setdefault(n, []).append(values)
    out = {}
    for method, by_n in per.items():
        rows = []
        for n in sorted(by_n):
            reps = by_n[n]
            rows.append((n, {k: (mean([r[k] for r in reps]),
                                 min(r[k] for r in reps),
                                 max(r[k] for r in reps)) for k in reps[0]}))
        out[method] = rows
    return out


def plot_jacobi(out):
    data = jacobi_points()
    pw, ph, left, top, gap = 330, 230, 70, 100, 80
    width, height = left + 2 * pw + gap + 30, top + ph + 62
    x_min, x_max = 0, 110
    panels = [
        ("(a) Post-projection divergence RMS (log scale)",
         "post_projection_divergence_rms", True, 0.03, 1.5,
         [0.03, 0.1, 0.3, 1.0], ""),
        ("(b) Jacobi GPU time per step", "jacobi_gpu_ms", False, 0, 18,
         [0, 3, 6, 9, 12, 15, 18], " ms"),
    ]
    s = svg_open(width, height,
                 "Jacobi iterations: divergence and cost, Standard FLIP vs ST-FLIP",
                 "50k particles, 40³ grid, target CFL 5, 600 steps, no density "
                 "correction, RTX 4060 Laptop GPU. Mean of 3 repeats; whiskers = min–max.")
    legend(s, [(label, color, "6 4" if m == "standard" else "", shape)
               for m, label, color, shape in METHODS])
    for i, (title, key, log, y_min, y_max, ticks, unit) in enumerate(panels):
        x0 = left + i * (pw + gap)

        def sx(n):
            return x0 + (n - x_min) / (x_max - x_min) * pw

        def sy(v):
            if log:
                f = (math.log10(v) - math.log10(y_min)) / (math.log10(y_max) - math.log10(y_min))
            else:
                f = (v - y_min) / (y_max - y_min)
            return top + ph - f * ph

        s.append(f'<text x="{x0}" y="{top - 12}" font-weight="600" fill="{INK}">{title}</text>')
        for v in ticks:
            y = sy(v)
            s.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + pw}" y2="{y:.1f}" '
                     f'stroke="{AXIS if v == ticks[0] else GRID}"/>')
            s.append(f'<text x="{x0 - 6}" y="{y + 4:.1f}" text-anchor="end" fill="{INK2}">'
                     f'{v:g}{unit}</text>')
        for n in (20, 40, 50, 100):
            x = sx(n)
            s.append(f'<line x1="{x:.1f}" y1="{top + ph}" x2="{x:.1f}" y2="{top + ph + 4}" '
                     f'stroke="{AXIS}"/>')
            s.append(f'<text x="{x:.1f}" y="{top + ph + 17}" text-anchor="middle" '
                     f'fill="{INK}">{n}</text>')
        s.append(f'<text x="{x0 + pw / 2}" y="{top + ph + 40}" text-anchor="middle" '
                 f'fill="{INK2}">Jacobi iterations</text>')
        for method, label, color, shape in METHODS:
            rows = data[method]
            dash = "6 4" if method == "standard" else ""
            pts = [(sx(n), sy(v[key][0])) for n, v in rows]
            for (n, v), (x, _) in zip(rows, pts):
                lo, hi = sy(v[key][1]), sy(v[key][2])
                if abs(lo - hi) > 1:
                    s.append(f'<line x1="{x:.1f}" y1="{lo:.1f}" x2="{x:.1f}" y2="{hi:.1f}" '
                             f'stroke="{color}" stroke-width="1.5" opacity="0.7"/>')
            s.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" '
                     f'fill="none" stroke="{color}" stroke-width="2" '
                     f'stroke-dasharray="{dash}" stroke-linejoin="round"/>')
            for (n, v), (x, y) in zip(rows, pts):
                fmtv = f"{v[key][0]:.3g}{unit}"
                s.append(marker(shape, x, y, color, f"{label}, {n} iterations: {fmtv}"))
                if key == "post_projection_divergence_rms":
                    dy = -10 if method == "standard" else 18
                    if n == 20:
                        dy = 18 if method == "standard" else -10
                    s.append(f'<text x="{x + 7:.1f}" y="{y + dy:.1f}" font-size="10.5" '
                             f'fill="{INK}">{v[key][0]:.3g}</text>')
    s.append("</svg>")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(s), encoding="utf-8")
    print(f"wrote {out}")


# --- Volume study ----------------------------------------------------------

def interp(ts, vs, t):
    if t <= ts[0]:
        return vs[0]
    for k in range(1, len(ts)):
        if ts[k] >= t:
            f = (t - ts[k - 1]) / (ts[k] - ts[k - 1]) if ts[k] > ts[k - 1] else 1.0
            return vs[k - 1] + f * (vs[k] - vs[k - 1])
    return vs[-1]


def volume_curves(grid):
    curves = {}
    for corrected, folder in ((False, VOLUME_DIR), (True, VOLUME_DC_DIR)):
        for path in sorted((folder / "raw").glob("gpu_*.csv")):
            run = load_run(path)
            ts = run.column("simulation_time_sec")
            vs = run.column("fluid_volume_loss_percent")
            pairs = [(t, v) for t, v in zip(ts, vs) if t == t and v == v]
            curves.setdefault((run.method, corrected), []).append(
                ([t for t, _ in pairs], [v for _, v in pairs]))
    out = {}
    for key, runs in curves.items():
        end = min(r[0][-1] for r in runs)
        out[key] = [(t, mean([interp(r[0], r[1], t) for r in runs]))
                    for t in grid if t <= end]
    return out


def plot_volume(out):
    t_min, t_max = 0.05, 60.0
    grid = [t_min * (t_max / t_min) ** (k / 199) for k in range(200)]
    data = volume_curves(grid)
    pw, ph, left, top = 640, 280, 70, 120
    width, height = left + pw + 110, top + ph + 62
    s = svg_open(width, height,
                 "Volume loss over time at CFL 5, with and without density correction",
                 "50k particles, 40³ grid, Jacobi 40, 1,800 steps, RTX 4060 Laptop GPU. "
                 "Particle-density volume metric; mean of 3 repeats per curve.")
    legend(s, [(label, color, "", None) for _, label, color, _ in METHODS]
           + [("density correction on", INK2, "", None),
              ("off", INK2, "6 4", None)], spacing=165)

    def sx(t):
        return left + (math.log10(t) - math.log10(t_min)) / (
            math.log10(t_max) - math.log10(t_min)) * pw

    def sy(v):
        return top + ph - v / 100.0 * ph

    for v in range(0, 101, 20):
        y = sy(v)
        s.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" '
                 f'stroke="{AXIS if v == 0 else GRID}"/>')
        s.append(f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" fill="{INK2}">{v}%</text>')
    y5 = sy(5)
    s.append(f'<line x1="{left}" y1="{y5:.1f}" x2="{left + pw}" y2="{y5:.1f}" '
             f'stroke="#2e9e4f" stroke-dasharray="2 3"/>')
    s.append(f'<text x="{left + pw - 4}" y="{y5 - 5:.1f}" text-anchor="end" font-size="10.5" '
             f'fill="#2e9e4f">C4 target ≤ 5%</text>')
    # Floor impact window (0.17-0.35 s) named in the report.
    xa, xb = sx(0.17), sx(0.35)
    s.append(f'<rect x="{xa:.1f}" y="{top}" width="{xb - xa:.1f}" height="{ph}" '
             f'fill="#999999" opacity="0.12"/>')
    s.append(f'<text x="{(xa + xb) / 2:.1f}" y="{top - 6}" text-anchor="middle" '
             f'font-size="10.5" fill="{INK2}">floor impact</text>')
    for t in (0.1, 0.3, 1, 3, 10, 30):
        x = sx(t)
        s.append(f'<line x1="{x:.1f}" y1="{top + ph}" x2="{x:.1f}" y2="{top + ph + 4}" '
                 f'stroke="{AXIS}"/>')
        s.append(f'<text x="{x:.1f}" y="{top + ph + 17}" text-anchor="middle" '
                 f'fill="{INK}">{t:g}</text>')
    s.append(f'<text x="{left + pw / 2}" y="{top + ph + 40}" text-anchor="middle" '
             f'fill="{INK2}">simulated time (s, log scale)</text>')
    labels = []
    for method, label, color, _ in METHODS:
        for corrected in (False, True):
            pts = data[(method, corrected)]
            dash = "" if corrected else "6 4"
            s.append(f'<polyline points="{" ".join(f"{sx(t):.1f},{sy(v):.1f}" for t, v in pts)}" '
                     f'fill="none" stroke="{color}" stroke-width="2" stroke-dasharray="{dash}" '
                     f'stroke-linejoin="round"><title>{label}, correction '
                     f'{"on" if corrected else "off"}</title></polyline>')
            labels.append((sy(pts[-1][1]), sx(pts[-1][0]), color,
                           f'{pts[-1][1]:.0f}% {"ST" if method == "st-flip" else "Std"}'
                           f'{"" if corrected else ", off"}'))
    # End labels, nudged apart so they do not overlap.
    labels.sort()
    last = -1e9
    for y, x, color, text in labels:
        y = max(y, last + 13)
        last = y
        s.append(f'<text x="{x + 6:.1f}" y="{y + 4:.1f}" font-size="10.5" fill="{color}">{text}</text>')
    s.append("</svg>")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(s), encoding="utf-8")
    print(f"wrote {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args(argv)
    plot_jacobi(JACOBI_DIR / "derived/jacobi_divergence_time.svg")
    plot_volume(VOLUME_DC_DIR / "derived/volume_loss_timeseries.svg")


if __name__ == "__main__":
    main()
