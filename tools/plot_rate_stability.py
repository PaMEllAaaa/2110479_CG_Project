"""Rate-stability figure for the report: target CFL vs volume loss and GPU step time.

Reads <experiment>/derived/cfl_sweep_summary.csv (written by
analyze_cfl_sweep.py; no GPU needed) and writes
<experiment>/derived/rate_stability.svg: three small-multiple panels sharing the
x axis (target CFL, with the mean dt over the first 3 simulated seconds under
each tick):

  (a) volume loss at t = 3 s (dam-break phase)
  (b) volume loss, settled (mean of the last 10% of steps)
  (c) mean GPU step time

Lines are means over repeats; whiskers show the min-max across repeats.

Usage:
  python tools/plot_rate_stability.py results/2026-12-04_cfl_sweep_rtx4060
"""

import argparse
import csv
from pathlib import Path

SERIES = [  # (method key, label, color, dash, marker)
    ("standard", "Standard FLIP", "#257de0", "6 4", "circle"),
    ("st-flip", "ST-FLIP", "#f47230", "", "square"),
]
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

PANELS = [
    ("(a) Volume loss at t = 3 s", "volume_loss_at_window_percent", "%", 0, 80, 20),
    ("(b) Volume loss, settled", "volume_loss_tail_percent", "%", 0, 80, 20),
    ("(c) Mean GPU step time", "mean_gpu_frame_ms", " ms", 0, 70, 10),
]


def load(path):
    data = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            data.setdefault(row["method"], []).append(
                {k: (float(v) if k != "method" and v not in ("True", "False") else v)
                 for k, v in row.items()})
    for rows in data.values():
        rows.sort(key=lambda r: r["target_cfl"])
    return data


def marker(shape, x, y, color, tip):
    title = f"<title>{tip}</title>"
    if shape == "circle":
        return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" '
                f'stroke="white" stroke-width="2">{title}</circle>')
    return (f'<rect x="{x - 4.5:.1f}" y="{y - 4.5:.1f}" width="9" height="9" rx="1.5" '
            f'fill="{color}" stroke="white" stroke-width="2">{title}</rect>')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("experiment", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    derived = args.experiment / "derived"
    data = load(derived / "cfl_sweep_summary.csv")
    out = args.out or derived / "rate_stability.svg"

    cfls = [r["target_cfl"] for r in data["standard"]]
    # Mean dt over the first 3 s, averaged over both methods, for the x labels.
    dt_ms = {c: 1000 * sum(r["mean_dt_window"] for m in data.values()
                           for r in m if r["target_cfl"] == c) / len(data)
             for c in cfls}

    pw, ph = 270, 220            # plot area per panel
    left, top, gap = 58, 100, 62
    width = left + 3 * pw + 2 * gap + 20
    height = top + ph + 78
    x_min, x_max = 0, 11

    def sx(i, c):
        return left + i * (pw + gap) + (c - x_min) / (x_max - x_min) * pw

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
         f'viewBox="0 0 {width} {height}" font-family="Segoe UI, Helvetica, Arial, sans-serif" '
         f'font-size="12">',
         f'<rect width="{width}" height="{height}" fill="white"/>',
         f'<text x="{left - 40}" y="24" font-size="15" font-weight="600" fill="{INK}">'
         f'Rate stability: Standard FLIP vs ST-FLIP across target CFL</text>',
         f'<text x="{left - 40}" y="43" fill="{INK2}">50k particles, 40³ grid, Jacobi 40, '
         f'density correction on, RTX 4060 Laptop GPU. Mean of 2 repeats; whiskers = min–max. '
         f'All 20 runs stable.</text>']

    # Legend (below the subtitle), marker + dash so identity is not color-alone.
    lx = left - 40
    for k, (_, label, color, dash, shape) in enumerate(SERIES):
        x = lx + k * 140
        s.append(f'<line x1="{x}" y1="66" x2="{x + 26}" y2="66" stroke="{color}" '
                 f'stroke-width="2" stroke-dasharray="{dash}"/>')
        s.append(marker(shape, x + 13, 66, color, label))
        s.append(f'<text x="{x + 33}" y="70" fill="{INK}">{label}</text>')

    for i, (title, key, unit, y_min, y_max, step) in enumerate(PANELS):
        x0 = left + i * (pw + gap)

        def sy(v):
            return top + ph - (v - y_min) / (y_max - y_min) * ph

        s.append(f'<text x="{x0}" y="{top - 10}" font-weight="600" fill="{INK}">{title}</text>')
        v = y_min
        while v <= y_max + 1e-9:
            y = sy(v)
            s.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + pw}" y2="{y:.1f}" '
                     f'stroke="{GRID if v > y_min else AXIS}"/>')
            s.append(f'<text x="{x0 - 6}" y="{y + 4:.1f}" text-anchor="end" fill="{INK2}">'
                     f'{v:g}{unit}</text>')
            v += step
        for c in cfls:
            x = sx(i, c)
            s.append(f'<line x1="{x:.1f}" y1="{top + ph}" x2="{x:.1f}" y2="{top + ph + 4}" '
                     f'stroke="{AXIS}"/>')
            s.append(f'<text x="{x:.1f}" y="{top + ph + 17}" text-anchor="middle" '
                     f'fill="{INK}">{c:g}</text>')
            s.append(f'<text x="{x:.1f}" y="{top + ph + 31}" text-anchor="middle" '
                     f'font-size="10.5" fill="{INK2}">{dt_ms[c]:.0f}</text>')
        s.append(f'<text x="{x0 + pw / 2}" y="{top + ph + 50}" text-anchor="middle" '
                 f'fill="{INK2}">target CFL (mean dt, first 3 s, ms)</text>')

        for method, label, color, dash, shape in SERIES:
            rows = data[method]
            pts = [(sx(i, r["target_cfl"]), sy(r[key])) for r in rows]
            for r, (x, _) in zip(rows, pts):  # whiskers
                lo, hi = sy(r[key + "_min"]), sy(r[key + "_max"])
                if abs(lo - hi) > 1:
                    s.append(f'<line x1="{x:.1f}" y1="{lo:.1f}" x2="{x:.1f}" y2="{hi:.1f}" '
                             f'stroke="{color}" stroke-width="1.5" opacity="0.7"/>')
            s.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" '
                     f'fill="none" stroke="{color}" stroke-width="2" '
                     f'stroke-dasharray="{dash}" stroke-linejoin="round"/>')
            for r, (x, y) in zip(rows, pts):
                tip = (f"{label}, CFL {r['target_cfl']:g}: {r[key]:.1f}{unit} "
                       f"(dt {1000 * r['mean_dt_window']:.1f} ms)")
                s.append(marker(shape, x, y, color, tip))
            # Direct label at the CFL 10 end.
            x_end, y_end = pts[-1]
            s.append(f'<text x="{x_end - 8:.1f}" y="{y_end + (-10 if method == "standard" else 18):.1f}" '
                     f'text-anchor="end" font-size="11" fill="{INK}">'
                     f'{rows[-1][key]:.0f}{unit}</text>')

    s.append("</svg>")
    out.write_text("\n".join(s), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
