"""Shared loading and stability checks for GPU benchmark CSVs.

Used by analyze_cfl_sweep.py, compare_density_to_reference.py and
analyze_speedup.py. A benchmark CSV (written by
``cg_particle_preview.exe --benchmark``) starts with ``#`` header lines holding
``key=value`` pairs (method, steps, target_cfl, device, ...), followed by one
row per simulation step. ``simulation_time_sec`` is the time at the *end* of
the step, so step ``i`` covers ``(t[i-1], t[i]]`` with ``t[0] = 0``.

Older CSVs (before the particle-density volume metric) have no
``fluid_volume_loss_percent`` column; volume results are then reported as
missing rather than replaced by the occupied-cell proxy.
"""

import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

RUN_NAME = re.compile(
    r"gpu_(?P<tag>.+?)_r(?P<repeat>\d+)_(?P<method>[a-z-]+)\.csv$")
VOLUME_COLUMN = "fluid_volume_loss_percent"
METHOD_ALIASES = {"standard-flip-pic-baseline": "standard"}


@dataclass
class StabilityLimits:
    """What counts as a stable run. Defaults are explained in the docs.

    - the run wrote every step its header asked for (the benchmark throws and
      exits on non-finite particles or divergence, leaving a short CSV);
    - every value in the row is finite;
    - max particle speed stays below ``max_speed`` (free fall from the top of
      the unit domain reaches about 4.4 m/s; the 2026-12-04 Jacobi runs peaked
      at 5.1 m/s);
    - no particle leaves the P2G grid (``grid_deposit_particle_delta == 0``);
    - at most ``max_obstacle_fraction`` of particles sit inside an obstacle.
    The volume limit is checked separately (``volume_ok``), so a run can be
    stable but still lose too much volume.
    """

    max_speed: float = 10.0
    max_obstacle_fraction: float = 0.005
    volume_limit_percent: float = 5.0


@dataclass
class Run:
    path: Path
    method: str
    repeat: int
    header: dict
    rows: list = field(default_factory=list)
    truncated_rows: int = 0
    failure: dict | None = None  # from manifest params.failed_runs

    @property
    def name(self):
        return self.path.name

    @property
    def expected_steps(self):
        value = self.header.get("steps")
        return int(float(value)) if value is not None else None

    @property
    def target_cfl(self):
        value = self.header.get("target_cfl")
        return float(value) if value is not None else math.nan

    @property
    def particle_count(self):
        value = self.header.get("particle_count")
        return int(float(value)) if value is not None else None

    def has(self, column):
        return bool(self.rows) and column in self.rows[0]

    def column(self, column):
        return [row[column] for row in self.rows]

    @property
    def end_time(self):
        return self.rows[-1]["simulation_time_sec"] if self.rows else 0.0


def parse_header(lines):
    """Return key=value pairs from the `#` lines; the first occurrence wins.

    Values that contain commas (dam_block, cube_obstacle) are cut at the first
    comma, which is fine for the simple fields the analysis needs.
    """
    header = {}
    for line in lines:
        for item in line.lstrip("#").strip().split(","):
            key, sep, value = item.partition("=")
            if sep and key.strip() and key.strip() not in header:
                header[key.strip()] = value.strip()
    return header


def _float(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


def load_run(path):
    path = Path(path)
    with path.open(encoding="utf-8", errors="replace") as handle:
        lines = handle.read().splitlines()
    header_lines = [line for line in lines if line.startswith("#")]
    body = [line for line in lines if line and not line.startswith("#")]
    header = parse_header(header_lines)
    match = RUN_NAME.search(path.name)
    # The driver's file names use the CLI method names (standard, st-flip);
    # the header spells Standard as standard-flip-pic-baseline.
    method = match["method"] if match else METHOD_ALIASES.get(
        header.get("method"), header.get("method") or "unknown")
    repeat = int(match["repeat"]) if match else 1
    run = Run(path=path, method=method, repeat=repeat, header=header)
    if not body:
        return run
    columns = next(csv.reader([body[0]]))
    for record in csv.reader(body[1:]):
        # A crash can leave a half-written last line.
        if len(record) != len(columns):
            run.truncated_rows += 1
            continue
        # Duplicate column names (projection_gpu_ms, ...) keep the last value,
        # which is the grouped total, matching csv.DictReader.
        run.rows.append({name: _float(value)
                         for name, value in zip(columns, record)})
    return run


def load_failures(exp_dir):
    """Failed runs recorded by run_gpu_pair.py --keep-going, keyed by file."""
    manifest = Path(exp_dir) / "manifest.json"
    if not manifest.is_file():
        return {}
    data = json.loads(manifest.read_text(encoding="utf-8"))
    failed = data.get("params", {}).get("failed_runs", [])
    return {Path(item["csv"]).name: item for item in failed if "csv" in item}


def load_experiment(paths):
    """Load runs from experiment folders (their raw/) or single CSV files."""
    runs = []
    for path in map(Path, paths):
        if path.is_dir():
            raw = path / "raw" if (path / "raw").is_dir() else path
            failures = load_failures(path)
            for csv_path in sorted(raw.glob("gpu_*.csv")):
                run = load_run(csv_path)
                run.failure = failures.pop(csv_path.name, None)
                runs.append(run)
            # A failure that left no CSV at all still counts as unstable.
            for name, item in failures.items():
                header = {"method": item.get("method", "unknown"),
                          "target_cfl": str(item.get("target_cfl", "nan")),
                          "steps": str(item.get("steps", ""))}
                runs.append(Run(path=raw / name, method=header["method"],
                                repeat=int(item.get("repeat", 1)),
                                header=header, failure=item))
        elif path.is_file():
            runs.append(load_run(path))
        else:
            raise SystemExit(f"Not found: {path}")
    if not runs:
        raise SystemExit("No gpu_*.csv runs found")
    return runs


def cumulative_until(run, column, time_limit):
    """Sum ``column`` over steps up to simulation time ``time_limit``.

    The step that crosses ``time_limit`` contributes the fraction of its dt
    that lies inside the window. Returns None if the run ends earlier.
    """
    if run.end_time < time_limit:
        return None
    total = 0.0
    previous = 0.0
    for row in run.rows:
        now = row["simulation_time_sec"]
        value = row[column]
        if now <= time_limit:
            total += value
        else:
            span = now - previous
            if span > 0.0:
                total += value * (time_limit - previous) / span
            break
        previous = now
    return total


def rows_until(run, time_limit):
    return [row for row in run.rows if row["simulation_time_sec"] <= time_limit]


def value_at_time(run, column, time_limit):
    """Linear interpolation of ``column`` at ``time_limit`` (None if outside)."""
    previous = None
    for row in run.rows:
        now = row["simulation_time_sec"]
        if now >= time_limit:
            if previous is None or now == time_limit:
                # Before the first sample there is nothing to interpolate
                # from; use the first sample.
                return row[column]
            t0, v0 = previous
            ratio = (time_limit - t0) / (now - t0)
            return v0 + (row[column] - v0) * ratio
        previous = (now, row[column])
    return None


def percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return math.nan
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def assess(run, limits):
    """Return (stable, volume_ok, reasons). volume_ok is None without data."""
    reasons = []
    if run.failure is not None:
        reasons.append(f"benchmark exited with code {run.failure.get('returncode')}")
    expected = run.expected_steps
    if not run.rows:
        reasons.append("no data rows")
        return False, None, reasons
    if expected is not None and len(run.rows) < expected:
        reasons.append(f"stopped after {len(run.rows)}/{expected} steps")
    if run.truncated_rows:
        reasons.append(f"{run.truncated_rows} malformed row(s)")
    # A column that is already non-finite at step 1 is undefined for this
    # method (Standard writes NaN phase_field_volume_loss_percent), not a
    # blow-up.
    undefined = {k for k, v in run.rows[0].items() if not math.isfinite(v)}
    bad = sum(1 for row in run.rows for key, value in row.items()
              if key not in undefined and not math.isfinite(value))
    if bad:
        reasons.append(f"{bad} non-finite value(s)")
    speed = max(run.column("max_speed"))
    if speed > limits.max_speed:
        reasons.append(f"max speed {speed:.3g} > {limits.max_speed:g}")
    if run.has("grid_deposit_particle_delta"):
        delta = max(abs(v) for v in run.column("grid_deposit_particle_delta"))
        if delta > 0:
            reasons.append(f"{delta:.0f} particles missing from the P2G grid")
    if run.has("particles_inside_obstacles") and run.particle_count:
        inside = max(run.column("particles_inside_obstacles"))
        if inside > limits.max_obstacle_fraction * run.particle_count:
            reasons.append(f"{inside:.0f} particles inside obstacles")
    stable = not reasons
    volume_ok = None
    if run.has(VOLUME_COLUMN):
        volume_ok = tail_mean(run, VOLUME_COLUMN) <= limits.volume_limit_percent
    return stable, volume_ok, reasons


def tail_mean(run, column, fraction=0.1):
    values = run.column(column)
    tail = values[-max(1, int(len(values) * fraction)):]
    return sum(tail) / len(tail)


def mean(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return sum(values) / len(values) if values else math.nan


def fmt(value, digits=4):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def derived_dir(paths, override=None):
    """Default output folder: derived/ of the first experiment folder."""
    if override is not None:
        return Path(override)
    first = Path(paths[0])
    if first.is_file():
        first = first.parent.parent if first.parent.name == "raw" else first.parent
    return first / "derived"


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    for row in rows:  # union of keys, in first-seen order
        fieldnames += [key for key in row if key not in fieldnames]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames,
                                lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if v is None else v) for k, v in row.items()})


def svg_scatter(path, title, x_label, y_label, series, log_x=False):
    """Write a small dependency-free SVG chart.

    ``series`` maps a name to a list of (x, y, label) points; points of one
    series are joined in x order. Non-finite points are skipped.
    """
    colors = ["#2a6fdb", "#d9542b", "#2f9e5b", "#8a4fd0", "#b8860b"]
    width, height, left, right, top, bottom = 640, 400, 70, 150, 40, 55
    clean = {name: sorted((p for p in points
                           if p[0] is not None and p[1] is not None
                           and math.isfinite(p[0]) and math.isfinite(p[1])
                           and (not log_x or p[0] > 0)), key=lambda p: p[0])
             for name, points in series.items()}
    every = [p for points in clean.values() for p in points]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not every:
        path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
                        f'height="60"><text x="10" y="30">{title}: no data</text>'
                        "</svg>\n", encoding="utf-8")
        return
    fx = (lambda v: math.log10(v)) if log_x else (lambda v: v)
    xs = [fx(p[0]) for p in every]
    ys = [p[1] for p in every]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(0.0, min(ys)), max(ys)
    if x1 == x0:
        x0, x1 = x0 - 1, x1 + 1
    if y1 == y0:
        y1 = y0 + 1
    pw, ph = width - left - right, height - top - bottom

    def sx(v):
        return left + (fx(v) - x0) / (x1 - x0) * pw

    def sy(v):
        return top + ph - (v - y0) / (y1 - y0) * ph

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
           f'height="{height}" font-family="sans-serif" font-size="12">',
           f'<rect width="{width}" height="{height}" fill="white"/>',
           f'<text x="{left}" y="22" font-size="14">{title}</text>',
           f'<line x1="{left}" y1="{top + ph}" x2="{left + pw}" y2="{top + ph}" '
           'stroke="#444"/>',
           f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + ph}" stroke="#444"/>',
           f'<text x="{left + pw / 2}" y="{height - 12}" text-anchor="middle">'
           f'{x_label}</text>',
           f'<text x="16" y="{top + ph / 2}" text-anchor="middle" '
           f'transform="rotate(-90 16 {top + ph / 2})">{y_label}</text>']
    for i in range(5):
        yv = y0 + (y1 - y0) * i / 4
        xv_axis = x0 + (x1 - x0) * i / 4
        xv = 10 ** xv_axis if log_x else xv_axis
        out.append(f'<text x="{left - 6}" y="{sy(yv) + 4:.1f}" '
                   f'text-anchor="end">{yv:.3g}</text>')
        out.append(f'<line x1="{left}" y1="{sy(yv):.1f}" x2="{left + pw}" '
                   f'y2="{sy(yv):.1f}" stroke="#eee"/>')
        out.append(f'<text x="{sx(xv):.1f}" y="{top + ph + 18}" '
                   f'text-anchor="middle">{xv:.3g}</text>')
    for index, (name, points) in enumerate(clean.items()):
        color = colors[index % len(colors)]
        if len(points) > 1:
            coords = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y, _ in points)
            out.append(f'<polyline points="{coords}" fill="none" '
                       f'stroke="{color}" stroke-width="2"/>')
        for x, y, label in points:
            out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4" '
                       f'fill="{color}"/>')
            if label:
                out.append(f'<text x="{sx(x) + 6:.1f}" y="{sy(y) - 6:.1f}" '
                           f'fill="{color}">{label}</text>')
        ly = top + 16 * index + 8
        out.append(f'<rect x="{left + pw + 15}" y="{ly - 9}" width="10" '
                   f'height="10" fill="{color}"/>')
        out.append(f'<text x="{left + pw + 30}" y="{ly}">{name}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
