"""Tests for the CFL-sweep, density-reference and speedup analysis scripts.

They run on synthetic benchmark CSVs written in the same format as
cg_particle_preview.exe --benchmark, so no GPU is needed.
"""

import contextlib
import csv
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from tools import (analyze_cfl_sweep, analyze_speedup, benchmark_runs,
                   compare_density_to_reference)

PARTICLES = 1600
SLICES = 16


def synthetic_profile(time, bias):
    """Particles fall from the upper slices to the floor as time goes on."""
    settle = min(1.0, time / 2.0)
    weights = []
    for index in range(SLICES):
        start = max(0.0, 8.0 - index)  # column at t=0: slices 0..7
        end = 1.0 if index < 2 else 0.0  # settled layer: slices 0..1
        weights.append(start * (1 - settle) + 8.0 * end * settle + 0.01)
    weights[0] += bias
    total = sum(weights)
    counts = [int(PARTICLES * w / total) for w in weights]
    counts[0] += PARTICLES - sum(counts)
    return counts


def write_run(path, method, target_cfl, steps, *, blow_up_at=None,
              volume_rate=1.0, frame_ms=10.0, with_volume=True, bias=0.0):
    """Write a CSV whose dt follows the benchmark's CFL rule (dt <= 0.1)."""
    header_method = ("standard-flip-pic-baseline" if method == "standard"
                     else method)
    columns = ["step", "simulation_time_sec", "dt", "max_speed", "cfl"]
    if with_volume:
        columns += ["fluid_volume", "fluid_volume_loss_percent",
                    "fluid_density_ratio"]
    columns += ["phase_field_volume_loss_percent", "grid_deposit_particle_delta",
                "particles_inside_obstacles", "post_projection_divergence_rms",
                "gpu_frame_time_ms", "host_wall_time_ms"]
    columns += [f"slice_particles_y_{i}" for i in range(SLICES)]
    rows = []
    time = 0.0
    for step in range(1, steps + 1):
        if blow_up_at is not None and step >= blow_up_at:
            break  # the benchmark throws and stops writing rows
        speed = 4.0 if time < 2.0 else 0.4
        dt = min(0.1, target_cfl / (40 * speed))
        time += dt
        # Loss builds up during the dam break, then stays put.
        loss = volume_rate * target_cfl * min(time, 2.0)
        row = {"step": step, "simulation_time_sec": time, "dt": dt,
               "max_speed": speed, "cfl": speed * dt * 40,
               "fluid_volume": 0.12 * (1 - loss / 100),
               "fluid_volume_loss_percent": loss, "fluid_density_ratio": 1.0,
               "phase_field_volume_loss_percent": (
                   "nan" if method == "standard" else 0.1),
               "grid_deposit_particle_delta": 0,
               "particles_inside_obstacles": 0,
               "post_projection_divergence_rms": 0.1,
               "gpu_frame_time_ms": frame_ms,
               "host_wall_time_ms": frame_ms * 3}
        for index, count in enumerate(
                synthetic_profile(time, bias * target_cfl)):
            row[f"slice_particles_y_{index}"] = count
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        handle.write(f"# scene=test,grid=40x40x40,pressure_iterations=40,"
                     f"particle_count={PARTICLES},steps={steps},"
                     f"method={header_method},render_mode=surface\n")
        handle.write(f"# target_cfl={target_cfl:g},analytic_initial_volume=0.12\n")
        handle.write(f"# device=Test GPU,method={header_method}\n")
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def quiet(function, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args)


class SweepFixture(unittest.TestCase):
    """Standard blows up at CFL 8; ST-FLIP is stable up to CFL 10."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.exp = Path(self.tmp.name) / "2026-12-05_cfl_sweep"
        raw = self.exp / "raw"
        for cfl in (1, 2, 5, 8, 10):
            label = f"cfl{cfl}"
            for repeat in (1, 2):
                write_run(raw / f"gpu_sweep_{label}_r{repeat}_standard.csv",
                          "standard", cfl, 400,
                          blow_up_at=20 if cfl >= 8 else None,
                          frame_ms=10.0, bias=0.6)
                write_run(raw / f"gpu_sweep_{label}_r{repeat}_st-flip.csv",
                          "st-flip", cfl, 400, frame_ms=12.0, volume_rate=0.1,
                          bias=0.2)
        ref = Path(self.tmp.name) / "2026-12-05_density_ref" / "raw"
        self.references = [ref / f"gpu_ref_cfl0p25_r{r}_standard.csv"
                           for r in (1, 2)]
        for path in self.references:
            write_run(path, "standard", 0.25, 2000)
        self.out = Path(self.tmp.name) / "out"

    def tearDown(self):
        self.tmp.cleanup()


class CflSweepTest(SweepFixture):
    def test_max_stable_cfl_per_method(self):
        records, summary = quiet(analyze_cfl_sweep.main,
                                 [str(self.exp), "--out", str(self.out)])
        self.assertEqual(analyze_cfl_sweep.max_cfl(summary, "standard",
                                                   "all_stable"), 5)
        self.assertEqual(analyze_cfl_sweep.max_cfl(summary, "st-flip",
                                                   "all_stable"), 10)
        unstable = [r for r in records if not r["stable"]]
        self.assertEqual(len(unstable), 4)
        self.assertIn("stopped after 19/400 steps", unstable[0]["reasons"])
        for name in ("cfl_sweep_runs.csv", "cfl_sweep_summary.csv",
                     "cfl_dt_vs_volume.svg", "cfl_dt_vs_frame_time.svg"):
            self.assertTrue((self.out / name).is_file(), name)

    def test_volume_limit_and_dt_grow_with_cfl(self):
        _, summary = quiet(analyze_cfl_sweep.main,
                           [str(self.exp), "--out", str(self.out)])
        st = [r for r in summary if r["method"] == "st-flip"]
        dts = [r["mean_dt_window"] for r in st]
        self.assertEqual(dts, sorted(dts))
        # ST-FLIP loses 0.1 * CFL * 2 %, Standard 1.0 * CFL * 2 %, so
        # Standard passes the 5% limit at CFL 1 and 2 only.
        self.assertAlmostEqual(st[2]["volume_loss_at_window_percent"], 1.0,
                               delta=0.01)
        self.assertEqual(analyze_cfl_sweep.max_cfl(summary, "st-flip",
                                                   "all_volume_ok"), 10)
        self.assertEqual(analyze_cfl_sweep.max_cfl(summary, "standard",
                                                   "all_volume_ok"), 2)

    def test_manifest_failure_without_csv_counts_as_unstable(self):
        manifest = {"params": {"failed_runs": [{
            "csv": "gpu_sweep_cfl20_r1_st-flip.csv", "method": "st-flip",
            "target_cfl": 20, "repeat": 1, "steps": 400, "returncode": 1}]}}
        (self.exp / "manifest.json").write_text(json.dumps(manifest))
        records, summary = quiet(analyze_cfl_sweep.main,
                                 [str(self.exp), "--out", str(self.out)])
        failed = [r for r in records if r["target_cfl"] == 20]
        self.assertEqual(len(failed), 1)
        self.assertFalse(failed[0]["stable"])
        self.assertEqual(analyze_cfl_sweep.max_cfl(summary, "st-flip",
                                                   "all_stable"), 10)

    def test_nan_column_from_step_one_is_not_a_blow_up(self):
        run = benchmark_runs.load_run(
            self.exp / "raw" / "gpu_sweep_cfl1_r1_standard.csv")
        stable, _, reasons = benchmark_runs.assess(
            run, benchmark_runs.StabilityLimits())
        self.assertTrue(stable, reasons)
        self.assertEqual(run.method, "standard")


class DensityReferenceTest(SweepFixture):
    def test_errors_grow_with_bias_and_noise_floor_is_zero(self):
        args = ["--reference", str(self.references[0]),
                "--reference", str(self.references[1]),
                str(self.exp), "--out", str(self.out)]
        records, summary = quiet(compare_density_to_reference.main, args)
        noise = [r for r in summary if r["method"] == "reference-noise"]
        self.assertAlmostEqual(noise[0]["mean_error_percent"], 0.0)
        st = {r["target_cfl"]: r["mean_error_percent"]
              for r in summary if r["method"] == "st-flip"}
        self.assertLess(st[1], st[10])
        # Standard has 3x the bias of ST-FLIP at the same CFL.
        std = {r["target_cfl"]: r["mean_error_percent"]
               for r in summary if r["method"] == "standard"}
        self.assertGreater(std[5], st[5])
        self.assertTrue((self.out / "density_vs_reference"
                         / "gpu_sweep_cfl5_r1_st-flip.csv").is_file())
        # The blown-up Standard runs stop before t = 3 s and say so.
        short = [r for r in records
                 if r["method"] == "standard" and r["target_cfl"] == 8]
        self.assertIn("only covers", short[0]["note"])


class SpeedupTest(SweepFixture):
    def test_speedup_per_simulated_second(self):
        costs, summary = quiet(analyze_speedup.main,
                               [str(self.exp), "--out", str(self.out)])
        gpu = next(r for r in summary if r["timing"] == "gpu")
        self.assertEqual(gpu["baseline"], "standard@CFL5")
        self.assertEqual(gpu["candidate"], "st-flip@CFL10")
        # Cost = frame_ms / dt. For t < 2 s speed is 4, so dt = CFL / 160:
        # Standard@5 runs 32 steps/s at 10 ms, ST@10 16 steps/s at 12 ms.
        # After 2 s both hit the 0.1 s dt cap (10 steps/s).
        expected_base = (10.0 * 2 / (5 / 160) + 10.0 * 1 / 0.1) / 3
        expected_cand = (12.0 * 2 / (10 / 160) + 12.0 * 1 / 0.1) / 3
        self.assertAlmostEqual(gpu["baseline_ms_per_sim_sec"], expected_base,
                               delta=expected_base * 0.02)
        self.assertAlmostEqual(gpu["candidate_ms_per_sim_sec"], expected_cand,
                               delta=expected_cand * 0.02)
        self.assertAlmostEqual(gpu["speedup"], expected_base / expected_cand,
                               delta=0.05)

    def test_unstable_point_needs_allow_unstable(self):
        _, summary = quiet(analyze_speedup.main,
                           [str(self.exp), "--out", str(self.out),
                            "--baseline-cfl", "8"])
        gpu = next(r for r in summary if r["timing"] == "gpu")
        self.assertIsNone(gpu["speedup"])


class CumulativeTest(unittest.TestCase):
    def test_partial_last_step_is_prorated(self):
        run = benchmark_runs.Run(path=Path("x.csv"), method="m", repeat=1,
                                 header={})
        run.rows = [{"simulation_time_sec": 1.0, "t": 10.0},
                    {"simulation_time_sec": 2.0, "t": 10.0},
                    {"simulation_time_sec": 4.0, "t": 10.0}]
        self.assertAlmostEqual(
            benchmark_runs.cumulative_until(run, "t", 3.0), 25.0)
        self.assertIsNone(benchmark_runs.cumulative_until(run, "t", 5.0))
        self.assertTrue(math.isclose(
            benchmark_runs.value_at_time(run, "t", 3.0), 10.0))


if __name__ == "__main__":
    unittest.main()
