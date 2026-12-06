"""Tests for experiment manifests and the raw/derived results layout."""

import json
import tempfile
import unittest
from pathlib import Path

from tools.compare_density_profiles import default_output
from tools.results_manifest import header_fields, read_header, write_manifest

HEADER = (
    "# scene=dam,dam_block=0.12:0.42,0.12:0.68,grid=40x40x40,"
    "pressure_iterations=20,particle_count=50000,steps=600,method=standard\n"
    "# target_cfl=5,bandwidth=estimated-model\n"
    "# device=NVIDIA GeForce RTX 4060 Laptop GPU,method=standard-flip\n"
    "step,dt\n1,0.01\n"
)


class ResultsManifestTest(unittest.TestCase):
    def test_header_fields_ignore_commas_inside_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.csv"
            path.write_text(HEADER, encoding="utf-8")
            lines = read_header(path)
        self.assertEqual(len(lines), 3)
        fields = header_fields(lines)
        self.assertEqual(fields["device"], "NVIDIA GeForce RTX 4060 Laptop GPU")
        self.assertEqual(fields["grid"], "40x40x40")
        self.assertEqual(fields["pressure_iterations"], "20")
        self.assertEqual(fields["target_cfl"], "5")
        # The first occurrence wins.
        self.assertEqual(fields["method"], "standard")

    def test_manifest_lists_raw_and_derived_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / "2026-12-04_demo"
            (exp / "raw").mkdir(parents=True)
            (exp / "derived").mkdir()
            (exp / "raw" / "a.csv").write_text(HEADER, encoding="utf-8")
            (exp / "derived" / "b.csv").write_text("x\n1\n", encoding="utf-8")
            git = {"commit": "abc", "branch": "b", "dirty": False,
                   "dirty_files": []}
            path = write_manifest(exp, params={"grid": 40}, git=git,
                                  created="2026-12-04T00:00:00+07:00")
            manifest = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["experiment"], "2026-12-04_demo")
        self.assertEqual(manifest["git"]["commit"], "abc")
        self.assertEqual(manifest["devices"],
                         ["NVIDIA GeForce RTX 4060 Laptop GPU"])
        self.assertEqual([e["file"] for e in manifest["raw"]], ["raw/a.csv"])
        self.assertEqual([e["file"] for e in manifest["derived"]],
                         ["derived/b.csv"])
        self.assertEqual(len(manifest["raw"][0]["sha256"]), 64)

    def test_density_error_goes_to_derived_for_raw_inputs(self):
        candidate = Path("results/exp/raw/gpu_x_r1_st-flip.csv")
        self.assertEqual(
            default_output(candidate),
            Path("results/exp/derived/gpu_x_r1_st-flip_density_profile_error.csv"),
        )
        loose = Path("results/_scratch/run.csv")
        self.assertEqual(
            default_output(loose),
            Path("results/_scratch/run_density_profile_error.csv"),
        )


if __name__ == "__main__":
    unittest.main()
