"""Runs the C++ particle-density volume metric test if it has been built."""

import subprocess
import unittest
from pathlib import Path

EXE = (Path(__file__).resolve().parents[1] / "build" / "Release"
       / "cg_fluid_volume_test.exe")


class FluidVolumeMetricTest(unittest.TestCase):
    @unittest.skipUnless(EXE.is_file(), "run make.bat build first")
    def test_known_volumes(self):
        result = subprocess.run([str(EXE)], capture_output=True, text=True,
                                check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
