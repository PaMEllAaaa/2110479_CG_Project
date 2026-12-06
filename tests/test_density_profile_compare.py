"""Tests for physical-time-aligned vertical density-profile comparison."""

import unittest

from tools.compare_density_profiles import compare_profiles


class DensityProfileCompareTest(unittest.TestCase):
    def test_equal_profiles_have_zero_error_at_matching_times(self):
        profiles = [
            (0.0, (5.0, 5.0), 0),
            (1.0, (8.0, 2.0), 1),
        ]
        comparisons = compare_profiles(profiles, profiles)
        self.assertEqual([item[2] for item in comparisons], [0.0, 0.0])

    def test_interpolates_reference_at_candidate_simulation_time(self):
        reference = [
            (0.0, (10.0, 0.0), 0),
            (2.0, (0.0, 10.0), 2),
        ]
        candidate = [(1.0, (5.0, 5.0), 1)]
        comparisons = compare_profiles(reference, candidate)
        self.assertEqual(len(comparisons), 1)
        self.assertAlmostEqual(comparisons[0][2], 0.0)

    def test_reports_error_for_different_profiles(self):
        reference = [(1.0, (10.0, 0.0), 1)]
        candidate = [(1.0, (0.0, 10.0), 1)]
        comparisons = compare_profiles(reference, candidate)
        self.assertAlmostEqual(comparisons[0][2], 100.0)

    def test_ignores_nonoverlapping_candidate_times(self):
        reference = [(1.0, (10.0, 0.0), 1)]
        candidate = [(2.0, (10.0, 0.0), 2)]
        with self.assertRaisesRegex(ValueError, "no overlapping"):
            compare_profiles(reference, candidate)


if __name__ == "__main__":
    unittest.main()
