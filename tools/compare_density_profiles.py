"""Compare vertical particle-density profiles at matching simulation times."""

import argparse
import bisect
import csv
import math
from pathlib import Path


SLICE_PREFIX = "slice_particles_y_"


def load_profiles(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(
            csv.DictReader(
                line for line in stream if not line.startswith("#")
            )
        )
    if not rows:
        raise ValueError(f"{path} contains no benchmark rows")

    slice_columns = sorted(
        (name for name in rows[0] if name.startswith(SLICE_PREFIX)),
        key=lambda name: int(name[len(SLICE_PREFIX) :]),
    )
    if not slice_columns:
        raise ValueError(f"{path} contains no vertical particle slices")

    profiles = []
    for row in rows:
        time = float(row["simulation_time_sec"])
        profile = tuple(float(row[column]) for column in slice_columns)
        total = sum(profile)
        if not math.isfinite(time) or total <= 0.0:
            raise ValueError(f"{path} has an invalid time or empty slice profile")
        profiles.append((time, profile, int(row["step"])))
    if any(a[0] >= b[0] for a, b in zip(profiles, profiles[1:])):
        raise ValueError(f"{path} simulation times must increase strictly")
    return profiles


def interpolate_profile(profiles, times, target_time):
    upper = bisect.bisect_left(times, target_time)
    if upper == 0:
        if target_time != times[0]:
            return None
        return profiles[0][1]
    if upper == len(times):
        if target_time != times[-1]:
            return None
        return profiles[-1][1]
    if times[upper] == target_time:
        return profiles[upper][1]

    lower = upper - 1
    ratio = (target_time - times[lower]) / (times[upper] - times[lower])
    return tuple(
        profiles[lower][1][index] * (1.0 - ratio)
        + profiles[upper][1][index] * ratio
        for index in range(len(profiles[lower][1]))
    )


def compare_profiles(reference, candidate):
    if len(reference[0][1]) != len(candidate[0][1]):
        raise ValueError("Reference and candidate must have the same slice count")

    reference_times = [item[0] for item in reference]
    reference_total = sum(reference[0][1])
    candidate_total = sum(candidate[0][1])
    if not math.isclose(reference_total, candidate_total, rel_tol=0.0, abs_tol=0.5):
        raise ValueError("Reference and candidate must contain the same particles")

    comparisons = []
    for time, candidate_profile, step in candidate:
        reference_profile = interpolate_profile(reference, reference_times, time)
        if reference_profile is None:
            continue
        reference_sum = sum(reference_profile)
        candidate_sum = sum(candidate_profile)
        total_variation_percent = 50.0 * sum(
            abs(reference_profile[index] / reference_sum
                - candidate_profile[index] / candidate_sum)
            for index in range(len(reference_profile))
        )
        comparisons.append((time, step, total_variation_percent))
    if not comparisons:
        raise ValueError("The runs have no overlapping simulation time")
    return comparisons


def default_output(candidate):
    """Keep raw/ untouched: results computed from raw/ go to derived/."""
    name = candidate.stem + "_density_profile_error.csv"
    if candidate.parent.name == "raw":
        return candidate.parent.parent / "derived" / name
    return candidate.with_name(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Standard FLIP benchmark CSV")
    parser.add_argument("candidate", type=Path, help="ST-FLIP benchmark CSV")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output CSV (default: <candidate>_density_profile_error.csv, "
        "written to the sibling derived/ folder when the candidate is in raw/)",
    )
    args = parser.parse_args()

    comparisons = compare_profiles(
        load_profiles(args.reference), load_profiles(args.candidate)
    )
    output = args.output or default_output(args.candidate)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["simulation_time_sec", "candidate_step", "slice_profile_error_percent"]
        )
        writer.writerows(comparisons)

    errors = sorted(item[2] for item in comparisons)
    p95_index = min(len(errors) - 1, math.ceil(0.95 * len(errors)) - 1)
    print(f"Matched samples: {len(errors)}")
    print(f"Mean slice-profile error: {sum(errors) / len(errors):.6g}%")
    print(f"P95 slice-profile error: {errors[p95_index]:.6g}%")
    print(f"CSV: {output}")


if __name__ == "__main__":
    main()
