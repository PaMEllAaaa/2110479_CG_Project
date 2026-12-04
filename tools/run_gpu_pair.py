"""Run repeated, alternating Standard FLIP and ST-FLIP GPU benchmarks."""

import argparse
import datetime
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results_manifest import git_state, write_manifest  # noqa: E402


def check_device(csv_path, required, allow_missing=False):
    """Stops the sweep if the benchmark ran on an unexpected GPU."""
    if not required:
        return
    with csv_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("# device="):
                device = line[len("# device="):].split(",", 1)[0]
                if required.lower() not in device.lower():
                    raise SystemExit(
                        f"{csv_path} ran on '{device}', expected '{required}'"
                    )
                print(f"  device: {device}", flush=True)
                return
    if not allow_missing:
        raise SystemExit(f"{csv_path} has no '# device=' line")


def cfl_label(cfl):
    """File-name-safe CFL label: 0.25 -> cfl0p25, 5.0 -> cfl5."""
    return "cfl" + f"{cfl:g}".replace(".", "p")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=50000)
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=[600],
        help="Steps per run: one value, or one per --target-cfl value (so "
        "high-CFL runs can stop at the same simulated time as low-CFL ones)",
    )
    parser.add_argument(
        "--target-cfl",
        type=float,
        nargs="+",
        default=[0.1],
        help="One or more target CFL values. With several values (a CFL "
        "sweep) file names become gpu_<tag>_cfl<value>_r<N>_<method>.csv",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("standard", "st-flip"),
        default=["standard", "st-flip"],
        help="Methods to run (default both, alternating order per repeat)",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Record a run that exits with an error (e.g. a blow-up at high "
        "CFL) in manifest params.failed_runs and continue with the next run",
    )
    # 50k particles on 40^3 is ~6.6 particles per initial fluid cell.
    parser.add_argument("--grid", type=int, choices=(24, 32, 40), default=40)
    parser.add_argument("--jacobi", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tag", required=True, help="Output filename prefix")
    parser.add_argument(
        "--experiment",
        help="Experiment name. Writes CSVs to results/<date>_<name>/raw/ and "
        "a manifest.json (commit, device, params) next to raw/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/_scratch"),
        help="Where CSVs go when --experiment is not given (git-ignored)",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results"),
        help="Parent folder for --experiment folders",
    )
    parser.add_argument(
        "--exe",
        type=Path,
        default=Path("build/Release/cg_particle_preview.exe"),
    )
    parser.add_argument(
        "--require-gpu",
        default="NVIDIA",
        help="Fail if the GPU recorded in the CSV does not contain this text "
        "(empty string disables the check)",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if len(args.steps) not in (1, len(args.target_cfl)):
        parser.error("--steps needs one value or one per --target-cfl value")
    steps_for = dict(zip(args.target_cfl,
                         args.steps * len(args.target_cfl)
                         if len(args.steps) == 1 else args.steps))
    if min(args.steps) < 1 or args.particles < 1 or args.jacobi < 1:
        parser.error("particles, steps, and jacobi iterations must be positive")
    if any(cfl <= 0.0 for cfl in args.target_cfl):
        parser.error("--target-cfl must be positive")
    if not args.exe.is_file():
        parser.error(f"GPU benchmark executable not found: {args.exe}")

    exp_dir = None
    if args.experiment:
        date = datetime.date.today().isoformat()
        exp_dir = args.results_root / f"{date}_{args.experiment}"
        args.output_dir = exp_dir / "raw"
        if args.output_dir.is_dir() and any(args.output_dir.glob("*.csv")):
            parser.error(f"{args.output_dir} already has CSVs; pick a new "
                         "--experiment name so runs are not mixed")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Record the tree state before running, so later edits are not attributed
    # to this data.
    git = git_state()
    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    command = [Path(sys.executable).name, *sys.argv]
    params = {
        "particles": args.particles,
        "steps": (args.steps[0] if len(args.steps) == 1 else args.steps),
        "target_cfl": (args.target_cfl[0] if len(args.target_cfl) == 1
                       else args.target_cfl),
        "grid": args.grid,
        "jacobi_iterations": args.jacobi,
        "repeats": args.repeats,
        "tag": args.tag,
        "methods": list(args.methods),
        "order": "alternating per repeat",
        "require_gpu": args.require_gpu,
    }
    if exp_dir is not None and git["dirty"]:
        print("warning: working tree has uncommitted changes; the manifest "
              "records them as dirty_files", flush=True)
    methods = tuple(args.methods)
    sweep = len(args.target_cfl) > 1
    failed_runs = []
    if args.keep_going:
        params["failed_runs"] = failed_runs
    for repeat in range(1, args.repeats + 1):
        order = methods if repeat % 2 else tuple(reversed(methods))
        for cfl in args.target_cfl:
            tag = f"{args.tag}_{cfl_label(cfl)}" if sweep else args.tag
            for method in order:
                csv_path = args.output_dir / f"gpu_{tag}_r{repeat}_{method}.csv"
                bench_command = [
                    str(args.exe),
                    "--benchmark",
                    str(args.particles),
                    str(steps_for[cfl]),
                    str(cfl),
                    str(csv_path),
                    str(args.grid),
                    str(args.jacobi),
                    method,
                ]
                print(f"Run {repeat}/{args.repeats}: {method}, target CFL {cfl:g}"
                      f" -> {csv_path}", flush=True)
                result = subprocess.run(bench_command, check=not args.keep_going)
                if result.returncode != 0:
                    # Only reached with --keep-going.
                    print(f"  FAILED with exit code {result.returncode}; "
                          "continuing", flush=True)
                    failed_runs.append({
                        "csv": csv_path.name,
                        "method": method,
                        "target_cfl": cfl,
                        "repeat": repeat,
                        "steps": steps_for[cfl],
                        "returncode": result.returncode,
                    })
                if csv_path.is_file():
                    # A run that crashed early may not have written its
                    # device line yet.
                    check_device(csv_path, args.require_gpu,
                                 allow_missing=result.returncode != 0)
                if exp_dir is not None:
                    write_manifest(exp_dir, command=command, params=params,
                                   git=git, created=started)
    if exp_dir is not None:
        print(f"Manifest: {exp_dir / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
