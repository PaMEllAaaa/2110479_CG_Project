"""Run repeated, alternating Standard FLIP and ST-FLIP GPU benchmarks."""

import argparse
import subprocess
from pathlib import Path


def check_device(csv_path, required):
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
    raise SystemExit(f"{csv_path} has no '# device=' line")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=50000)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--target-cfl", type=float, default=0.1)
    # 50k particles on 40^3 is ~6.6 particles per initial fluid cell.
    parser.add_argument("--grid", type=int, choices=(24, 32, 40), default=40)
    parser.add_argument("--jacobi", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tag", required=True, help="Output filename prefix")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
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
    if args.steps < 1 or args.particles < 1 or args.jacobi < 1:
        parser.error("particles, steps, and jacobi iterations must be positive")
    if args.target_cfl <= 0.0:
        parser.error("--target-cfl must be positive")
    if not args.exe.is_file():
        parser.error(f"GPU benchmark executable not found: {args.exe}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    methods = ("standard", "st-flip")
    for repeat in range(1, args.repeats + 1):
        order = methods if repeat % 2 else tuple(reversed(methods))
        for method in order:
            csv_path = args.output_dir / (
                f"gpu_{args.tag}_r{repeat}_{method}.csv"
            )
            command = [
                str(args.exe),
                "--benchmark",
                str(args.particles),
                str(args.steps),
                str(args.target_cfl),
                str(csv_path),
                str(args.grid),
                str(args.jacobi),
                method,
            ]
            print(f"Run {repeat}/{args.repeats}: {method} -> {csv_path}", flush=True)
            subprocess.run(command, check=True)
            check_device(csv_path, args.require_gpu)


if __name__ == "__main__":
    main()
