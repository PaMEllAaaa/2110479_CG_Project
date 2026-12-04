"""Write a manifest.json that describes one experiment folder.

An experiment folder looks like::

    results/<YYYY-MM-DD>_<name>/
        manifest.json
        raw/*.csv        benchmark output, never edited by hand
        derived/*.csv    files computed from raw/ (e.g. density-profile error)

The manifest records the git commit and dirty state, the command and
parameters, and one entry per CSV with its size, SHA-256, and the `#` header
lines the benchmark wrote (device, method, scene, solver settings).

Run it directly to (re)build a manifest for an existing folder::

    python tools/results_manifest.py results/2026-12-04_jacobi_rtx4060 \
        --commit f08873a --note "jacobi20 r1/r2 ran before f08873a was committed"
"""

import argparse
import datetime as _dt
import hashlib
import json
import re
import subprocess
from pathlib import Path

MANIFEST_VERSION = 1
_HEADER_FIELDS = ("device", "method", "grid", "pressure_iterations",
                  "particle_count", "steps", "target_cfl", "mode")


def _git(*args, cwd=None):
    try:
        out = subprocess.run(["git", *args], cwd=cwd, check=True,
                             capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def git_state(cwd=None):
    """Return commit, branch, and dirty state of the working tree."""
    status = _git("status", "--porcelain", "--untracked-files=no", cwd=cwd)
    # _git strips the output, which eats the leading space of the first
    # "XY path" line, so cut after the two status letters and strip.
    dirty_files = ([line[2:].strip() for line in status.splitlines()]
                   if status else [])
    return {
        "commit": _git("rev-parse", "HEAD", cwd=cwd),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD", cwd=cwd),
        "dirty": bool(dirty_files),
        "dirty_files": dirty_files,
    }


def read_header(csv_path):
    """Return the leading `#` comment lines of a benchmark CSV."""
    lines = []
    with csv_path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith("#"):
                break
            lines.append(line[1:].strip())
    return lines


def header_fields(lines):
    """Pull well-known key=value fields out of the header lines.

    Values in the header can themselves contain commas (e.g. dam_block), so
    only simple fields are extracted; the full lines stay in the manifest.
    """
    text = "," + ",".join(lines)
    fields = {}
    for key in _HEADER_FIELDS:
        match = re.search(r",\s*" + re.escape(key) + r"=([^,]*)", text)
        if match:
            fields[key] = match.group(1).strip()
    return fields


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def describe_files(exp_dir, subdir):
    folder = exp_dir / subdir
    entries = []
    for path in sorted(folder.glob("*.csv")) if folder.is_dir() else []:
        header = read_header(path)
        entries.append({
            "file": f"{subdir}/{path.name}",
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
            "fields": header_fields(header),
            "header": header,
        })
    return entries


def write_manifest(exp_dir, *, command=None, params=None, git=None,
                   notes=None, created=None):
    """Create or overwrite <exp_dir>/manifest.json and return its path."""
    exp_dir = Path(exp_dir)
    raw = describe_files(exp_dir, "raw")
    devices = sorted({e["fields"].get("device") for e in raw} - {None})
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "experiment": exp_dir.name,
        "created": created or _dt.datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "git": git if git is not None else git_state(),
        "devices": devices,
        "command": command,
        "params": params or {},
        "notes": notes or [],
        "raw": raw,
        "derived": describe_files(exp_dir, "derived"),
    }
    path = exp_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
                    newline="\n")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment_dir", type=Path)
    parser.add_argument("--commit", help="Commit the data was produced with, or 'unknown' "
                        "(default: current HEAD)")
    parser.add_argument("--dirty", choices=("yes", "no", "unknown"),
                        help="Override the recorded dirty state")
    parser.add_argument("--note", action="append", default=[],
                        help="Free-text note; repeatable")
    parser.add_argument("--param", action="append", default=[],
                        metavar="KEY=VALUE", help="Experiment parameter; repeatable")
    parser.add_argument("--command", help="Command line used to produce raw/")
    args = parser.parse_args()
    if not (args.experiment_dir / "raw").is_dir():
        parser.error(f"{args.experiment_dir} has no raw/ folder")

    existing = {}
    manifest_path = args.experiment_dir / "manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))

    git = existing.get("git") or git_state()
    if args.commit:
        full = (None if args.commit == "unknown"
                else _git("rev-parse", args.commit) or args.commit)
        git = {"commit": full, "branch": git.get("branch"),
               "dirty": None, "dirty_files": [], "recorded": "backfilled"}
    if args.dirty:
        git["dirty"] = {"yes": True, "no": False, "unknown": None}[args.dirty]

    params = dict(existing.get("params", {}))
    for item in args.param:
        key, _, value = item.partition("=")
        params[key] = value
    notes = list(existing.get("notes", [])) + args.note
    command = args.command or existing.get("command")

    path = write_manifest(args.experiment_dir, command=command, params=params,
                          git=git, notes=notes, created=existing.get("created"))
    print(f"Manifest: {path}")


if __name__ == "__main__":
    main()
