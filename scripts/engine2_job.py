#!/usr/bin/env python3
"""Runs scripts/engine2_runner.py in a Kaggle job over the visible test's spectra, its datasets found as main finds them,
and leaves its lists in /kaggle/working/job/ (scripts/job_on_kaggle.py downloads them).

Usage (on Kaggle): python3 scripts/job_on_kaggle.py --kernel turhantas/casmi26-job-eng2 --only '*.py'
                   --only 'scripts/engine2_*.py' scripts/engine2_job.py [RUNNER ARGUMENT ...]
(--only: packing the whole tree makes the notebook over Kaggle's 1 MiB, which it refuses with a bare 400.) Every
dataset the engine reads is a folder of dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets, which the job
mounts as main's tests do.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main  # noqa: E402

OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output")
ASSETS = ("dmitriigluzdov", "casmi26-attributed-v4g-reproduction-assets")


def run() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(Path(__file__).resolve().parent / "engine2_runner.py"),
               "--spectra", "data/raw/test.parquet", "--train", "data/raw/train.parquet",
               "--assets", str(main._dataset_dir(*ASSETS)), "--out", str(OUT / "lists.parquet"), *sys.argv[1:]]
    print(" ".join(command), flush=True)
    return subprocess.run(command).returncode


if __name__ == "__main__":
    sys.exit(run())
