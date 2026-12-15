#!/usr/bin/env python3
"""Runs casmi26/v4b_runner.py in a Kaggle job over the visible test's spectra, its datasets found as main finds them,
and leaves its lists in /kaggle/working/job/ (scripts/kaggle/job_on_kaggle.py downloads them).

Usage (on Kaggle): python3 scripts/kaggle/job_on_kaggle.py --gpu --dataset ahmedberatozer/casmi26-v4b-models scripts/kaggle/v4b_job.py
                   [RUNNER ARGUMENT ...]
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from casmi26 import pipeline as main  # noqa: E402

OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output")


def run() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(Path(__file__).resolve().parent / "v4b_runner.py"),
               "--spectra", "data/raw/test.parquet", "--train", "data/raw/train.parquet",
               "--models", str(main._dataset_dir("ahmedberatozer", "casmi26-v4b-models")),
               "--pool", str(main._dataset_dir(*main.FPNET_POOL)),
               "--fpnet", str(main._dataset_dir("ahmedberatozer", "casmi26-fpnet-full1") / "fpnet_full1.pt"),
               "--prior", str(main._pubchem_dir()), "--out", str(OUT / "v4b.parquet"), *sys.argv[1:]]
    print(" ".join(command), flush=True)
    return subprocess.run(command).returncode


if __name__ == "__main__":
    sys.exit(run())
