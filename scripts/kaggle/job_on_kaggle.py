#!/usr/bin/env python3
"""Runs one of the repository's scripts in a private Kaggle notebook, on the working tree and main's datasets as
scripts/kaggle/test_on_kaggle.py restores them, and downloads what it leaves in /kaggle/working/job/.

Usage: python3 scripts/kaggle/job_on_kaggle.py [--kernel OWNER/SLUG] [--gpu] [--dataset OWNER/SLUG ...] SCRIPT [ARGUMENT ...]
Example: python3 scripts/kaggle/job_on_kaggle.py scripts/build/np_prior.py
The Kaggle CLI must be signed in (KAGGLE_CONFIG_DIR names the directory of kaggle.json when it is not ~/.kaggle).
"""
import argparse
import json
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import test_on_kaggle as tests

KERNEL = "turhantas/casmi26-job"
KERNEL_DIR = tests.REPO_ROOT / "build" / "job"
OUTPUT_DIR = tests.REPO_ROOT / "build" / "job-output"
RUN = '''os.chdir(root)
Path("/kaggle/working/job").mkdir(exist_ok=True)
with open("/kaggle/working/job/job.log", "w") as log:  # each line kept and shown as it comes: a live log tells a
    process = subprocess.Popen([sys.executable, *ARGUMENTS], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1)  # slow job from a stuck one
    for line in process.stdout:
        log.write(line)
        log.flush()
        print(line, end="", flush=True)
    code = process.wait()
print("job exit", code)
import shutil
shutil.rmtree(root, ignore_errors=True)
'''


def stage(kernel: str, arguments: list[str], gpu: bool, datasets: list[str], only: list[str] | None = None) -> None:
    """Writes the notebook and its metadata into KERNEL_DIR; `only` packs just the files those patterns name."""
    every = [*tests.DATASETS, *datasets]
    owners = {slug.split("/")[1]: slug.split("/")[0] for slug in every}
    restore = tests.RESTORE[:tests.RESTORE.index("os.chdir(root)")] + RUN
    payload = tests.payload()
    if only:
        payload = {name: content for name, content in payload.items()
                   if any(Path(name).match(pattern) for pattern in only)}
    source = (restore.replace("SLUGS", repr(sorted(owners))).replace("owner_of", repr(owners))
              .replace("ARGUMENTS", repr(arguments)).replace("COMPETITION", repr(tests.COMPETITION))
              .replace("SOURCES", repr(tests.train_sources())).replace("PAYLOAD", repr(payload)))
    notebook = {"cells": [{"cell_type": "code", "execution_count": None, "id": "job", "metadata": {},
                           "outputs": [], "source": source}],
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                "nbformat": 4, "nbformat_minor": 5}
    KERNEL_DIR.mkdir(parents=True, exist_ok=True)
    (KERNEL_DIR / "job.ipynb").write_text(json.dumps(notebook))
    metadata = {"id": kernel, "title": kernel.split("/")[-1], "code_file": "job.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu, "enable_internet": False,
                "dataset_sources": every, "competition_sources": [tests.COMPETITION]}
    (KERNEL_DIR / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--kernel", default=KERNEL, help="private Kaggle notebook to run the script in")
    parser.add_argument("--gpu", action="store_true", help="run on a GPU")
    parser.add_argument("--dataset", action="append", default=[], help="a further dataset to mount")
    parser.add_argument("--only", action="append", help="pack only the files this pattern names (repeatable)")
    parser.add_argument("--stage-only", action="store_true", help="write the notebook without pushing it")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="the script and its arguments")
    args = parser.parse_args()
    if not args.arguments or not args.arguments[0].endswith(".py"):
        raise SystemExit(f"The script must come first, not {args.arguments[:1]}: quote --only patterns, or the shell "
                         "expands them into the arguments")
    stage(args.kernel, args.arguments, args.gpu, args.dataset, args.only)
    print(f"Staged {KERNEL_DIR / 'job.ipynb'} ({(KERNEL_DIR / 'job.ipynb').stat().st_size / 1e6:.2f} MB)", flush=True)
    if args.stage_only:
        return 0
    reply = subprocess.run(["kaggle", "kernels", "push", "-p", str(KERNEL_DIR)], capture_output=True, text=True)
    pushed = re.search(r"Kernel version (\d+) successfully pushed", reply.stdout)
    if not pushed:
        raise SystemExit(f"Kaggle did not accept the push: {reply.stdout}{reply.stderr}")
    print(f"Pushed version {pushed.group(1)} of {args.kernel}", flush=True)
    while True:
        time.sleep(tests.POLL_SECONDS)
        status = subprocess.run(["kaggle", "kernels", "status", args.kernel], capture_output=True, text=True).stdout
        if any(word in status for word in ("COMPLETE", "ERROR", "CANCEL")):  # an end, not a status call that failed
            break
    output = OUTPUT_DIR / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "kernels", "output", args.kernel, "-p", str(output), "-q"], capture_output=True)
    log = next(output.rglob("job.log"), None)
    print(log.read_text()[-4000:] if log else f"No job.log: {status.strip()}")
    print(f"Output in {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
