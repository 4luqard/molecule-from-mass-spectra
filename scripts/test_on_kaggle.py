#!/usr/bin/env python3
"""Runs the repository's tests in a private Kaggle notebook instead of on this machine, and prints their summary.

The notebook restores the working tree's modules, tests and scripts, links the datasets Kaggle mounts where the tests
look for them (data/external/<dataset>, the competition's files as data/raw/), restores the train sources staging
packs (data/cache/train_sources/), installs the metric's RDKit, runs pytest, and keeps its output as test.log.

Usage: python3 scripts/test_on_kaggle.py [--kernel OWNER/SLUG] [PYTEST ARGUMENT ...]
Example: python3 scripts/test_on_kaggle.py tests/test_fpnet.py -k full1
The Kaggle CLI must be signed in (KAGGLE_CONFIG_DIR names the directory of kaggle.json when it is not ~/.kaggle).
"""
import argparse
import base64
import json
import lzma
import re
import subprocess
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
KERNEL = "turhantas/casmi26-tests"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
DATASETS = ["metric/rdkit-2026-3-3-wheel", "dmitriigluzdov/casmi26-pubchem-popularity-prior",
            "dmitriigluzdov/casmi26-fold-safe-fpnet", "ahmedberatozer/casmi26-v2-pool",
            "dmitriigluzdov/casmi26-identity-disjoint-validation-folds", "turhantas/casmi26-pool-ranker",
            "turhantas/casmi26-analog-library", "sanpier/casmi-spectrum-model-v1", "ahmedberatozer/casmi26-fpnet-full1",
            "ahmedberatozer/casmi26-iceberg", "ahmedberatozer/casmi26-glacier",
            "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
            "turhantas/casmi26-np-prior"]  # what the tests read, as main reads them
PACKED = ("*.py", "tests/*.py", "scripts/*.py", "scripts/*.sh", "requirements.txt", "verification_sets/*")  # the tree the tests run on
KERNEL_DIR = REPO_ROOT / "build" / "tests"
POLL_SECONDS = 15
RESTORE = '''# Restore the working tree, link the mounted datasets where the tests read them, and run the tests.
import base64, glob, io, lzma, os, subprocess, sys
from pathlib import Path

root = Path("/kaggle/working/repo")
for name, content in PAYLOAD.items():
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(lzma.decompress(base64.b64decode(content)))
for path in (root / "scripts").glob("*.sh"):
    path.chmod(0o755)
(root / "data" / "external").mkdir(parents=True, exist_ok=True)
for slug in SLUGS:
    for mounted in (Path("/kaggle/input/datasets") / owner_of[slug] / slug, Path("/kaggle/input") / slug):
        if mounted.is_dir() and not (root / "data" / "external" / slug).exists():
            (root / "data" / "external" / slug).symlink_to(mounted)
competition = next(path for path in (Path("/kaggle/input/competitions") / COMPETITION, Path("/kaggle/input") / COMPETITION)
                   if path.is_dir())
(root / "data" / "raw").symlink_to(competition)
sources = root / "data" / "cache" / "train_sources"
sources.mkdir(parents=True, exist_ok=True)
(sources / "packed.npy").write_bytes(lzma.decompress(base64.b64decode(SOURCES)))
wheel = f"rdkit-2026.3.3-cp{sys.version_info.major}{sys.version_info.minor}-*.whl"
found = next(Path("/kaggle/input").rglob(wheel)).parent
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-index", "--force-reinstall",
                f"--find-links={found}", "rdkit==2026.3.3"], check=True)
os.chdir(root)
with open("/kaggle/working/test.log", "w") as log:
    code = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *ARGUMENTS],
                          stdout=log, stderr=subprocess.STDOUT).returncode
print(open("/kaggle/working/test.log").read()[-6000:])
print("pytest exit", code)
'''


ONLY_SCRIPTS: set | None = None  # --scripts: the only files of scripts/ packed


def _imported(tests: list[str]) -> set[str]:
    """The named test files and every test module they import, in turn (test_candidate_pools.py reads
    test_guesses.py's molecules), by file name"""
    found, named = set(), list(tests)
    while named:
        name = named.pop()
        path = REPO_ROOT / "tests" / name
        if name not in found and path.is_file():
            named += [f"{module}.py" for module in re.findall(r"^(?:from|import) (test_\w+)", path.read_text(), re.M)]
        found.add(name)
    return found


def payload(tests: list[str] | None = None) -> dict[str, str]:
    """The working tree's files PACKED names, lzma-packed and base64-encoded, by path; of the tests only those in `tests`
    if any are named, as Kaggle refuses a notebook over 1 MiB."""
    files = sorted({path for pattern in PACKED for path in REPO_ROOT.glob(pattern) if path.is_file()})
    if tests and "test_validation_runs.py" not in tests:  # the verification sets (170 KB packed) only for the test
        files = [path for path in files if path.parent.name != "verification_sets"]  # that reads them
    if tests and not any("engine2" in name or name == "test_stage_kernel.py" for name in tests):  # Engine 2's port
        files = [path for path in files if not path.name.startswith("engine2_")]  # (28 KB) only for the tests that
        # read it, or the notebook passes Kaggle's 1 MiB
    if tests:  # the helpers every test may read (conftest.py, warm_kernels.py), and the test modules a named one imports
        tests = _imported(tests)
        files = [path for path in files if path.parent.name != "tests" or not path.name.startswith("test_")
                 or path.name in tests]
    if ONLY_SCRIPTS is not None:  # --scripts: the study scripts left out but those the named tests read (1 MiB)
        files = [path for path in files if path.parent.name != "scripts" or path.name in ONLY_SCRIPTS]
    return {str(path.relative_to(REPO_ROOT)): base64.b64encode(lzma.compress(path.read_bytes(), preset=9 | lzma.PRESET_EXTREME)).decode("ascii")
            for path in files}


def train_sources() -> str:
    """The newest cached train sources, as staging packs them (main._cached_train_sources)."""
    cached = sorted((REPO_ROOT / "data" / "cache" / "train_sources").glob("*.npy"), key=lambda path: path.stat().st_mtime)
    if not cached:
        raise SystemExit("No cached train sources to pack: data/cache/train_sources/ is empty")
    return base64.b64encode(lzma.compress(cached[-1].read_bytes(), preset=9 | lzma.PRESET_EXTREME)).decode("ascii")


def stage(kernel: str, arguments: list[str]) -> None:
    """Writes the notebook and its metadata into KERNEL_DIR."""
    owners = {slug.split("/")[1]: slug.split("/")[0] for slug in DATASETS}
    source = (RESTORE.replace("SLUGS", repr(sorted(owners))).replace("owner_of", repr(owners))
              .replace("ARGUMENTS", repr(arguments or ["tests/"])).replace("COMPETITION", repr(COMPETITION))
              .replace("SOURCES", repr(train_sources()))  # the long ones last
              .replace("PAYLOAD", repr(payload([Path(argument).name for argument in arguments if argument.endswith(".py")]))))
    notebook = {"cells": [{"cell_type": "code", "execution_count": None, "id": "tests", "metadata": {},
                           "outputs": [], "source": source}],
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                "nbformat": 4, "nbformat_minor": 5}
    KERNEL_DIR.mkdir(parents=True, exist_ok=True)
    (KERNEL_DIR / "tests.ipynb").write_text(json.dumps(notebook))
    metadata = {"id": kernel, "title": kernel.split("/")[-1], "code_file": "tests.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_internet": False,
                "dataset_sources": DATASETS, "competition_sources": [COMPETITION]}
    (KERNEL_DIR / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--kernel", default=KERNEL, help="private Kaggle notebook to run the tests in")
    parser.add_argument("--stage-only", action="store_true", help="write the notebook without pushing it")
    parser.add_argument("--scripts", help="comma-separated names of the only scripts/ files to pack (Kaggle's 1 MiB)")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="pytest's arguments (default: tests/)")
    args = parser.parse_args()
    global ONLY_SCRIPTS
    ONLY_SCRIPTS = set(args.scripts.split(",")) if args.scripts else None
    stage(args.kernel, args.arguments)
    size = (KERNEL_DIR / "tests.ipynb").stat().st_size
    print(f"Staged {KERNEL_DIR / 'tests.ipynb'} ({size / 1e6:.2f} MB)", flush=True)
    if args.stage_only:
        return 0
    reply = subprocess.run(["kaggle", "kernels", "push", "-p", str(KERNEL_DIR)], capture_output=True, text=True)
    pushed = re.search(r"Kernel version (\d+) successfully pushed", reply.stdout)
    if not pushed:
        raise SystemExit(f"Kaggle did not accept the push: {reply.stdout}{reply.stderr}")
    print(f"Pushed version {pushed.group(1)} of {args.kernel}", flush=True)
    while True:
        time.sleep(POLL_SECONDS)
        status = subprocess.run(["kaggle", "kernels", "status", args.kernel], capture_output=True, text=True).stdout
        if "QUEUED" not in status and "RUNNING" not in status:
            break
    with tempfile.TemporaryDirectory() as output:
        subprocess.run(["kaggle", "kernels", "output", args.kernel, "-p", output, "--file-pattern", r"^test\.log$",
                        "-q"], capture_output=True)
        log = Path(output, "test.log")
        print(log.read_text()[-4000:] if log.is_file() else f"No test.log: {status.strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
