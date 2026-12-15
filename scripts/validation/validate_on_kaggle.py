#!/usr/bin/env python3
"""Runs main._validate on Kaggle for versions of the code, and downloads every version's per-molecule record.

Each RUN is LABEL[@SOURCE][:NAME=VALUE,...]. SOURCE is a git ref or a directory holding the modules, the working
tree when omitted; each NAME=VALUE sets a constant of main, or of the module NAME names ("DENOVO=False",
"denovo.GUESSES=3"). The runs share one private notebook, KERNEL, each in its own process, so the vector store is
built once and the metric's RDKit calls are canonicalized once. Every run's record lands in
runs/<UTC time>-<LABEL>/, its run.json noting where its code came from, for scripts/validation/compare_runs.py.

Usage: python3 scripts/validation/validate_on_kaggle.py [--stage-only] [--kernel OWNER/SLUG] RUN [RUN ...]
Example: python3 scripts/validation/validate_on_kaggle.py shortlist:DENOVO=False incumbent
The Kaggle CLI must be signed in (KAGGLE_CONFIG_DIR names the directory of kaggle.json when it is not ~/.kaggle).
"""
import argparse
import ast
import base64
import hashlib
import json
import lzma
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNEL = "turhantas/casmi26-validation"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
RDKIT_WHEELS = "metric/rdkit-2026-3-3-wheel"  # the competition metric's RDKit, which Kaggle's image lacks
PUBCHEM = "dmitriigluzdov/casmi26-pubchem-popularity-prior"  # the PubChem structures main._documented guesses
FPNET = ["dmitriigluzdov/casmi26-fold-safe-fpnet", "ahmedberatozer/casmi26-v2-pool",  # main._fingerprinted reads,
         "dmitriigluzdov/casmi26-identity-disjoint-validation-folds",  # and main._fpnet_folds,
         "turhantas/casmi26-pool-ranker",  # and main._pool_ranker (the private GBM pool ranker),
         "turhantas/casmi26-analog-library",  # and main._analog_library (the private cut train spectra),
         "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",  # and main._spec2mol (the panel held out),
         "turhantas/casmi26-np-prior",  # and main._np_prior (the panel held out)
         "dmitriigluzdov/casmi26-natural-product-knowledge-table",  # and main._lotus_references
         "turhantas/casmi26-isomer-ranker",  # and main.ISOMER_RANKER
         "turhantas/casmi26-natural-pubchem",  # and the registered set xpub's own spectra (main._set_file)
         "takumuhata/casmi26-extlib",  # and main.EXTERNAL_LIBRARY's public spectra
         "turhantas/casmi26-external-conflicts",  # and main.EXTERNAL_CONFLICTS' list
         "turhantas/casmi26-pool-ranker2",  # and main.POOL_RANKER2's model
         "ahmedberatozer/casmi26-fpnet-full1",  # and main.FPNET_EXTRA, under VALIDATION_ALL_MODELS alone
         "ahmedberatozer/casmi26-v4b-models",  # and main.ENGINE_V4B's engine, for sets registered for the engines
         "turhantas/casmi26-xpool-engines",  # and main.ENGINE_LISTS, the engines' lists of those sets
         "sanpier/casmi-spectrum-model-v1"]  # and main.NEURAL_MODEL, read only where NEURAL_UNSEEN says it is fair
MODULES = ("casmi26/__init__.py", "casmi26/pipeline.py", "casmi26/metric.py", "casmi26/reranker.py", "casmi26/spectral_features.py", "casmi26/denovo.py",
           "casmi26/formula_from_mass.py", "casmi26/formula_from_spectrum.py", "casmi26/formula_lists.py", "casmi26/formula_scoring.py",
           "casmi26/v4b_runner.py")
SETS = "casmi26/verification_sets"  # the registered sets of molecules: a version of the working tree or a directory takes its own
RECORDS = b"def _save_run("  # what a pipeline.py saving per-molecule records defines
KERNEL_DIR = REPO_ROOT / "build" / "validation"
RUNS_DIR = REPO_ROOT / "runs"
INPUT_DIR = Path("/kaggle/input")  # where Kaggle mounts the kernel's last output, holding its warm caches
CACHE_ROOT = Path("/tmp/cache")  # main's data/cache/, data/raw/ being /tmp/raw/ on Kaggle
KEPT_CACHES = {"halves": 3, "peaks": 3, "analogs": 30, "learned": 2, "fpnet": 2, "simulated": 12}  # CACHE_ROOT's directories carried to the next run, the newest files of each:
# denovo.halves' splits of train molecules, denovo.learn's peaks of the rows it reads and its rules, and main's analog
# parent rankings of each split, one per version of their code and data; simulated holds the scores and, since 7 Dec,
# their side readings (*.side.pickle) beside them, so twice the files
CACHE_DIR = "validation-cache"  # the output directory keeping warm caches for the next run
SIMULATORS = ["ahmedberatozer/casmi26-iceberg", "ahmedberatozer/casmi26-glacier"]  # main.SIMULATORS' runners
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
# scripts/kaggle/submit.sh's image, the Python 3.12 the runners' RDKit needs
OUTPUT_FILES = r"^runs/|\.log$"  # the output a run's records need, leaving the caches on Kaggle
POLL_SECONDS = 60  # between status checks: kernels polled side by side must not wear out Kaggle's rate limit
STATUS_SECONDS = 120  # a status check with no answer by then counts as failed: left alone it stops the wait for good
DOWNLOAD_SECONDS = 1800  # and so does a download
LONGEST_PAUSE = 600  # what the pause between failing checks doubles up to, as a refused check asks to wait
FAILING_SECONDS = 7200  # failing checks after which the wait gives up: two hours, the kernel runs on regardless
BUDGET_STOP = re.compile(r"(\w+\.py): status budget, .*?n_cands (\d+), n_scored (\d+)")
MAX_WAIT_SECONDS = 12 * 3600  # a run still going after this long is left to finish on its own
DOWNLOAD_ATTEMPTS = 6  # tries at downloading a finished run's output, which Kaggle may serve a 502 for at first
DOWNLOAD_PAUSE_SECONDS = 15
LABEL = re.compile(r"[A-Za-z0-9_.-]+")
CACHE = b'''"""Stands in for the gitignored local cache.py: GlobalCache's dictionary, pickled in the working directory."""
import os
import pickle


class GlobalCache:
    def __init__(self, path="cache.pickle"):
        self.path = path
        self.cache = pickle.load(open(path, "rb")) if os.path.exists(path) else {}

    def save(self):
        with open(self.path, "wb") as file:
            pickle.dump(self.cache, file)
'''


@dataclass(frozen=True)
class Run:
    """A version of the code to validate: its label, where its modules come from, and the constants it sets."""
    label: str
    source: str | None  # a git ref or a directory; None for the working tree
    settings: dict = field(default_factory=dict)


def log(message: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def parse_run(spec: str) -> Run:
    """The Run that LABEL[@SOURCE][:NAME=VALUE,...] describes; values are Python literals, or else text.

    Raises:
        ValueError: If the label is not a plain name or a setting has no value.
    """
    head, _, assignments = spec.partition(":")
    label, _, source = head.partition("@")
    if not LABEL.fullmatch(label):
        raise ValueError(f"Run label {label!r} must be letters, digits, '_', '.' or '-'")
    settings = {}
    for assignment in filter(None, assignments.split(",")):
        name, assigned, value = assignment.partition("=")
        if not assigned:
            raise ValueError(f"Setting {assignment!r} of run {label} needs a value: NAME=VALUE")
        try:
            settings[name] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            settings[name] = value
    return Run(label, source or None, settings)


def _git(*arguments: str) -> str:
    return subprocess.run(["git", "-C", str(REPO_ROOT), *arguments], capture_output=True, text=True,
                          check=True).stdout.strip()


def module_files(source: str | None) -> dict[str, bytes]:
    """The MODULES of a version, by name: of the working tree, a directory or a git ref; those it lacks left out.

    Raises:
        ValueError: If the version has no pipeline.py, or one saving no per-molecule records.
    """
    if source is None or Path(source).is_dir():
        directory = REPO_ROOT if source is None else Path(source)
        files = {name: (directory / name).read_bytes() for name in MODULES if (directory / name).is_file()}
        registered = directory / SETS if (directory / SETS).is_dir() else REPO_ROOT / SETS
        files |= {f"{SETS}/{path.name}": path.read_bytes() for path in sorted(registered.glob("*")) if path.is_file()}
    else:
        files = {}
        for name in MODULES:
            shown = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{source}:{name}"], capture_output=True)
            if not shown.returncode:
                files[name] = shown.stdout
    if "casmi26/pipeline.py" not in files:
        raise ValueError(f"{source} is neither a directory nor a git ref holding casmi26/pipeline.py")
    if RECORDS not in files["casmi26/pipeline.py"]:
        raise ValueError(f"pipeline.py of {source} saves no per-molecule records: cherry-pick the commit adding "
                         f"_save_run onto it first")
    return files


def provenance(run: Run) -> dict:
    """Where a run's code comes from, and the constants it sets, for its run.json."""
    if run.source is None:
        dirty = _git("status", "--porcelain", "--", *MODULES)
        return {"source": "working tree", "commit": _git("rev-parse", "--short", "HEAD") + ("-dirty" if dirty else ""),
                "overrides": run.settings}
    if Path(run.source).is_dir():
        return {"source": str(Path(run.source).resolve()), "overrides": run.settings}
    return {"source": run.source, "commit": _git("rev-parse", "--short", run.source), "overrides": run.settings}


def train_sources() -> Path:
    """The train sources main._cached_train_sources last cached, by which every Kaggle run splits train."""
    cached = sorted((REPO_ROOT / "data/cache/train_sources").glob("*.npy"), key=lambda path: path.stat().st_mtime)
    rows = pq.ParquetFile(REPO_ROOT / "data/raw/train.parquet").metadata.num_rows
    if not cached or len(np.load(cached[-1], mmap_mode="r")) != rows:
        raise SystemExit("Run pipeline.py locally first: Kaggle runs split train by the sources it caches")
    return cached[-1]


def registered_datasets() -> list[str]:
    """The datasets the registered sets' own spectra live in"""
    path = REPO_ROOT / SETS / "registry.json"
    sets = json.loads(path.read_text())["sets"] if path.is_file() else {}
    return sorted({spec["dataset"] for spec in sets.values() if spec.get("dataset")})


def _model_datasets(runs: list[Run]) -> list[str]:
    """The datasets of the held-out models `runs` read in place of the pipeline's own"""
    return sorted({"/".join(run.settings["NEURAL_TWIN"][:2]) for run in runs if run.settings.get("NEURAL_TWIN")})


def _cell(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}


def stage(runs: list[Run], kernel_dir: Path, sources: Path, kernel: str = KERNEL, reuse: bool = False,
          gpu: bool = False, caches_from: str | None = None, simulators: bool = False, image: bool = False) -> None:
    """Writes the notebook validating `runs` and its Kaggle metadata to kernel_dir.

    Its first cell restores each run's modules into code/<label>/, the
    driver, the stand-in for cache.py and the train `sources`, and, with
    `reuse`, the warm caches the kernel's last output kept: the metric's
    memos and the KEPT_CACHES files. The next cell runs the driver
    once per run; the last leaves only runs/, the log and those caches.
    """
    blobs, layouts = {}, {}

    def blob(content: bytes) -> str:
        key = hashlib.sha256(content).hexdigest()
        blobs[key] = base64.b64encode(lzma.compress(content)).decode("ascii")
        return key

    for run in runs:
        layouts[run.label] = {name: blob(content) for name, content in module_files(run.source).items()}
    files = {"driver.py": blob((REPO_ROOT / "scripts/validation/validation_driver.py").read_bytes()), "cache.py": blob(CACHE)}
    restore = (
        "# Restore every run's modules, the driver, the stand-in for the local cache.py and the train sources.\n"
        "import base64\nimport lzma\nfrom pathlib import Path\n\n"
        f"_blobs = {blobs!r}\n_layouts = {layouts!r}\n_files = {files!r}\n"
        "for _label, _layout in _layouts.items():\n"
        "    for _name, _key in _layout.items():\n"
        "        Path('code', _label, _name).parent.mkdir(parents=True, exist_ok=True)\n"
        "        Path('code', _label, _name).write_bytes(lzma.decompress(base64.b64decode(_blobs[_key])))\n"
        "for _name, _key in _files.items():\n"
        "    Path(_name).write_bytes(lzma.decompress(base64.b64decode(_blobs[_key])))\n"
        f"Path('train_sources.npy.xz').write_bytes(base64.b64decode({base64.b64encode(lzma.compress(sources.read_bytes())).decode('ascii')!r}))\n"
        "\n# The warm caches the kernel's last output kept, if any.\n"
        "import shutil\n\n"
        f"for _kept in Path({str(INPUT_DIR)!r}).rglob({CACHE_DIR!r}):\n"
        "    if (_kept / 'metric_memos.pickle').is_file():\n"
        "        shutil.copyfile(_kept / 'metric_memos.pickle', 'cache.pickle')\n"
        f"    for _name in {list(KEPT_CACHES)!r}:\n"
        f"        Path({str(CACHE_ROOT)!r}, _name).mkdir(parents=True, exist_ok=True)\n"
        "        for _file in (_kept / _name).glob('*.pickle'):\n"
        f"            shutil.copyfile(_file, Path({str(CACHE_ROOT)!r}, _name, _file.name))\n"
    )
    settings = json.dumps({run.label: run.settings for run in runs})
    validate = (
        "# Validate each run in its own process, so one failing leaves the others' records.\n"
        "import json\nimport subprocess\nimport sys\nimport time\n\n"
        f"for _label, _settings in json.loads({settings!r}).items():\n"
        "    _started = time.time()\n"
        "    _code = subprocess.run([sys.executable, 'driver.py', _label, json.dumps(_settings)]).returncode\n"
        "    print(f'{_label}: exit {_code} after {time.time() - _started:.0f} s', flush=True)\n"
    )
    cleanup = (
        "# Leave only the records, the log and the warm caches for the next run as output.\n"
        "import shutil\nfrom pathlib import Path\n\n"
        f"Path({CACHE_DIR!r}).mkdir(exist_ok=True)\n"
        "if Path('cache.pickle').is_file():\n"
        f"    shutil.move('cache.pickle', Path({CACHE_DIR!r}, 'metric_memos.pickle'))\n"
        f"for _name, _count in {KEPT_CACHES!r}.items():\n"
        f"    Path({CACHE_DIR!r}, _name).mkdir(exist_ok=True)\n"
        f"    _files = sorted(Path({str(CACHE_ROOT)!r}, _name).glob('*.pickle'), key=lambda path: path.stat().st_mtime)\n"
        "    for _file in _files[len(_files) - _count:]:\n"
        f"        shutil.copyfile(_file, Path({CACHE_DIR!r}, _name, _file.name))\n"
        "shutil.rmtree('code', ignore_errors=True)\n"
        "for _name in ('driver.py', 'cache.py', 'train_sources.npy.xz'):\n"
        "    Path(_name).unlink(missing_ok=True)\n"
    )
    notebook = {"cells": [_cell(restore), _cell(validate), _cell(cleanup)],
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                             "language_info": {"name": "python"}},
                "nbformat": 4, "nbformat_minor": 4}
    kernel_dir.mkdir(parents=True, exist_ok=True)
    (kernel_dir / "validation.ipynb").write_text(json.dumps(notebook))
    metadata = {"id": kernel, "title": kernel.split("/")[-1], "code_file": "validation.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
                "enable_internet": False, "dataset_sources": [RDKIT_WHEELS, PUBCHEM, *FPNET,
                                                              *(SIMULATORS if simulators else []),
                                                              *registered_datasets(), *_model_datasets(runs)],
                "competition_sources": [COMPETITION], "model_sources": [],
                "kernel_sources": caches_from.split(",") if caches_from else [kernel] if reuse else []}
    if simulators or image:
        metadata |= {"docker_image": DOCKER_IMAGE, "docker_image_pinning_type": "original"}
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def push(kernel_dir: Path) -> int:
    """Pushes kernel_dir as a new version of its kernel, which Kaggle then runs; returns the version."""
    reply = subprocess.run(["kaggle", "kernels", "push", "-p", str(kernel_dir)], capture_output=True, text=True)
    pushed = re.search(r"Kernel version (\d+) successfully pushed", reply.stdout)
    if not pushed:
        raise RuntimeError(f"Kaggle did not accept the push: {reply.stdout}{reply.stderr}")
    return int(pushed.group(1))


def kaggle_call(arguments: list[str], seconds: int) -> subprocess.CompletedProcess:
    """The Kaggle CLI's reply, a call with none in `seconds` counting as failed rather than hanging its caller"""
    try:
        return subprocess.run(["kaggle", *arguments], capture_output=True, text=True, timeout=seconds)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(arguments, 1, "", f"No answer from Kaggle in {seconds} s")


def wait(kernel: str) -> str:
    """Polls the kernel's latest version until its run ends, logging its status; returns the last one.

    Raises:
        TimeoutError: If the run goes on past MAX_WAIT_SECONDS.
    """
    pause, failing, deadline = POLL_SECONDS, None, time.time() + MAX_WAIT_SECONDS
    while True:
        if time.time() > deadline:
            raise TimeoutError(f"{kernel} still runs after {MAX_WAIT_SECONDS} s; collect its output once it ends")
        time.sleep(pause)
        status = kaggle_call(["kernels", "status", kernel], STATUS_SECONDS)
        if status.returncode:
            failing = failing or time.time()
            if time.time() - failing > FAILING_SECONDS:
                raise RuntimeError(f"Status checks of {kernel} keep failing: {status.stderr.strip()}")
            pause = min(2 * pause, LONGEST_PAUSE)
            continue
        pause, failing = POLL_SECONDS, None
        log(status.stdout.strip())
        if not any(state in status.stdout for state in ("QUEUED", "RUNNING")):
            return status.stdout.strip()


def download(kernel: str, output: Path) -> None:
    """Downloads the records and log of the kernel's last run into `output`, retrying while Kaggle fails to serve them.

    Raises:
        RuntimeError: If every one of DOWNLOAD_ATTEMPTS fails.
    """
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        fetched = kaggle_call(["kernels", "output", kernel, "-p", str(output), "--file-pattern", OUTPUT_FILES,
                               "--page-size", "200"], DOWNLOAD_SECONDS)
        if not fetched.returncode:
            return
        log(f"Downloading {kernel}'s output failed ({attempt}/{DOWNLOAD_ATTEMPTS}): {fetched.stderr.strip()[-200:]}")
        time.sleep(DOWNLOAD_PAUSE_SECONDS)
    raise RuntimeError(f"Could not download {kernel}'s output; collect it once Kaggle serves it")


def collect(output: Path, runs_dir: Path, stamp: str, notes: dict[str, dict]) -> tuple[list[Path], list[str]]:
    """Moves each run's record from a kernel's output to runs_dir/<stamp>-<label>/, noting its provenance.

    Args:
        output: The kernel's downloaded output, holding runs/<label>/ and its log.
        runs_dir: Where records are kept.
        stamp: When the runs were pushed.
        notes: Each run's provenance, by label, merged into its run.json.

    Returns:
        The records' new directories, and the labels of runs that saved none.
    """
    logs = sorted(output.glob("*.log"))
    collected, missing = [], []
    for label, note in notes.items():
        record = output / "runs" / label
        if not (record / "molecules.parquet").is_file():
            missing.append(label)
            continue
        destination, repeat = runs_dir / f"{stamp}-{label}", 1
        while destination.exists():  # two kernels staged in one second: the later keeps its own record, after the first
            destination, repeat = runs_dir / f"{stamp}{repeat}-{label}", repeat + 1
        shutil.copytree(record, destination)
        summary = destination / "run.json"
        summary.write_text(json.dumps({**json.loads(summary.read_text()), "label": label, **note}, indent=1) + "\n")
        if logs:
            shutil.copyfile(logs[0], destination / "kaggle.log")
        collected.append(destination)
    return collected, missing


def budget_stops(printed: str) -> list[str]:
    """What a kernel's log says its simulators left out by stopping at their budget, a line for each stop"""
    return [f"{runner} stopped on its budget: {int(scored):,} of {int(asked):,} isomers scored, the rest need another fill"
            for runner, asked, scored in dict.fromkeys(BUDGET_STOP.findall(printed))]


def main(argv: list[str] | None = None, runs: list[Run] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+" if runs is None else "*", type=parse_run, metavar="RUN",
                        help="LABEL[@SOURCE][:NAME=VALUE,...], SOURCE a git ref or directory (default: working tree)")
    parser.add_argument("--kernel", default=KERNEL, help="private Kaggle notebook to run them in")
    parser.add_argument("--stage-only", action="store_true", help="write the notebook without pushing it")
    parser.add_argument("--gpu", action="store_true", help="run on a GPU, where main._fpnet runs FPNet")
    parser.add_argument("--caches-from", help="another validation kernel whose last output's warm caches to read")
    parser.add_argument("--simulators", action="store_true", help="on the GPU, with the simulators' datasets and image")
    parser.add_argument("--image", action="store_true", help="on the simulators' image, as the caches were written")
    parser.add_argument("--cpu", action="store_true", help="with --simulators, on the CPU: about 1.3 s an isomer")
    args = parser.parse_args(argv)
    args.runs = runs if runs is not None else args.runs
    kernel_dir = KERNEL_DIR if args.kernel == KERNEL else KERNEL_DIR.with_name(f"validation-{args.kernel.split('/')[-1]}")
    if len({run.label for run in args.runs}) != len(args.runs):
        parser.error("every run needs its own label")
    notes = {run.label: provenance(run) for run in args.runs}
    reuse = subprocess.run(["kaggle", "kernels", "status", args.kernel], capture_output=True).returncode == 0
    stage(args.runs, kernel_dir, train_sources(), args.kernel, reuse, args.gpu or (args.simulators and not args.cpu), args.caches_from,
          args.simulators, args.image)
    log(f"Staged {', '.join(notes)} in {kernel_dir}" + (f", reading the warm caches of {args.caches_from}"
                                                        if args.caches_from else
                                                        ", reading the warm caches of its last run" if reuse else ""))
    if args.stage_only:
        return 0
    stamp = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    version = push(kernel_dir)
    log(f"Pushed version {version} of {args.kernel}; waiting for its run")
    status = wait(args.kernel)
    with tempfile.TemporaryDirectory() as output:
        download(args.kernel, Path(output))
        collected, missing = collect(Path(output), RUNS_DIR, stamp, notes)
        stops = [stop for kernel_log in Path(output).glob("*.log")
                 for stop in budget_stops(kernel_log.read_text(errors="ignore"))]
        if missing:
            RUNS_DIR.mkdir(exist_ok=True)
            for kernel_log in Path(output).glob("*.log"):
                shutil.copyfile(kernel_log, RUNS_DIR / f"{stamp}-kaggle.log")
    for directory in collected:
        log(f"Saved {directory}")
    for stop in stops:
        log(stop)
    if missing:
        log(f"No record of {', '.join(missing)} ({status}); see {RUNS_DIR / f'{stamp}-kaggle.log'}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
