#!/usr/bin/env python3
"""Staging validation runs as a Kaggle notebook, and collecting the records it writes."""
import json
import lzma
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from casmi26 import pipeline as main
from scripts.validation.validate_on_kaggle import Run, budget_stops, collect, module_files, parse_run, stage
from scripts.validation.validation_driver import apply_settings


@pytest.mark.parametrize("spec, expected", [
    ("incumbent", Run("incumbent", None, {})),
    ("shortlist:DENOVO=False", Run("shortlist", None, {"DENOVO": False})),
    ("v20@7c3b5be:PLACEMENT=after,NOVEL_AFTER=2,denovo.GUESSES=3",
     Run("v20", "7c3b5be", {"PLACEMENT": "after", "NOVEL_AFTER": 2, "denovo.GUESSES": 3})),
    ("cut@../tree:NOVEL_FIRST_BELOW=0.5", Run("cut", "../tree", {"NOVEL_FIRST_BELOW": 0.5})),
])
def test_parse_run(spec, expected):
    """A run is its label, its source and its settings, values read as Python literals or else as text"""
    assert parse_run(spec) == expected


@pytest.mark.parametrize("spec", ["bad label", "x:DENOVO", "a/b"])
def test_parse_run_refuses_malformed_specs(spec):
    with pytest.raises(ValueError):
        parse_run(spec)


def test_module_files_of_the_working_tree():
    """Without a source, a run stages the working tree's modules as they are"""
    files = module_files(None)
    assert files["casmi26/pipeline.py"] == (ROOT / "casmi26/pipeline.py").read_bytes()
    assert {"casmi26/metric.py", "casmi26/denovo.py"} <= files.keys()


def test_module_files_refuse_a_version_without_records(tmp_path):
    """A version of pipeline.py that saves no per-molecule records cannot be compared"""
    (tmp_path / "casmi26").mkdir()
    (tmp_path / "casmi26/pipeline.py").write_text("def _validate(data_dir, train):\n    pass\n")
    with pytest.raises(ValueError, match="per-molecule records"):
        module_files(str(tmp_path))


def test_stage_restores_every_run(tmp_path):
    """The notebook's first cell restores each run's modules, the train sources, the driver and the cache"""
    sources = tmp_path / "sources.npy"
    np.save(sources, np.arange(10))
    other = tmp_path / "other"
    other.mkdir()
    (other / "casmi26").mkdir()
    (other / "casmi26/pipeline.py").write_bytes((ROOT / "casmi26/pipeline.py").read_bytes() + b"# another version\n")
    runs = [parse_run("incumbent"), parse_run(f"other@{other}:DENOVO=False")]
    kernel_dir = tmp_path / "kernel"
    stage(runs, kernel_dir, sources, "owner/slug")
    notebook = json.loads((kernel_dir / "validation.ipynb").read_text())
    metadata = json.loads((kernel_dir / "kernel-metadata.json").read_text())
    assert metadata["id"] == "owner/slug" and metadata["is_private"] and not metadata["enable_internet"]
    working = tmp_path / "working"
    working.mkdir()
    subprocess.run([sys.executable, "-"], input=notebook["cells"][0]["source"], text=True, cwd=working, check=True)
    assert (working / "code/incumbent/casmi26/pipeline.py").read_bytes() == (ROOT / "casmi26/pipeline.py").read_bytes()
    assert (working / "code/other/casmi26/pipeline.py").read_bytes() == (other / "casmi26/pipeline.py").read_bytes()
    assert not (working / "code/other/casmi26/denovo.py").exists()
    assert (working / "driver.py").read_bytes() == (ROOT / "scripts/validation/validation_driver.py").read_bytes()
    assert (working / "cache.py").is_file()
    assert np.load(lzma.open(working / "train_sources.npy.xz")).tolist() == list(range(10))
    assert '"DENOVO": false' in notebook["cells"][1]["source"]


def _run_cell(source: str, working: Path) -> None:
    subprocess.run([sys.executable, "-"], input=source, text=True, cwd=working, check=True)


def test_caches_pass_from_one_run_to_the_next(tmp_path, monkeypatch):
    """A run reads the memos and caches its kernel's last output kept, and keeps them, the newest of each, again"""
    import scripts.validation.validate_on_kaggle as runner

    sources = tmp_path / "sources.npy"
    np.save(sources, np.arange(3))
    previous = tmp_path / "input/casmi26-validation/validation-cache"
    (previous / "halves").mkdir(parents=True)
    (previous / "metric_memos.pickle").write_bytes(b"memos")
    (previous / "halves/old.pickle").write_bytes(b"old halves")
    (previous / "peaks").mkdir()
    (previous / "peaks/rows.pickle").write_bytes(b"peaks")
    halves = tmp_path / "tmp-cache/halves"
    monkeypatch.setattr(runner, "INPUT_DIR", tmp_path / "input")
    monkeypatch.setattr(runner, "CACHE_ROOT", tmp_path / "tmp-cache")
    kernel_dir = tmp_path / "kernel"
    stage([parse_run("incumbent")], kernel_dir, sources, "owner/casmi26-validation", reuse=True)
    assert json.loads((kernel_dir / "kernel-metadata.json").read_text())["kernel_sources"] == [
        "owner/casmi26-validation"]
    cells = [cell["source"] for cell in json.loads((kernel_dir / "validation.ipynb").read_text())["cells"]]
    working = tmp_path / "working"
    working.mkdir()
    _run_cell(cells[0], working)
    assert (working / "cache.pickle").read_bytes() == b"memos"
    assert (halves / "old.pickle").read_bytes() == b"old halves"
    assert (tmp_path / "tmp-cache/peaks/rows.pickle").read_bytes() == b"peaks"
    for name in ("new1", "new2", "new3"):  # this run's splits, newer than the restored one
        (halves / f"{name}.pickle").write_bytes(name.encode())
    (working / "cache.pickle").write_bytes(b"more memos")
    _run_cell(cells[2], working)
    kept = working / "validation-cache"
    assert (kept / "metric_memos.pickle").read_bytes() == b"more memos"
    assert sorted(path.name for path in (kept / "halves").iterdir()) == ["new1.pickle", "new2.pickle", "new3.pickle"]
    assert [path.name for path in (kept / "peaks").iterdir()] == ["rows.pickle"]
    assert not (working / "code").exists() and not (working / "cache.pickle").exists()


def test_first_run_reads_no_earlier_output(tmp_path):
    """A kernel's first run has no earlier output to mount"""
    sources = tmp_path / "sources.npy"
    np.save(sources, np.arange(3))
    stage([parse_run("incumbent")], tmp_path / "kernel", sources, "owner/slug", reuse=False)
    assert json.loads((tmp_path / "kernel/kernel-metadata.json").read_text())["kernel_sources"] == []


def test_apply_settings():
    """Settings override the constants of main or of the module they name, and must exist there"""
    denovo_was = main.DENOVO
    try:
        apply_settings({"DENOVO": not denovo_was})
        assert main.DENOVO is (not denovo_was)
    finally:
        main.DENOVO = denovo_was
    with pytest.raises(AttributeError, match="DENOV0"):
        apply_settings({"DENOV0": False})


def test_download_retries_while_kaggle_fails_to_serve_the_output(tmp_path, monkeypatch):
    """A 502 right after a run ends is retried; only repeated failures give up"""
    import scripts.validation.validate_on_kaggle as runner

    replies = iter([1, 1, 0])
    calls = []
    monkeypatch.setattr(runner.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(runner.subprocess, "run", lambda command, **kwargs: calls.append(command) or subprocess.CompletedProcess(
        command, next(replies), "", "502 Server Error: Bad Gateway"))
    runner.download("owner/slug", tmp_path)
    assert len(calls) == 3 and calls[0][:4] == ["kaggle", "kernels", "output", "owner/slug"]
    replies = iter([1] * runner.DOWNLOAD_ATTEMPTS)
    with pytest.raises(RuntimeError, match="Could not download"):
        runner.download("owner/slug", tmp_path)


def test_collect_moves_records_and_notes_their_provenance(tmp_path):
    """Each run's record moves to the runs directory, its run.json noting where its code came from"""
    output, runs_dir = tmp_path / "output", tmp_path / "runs"
    (output / "runs/shortlist").mkdir(parents=True)
    (output / "runs/shortlist/molecules.parquet").write_bytes(b"records")
    (output / "runs/shortlist/run.json").write_text(json.dumps({"code": "abc"}))
    (output / "validation.log").write_text("log")
    provenance = {"shortlist": {"source": "working tree", "commit": "1234567"}, "missing": {}}
    collected, missing = collect(output, runs_dir, "20261028T120000Z", provenance)
    assert collected == [runs_dir / "20261028T120000Z-shortlist"] and missing == ["missing"]
    summary = json.loads((collected[0] / "run.json").read_text())
    assert summary == {"code": "abc", "label": "shortlist", "source": "working tree", "commit": "1234567"}
    assert (collected[0] / "molecules.parquet").read_bytes() == b"records"
    assert (collected[0] / "kaggle.log").read_text() == "log"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_a_simulator_stopped_by_its_budget_is_named_once_however_often_the_log_prints_it():
    stopped = ("[16670.9 s] ice_runner.py: status budget, n_mols 174, n_mols_covered 174, n_mols_scored 119, "
               "n_cands 7920, n_scored 6092, seconds 16205.01, device cpu")
    finished = "[ 900.0 s] gl_runner.py: status ok, n_mols 174, n_cands 7920, n_scored 7920"
    assert budget_stops(f"{stopped}\n{stopped}\n{finished}\n") == [
        "ice_runner.py stopped on its budget: 6,092 of 7,920 isomers scored, the rest need another fill"]


def test_a_kaggle_call_that_hangs_counts_as_failed_instead_of_stopping_the_wait(monkeypatch):
    import scripts.validation.validate_on_kaggle as runner

    def hangs(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(runner.subprocess, "run", hangs)
    reply = runner.kaggle_call(["kernels", "status", "owner/slug"], 5)
    assert reply.returncode == 1 and "5 s" in reply.stderr



def test_a_wait_backs_off_while_kaggle_refuses_and_returns_to_its_pace_once_it_answers(monkeypatch):
    import scripts.validation.validate_on_kaggle as runner

    pauses, codes = [], iter([1, 1, 1, 0, 1, 0])
    monkeypatch.setattr(runner.time, "sleep", pauses.append)
    monkeypatch.setattr(runner, "log", lambda *_: None)

    def call(arguments, seconds):
        code = next(codes)
        done = len(pauses) == 6
        state = "COMPLETE" if done else "RUNNING"
        return subprocess.CompletedProcess(arguments, code, "" if code else f'has status "KernelWorkerStatus.{state}"',
                                           "429 Too Many Requests" if code else "")

    monkeypatch.setattr(runner, "kaggle_call", call)
    assert "COMPLETE" in runner.wait("owner/slug")
    assert pauses == [60, 120, 240, 480, 60, 120]


def test_runs_staged_in_the_same_second_keep_their_own_records(tmp_path):
    for content in ("first", "second"):
        output = tmp_path / content
        (output / "runs" / "label").mkdir(parents=True)
        (output / "runs" / "label" / "molecules.parquet").write_text(content)
        (output / "runs" / "label" / "run.json").write_text("{}")
        collect(output, tmp_path / "saved", "20261108T055719Z", {"label": {}})
    saved = sorted((tmp_path / "saved").glob("*-label"))
    assert [path.name for path in saved] == ["20261108T055719Z-label", "20261108T055719Z1-label"]
    assert [(path / "molecules.parquet").read_text() for path in saved] == ["first", "second"]
