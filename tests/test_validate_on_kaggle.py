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

import main
from scripts.validate_on_kaggle import Run, collect, module_files, parse_run, stage
from scripts.validation_driver import apply_settings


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
    assert files["main.py"] == (ROOT / "main.py").read_bytes()
    assert {"metric.py", "denovo.py"} <= files.keys()


def test_module_files_refuse_a_version_without_records(tmp_path):
    """A version of main.py that saves no per-molecule records cannot be compared"""
    (tmp_path / "main.py").write_text("def _validate(data_dir, train):\n    pass\n")
    with pytest.raises(ValueError, match="per-molecule records"):
        module_files(str(tmp_path))


def test_stage_restores_every_run(tmp_path):
    """The notebook's first cell restores each run's modules, the train sources, the driver and the cache"""
    sources = tmp_path / "sources.npy"
    np.save(sources, np.arange(10))
    other = tmp_path / "other"
    other.mkdir()
    (other / "main.py").write_bytes((ROOT / "main.py").read_bytes() + b"# another version\n")
    runs = [parse_run("incumbent"), parse_run(f"other@{other}:DENOVO=False")]
    kernel_dir = tmp_path / "kernel"
    stage(runs, kernel_dir, sources, "owner/slug")
    notebook = json.loads((kernel_dir / "validation.ipynb").read_text())
    metadata = json.loads((kernel_dir / "kernel-metadata.json").read_text())
    assert metadata["id"] == "owner/slug" and metadata["is_private"] and not metadata["enable_internet"]
    working = tmp_path / "working"
    working.mkdir()
    subprocess.run([sys.executable, "-"], input=notebook["cells"][0]["source"], text=True, cwd=working, check=True)
    assert (working / "code/incumbent/main.py").read_bytes() == (ROOT / "main.py").read_bytes()
    assert (working / "code/other/main.py").read_bytes() == (other / "main.py").read_bytes()
    assert not (working / "code/other/denovo.py").exists()
    assert (working / "driver.py").read_bytes() == (ROOT / "scripts/validation_driver.py").read_bytes()
    assert (working / "cache.py").is_file()
    assert np.load(lzma.open(working / "train_sources.npy.xz")).tolist() == list(range(10))
    assert '"DENOVO": false' in notebook["cells"][1]["source"]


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
