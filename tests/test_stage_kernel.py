#!/usr/bin/env python3
import io
import json
import lzma
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reranker import Candidate, CandidateRanker, Evidence, candidate_features

TRAIN_ROWS = 7  # of the train staging is given, whose rows alone it reads
SOURCES = np.arange(TRAIN_ROWS, dtype=np.int64) // 2  # the train sources main._cached_train_sources caches for it


def _data(tmp_path, sources=SOURCES):
    """DATA_DIR as staging reads it: the competition's train, and beside it the train sources main caches"""
    data_dir = tmp_path / "data" / "raw"
    data_dir.mkdir(parents=True)
    pq.write_table(pa.table({"adduct": ["[M+H]+"] * TRAIN_ROWS}), data_dir / "train.parquet")
    (tmp_path / "data" / "cache" / "train_sources").mkdir(parents=True)
    np.save(tmp_path / "data" / "cache" / "train_sources" / "sources.npy", sources)
    return data_dir


def _python3(tmp_path):
    """A directory whose python3, which submit.sh stages with, is this interpreter (a wrapper, not a link: a venv's
    interpreter knows its venv only when run by its own path)"""
    directory = tmp_path / "bin"
    directory.mkdir()
    (directory / "python3").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (directory / "python3").chmod(0o755)
    return directory


def _stage(tmp_path, policy=None, ranker=None, sources=SOURCES):
    """Stage via the real offline CLI and execute its file-restoring cell."""
    ranker_dir = tmp_path / "selected-ranker"
    ranker_dir.mkdir()
    if policy is not None:
        (ranker_dir / "policy.json").write_text(json.dumps(policy), encoding="utf-8")
    if ranker is not None:
        ranker.save(ranker_dir / "model.json")
    stage_dir = tmp_path / "kernel"
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/submit.sh"), "--stage-only"],
        env={**os.environ, "KERNEL_DIR": str(stage_dir), "RANKER_DIR": str(ranker_dir),
             "DATA_DIR": str(_data(tmp_path, sources)), "PATH": f"{_python3(tmp_path)}{os.pathsep}{os.environ['PATH']}"},
        cwd=tmp_path, capture_output=True, text=True,
    )
    if result.returncode:
        return result, stage_dir, ranker_dir, None
    notebook = json.loads((stage_dir / "main.ipynb").read_text())
    working_dir = tmp_path / "working"
    working_dir.mkdir()
    subprocess.run([sys.executable, "-"], input=notebook["cells"][0]["source"], text=True,
                   cwd=working_dir, check=True)
    return result, stage_dir, ranker_dir, working_dir


def test_stages_all_local_modules_without_a_selected_policy(tmp_path):
    """A fresh setup stages runnable sources offline and leaves heuristics as the default."""
    result, stage_dir, _, working_dir = _stage(tmp_path)
    assert result.returncode == 0, result.stderr
    for name in ("main.py", "reranker.py", "spectral_features.py", "formula_from_mass.py", "formula_from_spectrum.py",
                 "formula_lists.py", "formula_scoring.py", "denovo.py", "scripts/v4b_runner.py"):
        assert (working_dir / name).read_bytes() == (ROOT / name).read_bytes()
    sources = np.load(io.BytesIO(lzma.decompress((working_dir / "train_sources.npy.xz").read_bytes())))
    np.testing.assert_array_equal(sources, SOURCES)  # the cached sources, byte for byte, one per train row
    assert not (working_dir / "data/cache/reranker/policy.json").exists()
    assert not (working_dir / "data/cache/reranker/model.json").exists()
    notebook = json.loads((stage_dir / "main.ipynb").read_text())
    assert len(notebook["cells"]) == 2
    # The second cell runs the main.py the first restored, one copy of it in the notebook (Kaggle refuses a push over
    # 1 MiB): after the first, it compiles that file as itself and executes it, once
    probe = "\n".join([notebook["cells"][0]["source"], "ran = []", "exec = ran.append", notebook["cells"][1]["source"],
                       "print(json.dumps([code.co_filename for code in ran]))"])
    ran = subprocess.run([sys.executable, "-"], input=f"import json\n{probe}", cwd=working_dir, capture_output=True,
                         text=True, check=True)
    assert json.loads(ran.stdout.splitlines()[-1]) == [str((working_dir / "main.py").resolve())]
    metadata = json.loads((stage_dir / "kernel-metadata.json").read_text())
    assert metadata["enable_internet"] is False
    assert metadata["docker_image_pinning_type"] == "original"  # the simulators' RDKit wheels need its Python 3.12
    assert metadata["enable_gpu"] is True  # main._fpnet runs its five FPNets there
    assert metadata["dataset_sources"] == [
        "metric/rdkit-2026-3-3-wheel", "dmitriigluzdov/casmi26-pubchem-popularity-prior",
        "dmitriigluzdov/casmi26-fold-safe-fpnet", "ahmedberatozer/casmi26-v2-pool", "turhantas/casmi26-pool-ranker",
        "turhantas/casmi26-analog-library", "ahmedberatozer/casmi26-fpnet-full1",
        "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets", "ahmedberatozer/casmi26-iceberg",
        "ahmedberatozer/casmi26-glacier", "turhantas/casmi26-np-prior", "turhantas/casmi26-isomer-ranker",
        "dmitriigluzdov/casmi26-natural-product-knowledge-table", "takumuhata/casmi26-extlib",
        "turhantas/casmi26-external-conflicts", "ahmedberatozer/casmi26-v4b-models"]
    assert metadata["competition_sources"] == ["enveda-CASMI26-molecule-id-mass-spectra"]


def test_stages_selected_heuristic_policy_without_a_model(tmp_path):
    """Tuned analog penalties survive staging exactly as selected locally."""
    policy = {"method": "heuristic", "parent_limit": 50, "analog_penalty": 0.1, "sibling_penalty": 0.05}
    result, _, ranker_dir, working_dir = _stage(tmp_path, policy)
    assert result.returncode == 0, result.stderr
    assert (working_dir / "data/cache/reranker/policy.json").read_bytes() == (ranker_dir / "policy.json").read_bytes()
    assert not (working_dir / "data/cache/reranker/model.json").exists()


@pytest.mark.parametrize("method", ["model", "model_tiebreak"])
def test_stages_a_fitted_model_and_preserves_its_predictions(tmp_path, method):
    """A selected CPU model can load its embedded artifact and reproduce local predictions."""
    candidates = [
        Candidate("CCO", "LFQSCWFLJHTTHZ", [Evidence("LFQSCWFLJHTTHZ", 0.95, direct=True)]),
        Candidate("COC", "LCGLNKUTAGEVQW", [Evidence("OKKJLVBELUTLKV", 0.3, modification="methyl", sibling_count=4)]),
    ]
    features = np.tile(candidate_features(candidates), (20, 1))
    ranker = CandidateRanker(n_estimators=5, min_data_in_leaf=2).fit(
        features, np.tile([1, 0], 20), np.repeat(np.arange(20), 2),
    )
    result, _, ranker_dir, working_dir = _stage(tmp_path, {"method": method, "parent_limit": 50}, ranker)
    assert result.returncode == 0, result.stderr
    model_path = working_dir / "data/cache/reranker/model.json"
    assert model_path.read_bytes() == (ranker_dir / "model.json").read_bytes()
    np.testing.assert_array_equal(CandidateRanker.load(model_path).predict(features), ranker.predict(features))


@pytest.mark.parametrize("method", ["model", "model_tiebreak"])
def test_selected_model_requires_the_fitted_artifact(tmp_path, method):
    """A selected model cannot accidentally become a heuristic-only Kaggle run."""
    result, _, _, working_dir = _stage(tmp_path, {"method": method})
    assert result.returncode != 0
    assert "Selected model policy requires" in result.stderr
    assert working_dir is None


def test_staging_refuses_train_sources_cached_for_another_train(tmp_path):
    """Sources cached before the competition's train changed would split the new train wrongly: staging stops"""
    result, _, _, working_dir = _stage(tmp_path, sources=SOURCES[:-1])
    assert result.returncode != 0
    assert "Run main.py locally first" in result.stderr
    assert working_dir is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
