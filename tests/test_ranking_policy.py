#!/usr/bin/env python3
"""Load selected ranking artifacts through the production policy path."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rdkit

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from casmi26.pipeline import _ranking_code_key, _ranking_policy, _store_key
from casmi26.reranker import CandidateRanker
from test_reranker import _methylation_queries


@pytest.fixture(autouse=True)
def local_paths(monkeypatch):
    """The policy is looked for beside the data directory, as locally; inside a Kaggle notebook (where these tests also
    run) main would otherwise look in the working directory's data/cache/reranker"""
    from casmi26 import pipeline as main
    monkeypatch.setattr(main, "KAGGLE_INPUT", Path("/nonexistent-kaggle-input"))

def _artifacts(tmp_path):
    """Fit a real model and select it alongside a real, small training parquet."""
    data_dir = tmp_path / "data" / "raw"
    data_dir.mkdir(parents=True)
    pd.DataFrame({
        "normalized_smiles": ["Oc1ccccc1", "COc1ccccc1"],
        "adduct": ["[M+H]+", "[M+H]+"], "precursor_mz": [95.0491, 109.0648],
        "ms2_mzs": [[65.0386, 77.0386], [77.0386, 94.0413]],
        "ms2_normalized_intensities": [[0.3, 1.0], [0.8, 1.0]],
    }).to_parquet(data_dir / "train.parquet", index=False)
    directory = data_dir.parent / "cache" / "reranker"
    train = _methylation_queries(16)
    model = CandidateRanker(n_estimators=10, min_data_in_leaf=2).fit(*train)
    retrieval = {"parent_limit": 50, "direct_limit": 25, "modified": False}
    code_key, data_key = _ranking_code_key(), _store_key(data_dir)
    model.metadata = {"code_key": code_key, "data_key": data_key, "retrieval": retrieval.copy()}
    model_path = directory / "model.json"
    model.save(model_path)
    policy = {
        "schema_version": 1, "method": "model_tiebreak", "rdkit_version": rdkit.__version__,
        "code_key": code_key, "data_key": data_key, "model_path": "model.json", **retrieval,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }
    (directory / "policy.json").write_text(json.dumps(policy), encoding="utf-8")
    return data_dir, model_path, policy, model, train[0]


def test_selected_model_policy_loads_with_identical_predictions(tmp_path):
    """Production finds the adjacent cache and restores the selected fitted model."""
    data_dir, _, policy, original, features = _artifacts(tmp_path)
    loaded_policy, loaded = _ranking_policy(data_dir)
    assert loaded_policy == policy
    assert loaded.metadata == original.metadata
    np.testing.assert_array_equal(loaded.predict(features), original.predict(features))


def test_model_bytes_replaced_after_policy_selection_are_rejected(tmp_path):
    """Even a still-valid JSON file must be the exact model that was selected."""
    data_dir, model_path, _, _, _ = _artifacts(tmp_path)
    model_path.write_bytes(model_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Ranking model does not match the selected policy; fit it again"):
        _ranking_policy(data_dir)


def test_matching_hash_cannot_hide_a_different_model_retrieval_budget(tmp_path):
    """A model trained for another candidate pool cannot reuse this policy."""
    data_dir, model_path, policy, model, _ = _artifacts(tmp_path)
    model.metadata["retrieval"]["parent_limit"] = 100
    model.save(model_path)
    policy["model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    (model_path.parent / "policy.json").write_text(json.dumps(policy), encoding="utf-8")
    with pytest.raises(ValueError, match="Ranking model provenance does not match the selected policy; fit it again"):
        _ranking_policy(data_dir)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
