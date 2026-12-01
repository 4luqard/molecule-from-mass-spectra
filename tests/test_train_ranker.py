#!/usr/bin/env python3
"""Train-only fitting, grouped validation and candidate-cache regression tests."""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main
from reranker import Candidate, ChemistryCache, Evidence, canonical_key, heuristic_scores
from warm_kernels import main_kernels as warm_up  # noqa: F401 (conftest.py compiles these tests' kernels with it)
from scripts.train_ranker import (
    FoldData, PENALTIES, _combined_metrics, _composition, _direct_ranks, _evaluate_cv, _identity_sources, _metrics,
    _pack_fold, _prepare_fold, _ranks, _training_arrays,
)


def _candidate(smiles, score, direct=False, sibling_count=1):
    return Candidate(smiles, canonical_key(smiles), [Evidence(
        parent_key=canonical_key(smiles), score=score, direct=direct, sibling_count=sibling_count,
    )])


def _fold(answers, pools, direct_present=None):
    """Pack actual chemical candidates through the offline training interface."""
    pools = {query: sorted(candidates, key=lambda candidate: candidate.key) for query, candidates in pools.items()}
    legacy = {query: [candidate.smiles for candidate in candidates] for query, candidates in pools.items()}
    return _pack_fold(pools, answers, legacy, direct_present or dict.fromkeys(answers, False), ChemistryCache())


def test_cache_roundtrip_preserves_evidence_scores_and_empty_queries(tmp_path):
    ethanol = _candidate("CCO", 0.95, sibling_count=10)
    ethanol.evidence.append(Evidence(parent_key=canonical_key("CO"), score=0.85, sibling_count=1))
    dimethyl_ether = _candidate("COC", 0.8, direct=True)
    data = _fold({1: "CCO", 2: "CCCC"}, {1: [ethanol, dimethyl_ether], 2: []})
    path = tmp_path / "features.npz"
    data.save(path)
    cached = FoldData.load(path)
    for name in FoldData.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(cached, name), getattr(data, name))
    ordered = sorted([ethanol, dimethyl_ether], key=lambda candidate: candidate.key)
    for index, (analog, siblings) in enumerate(PENALTIES):
        np.testing.assert_array_equal(cached.heuristic_grid[index], heuristic_scores(ordered, analog, siblings))
    assert cached.indptr.tolist() == [0, 2, 2]


def test_canonical_query_groups_cannot_leak_between_fit_and_validation():
    keto, enol, independent, holdout = "CC(=O)C", "C=C(C)O", "CCO", "CCCO"
    answers = {1: keto, 2: enol, 3: independent, 4: holdout}
    data = _fold(answers, {query: [_candidate(smiles, 0.9), _candidate("CO", 0.1)]
                           for query, smiles in answers.items()})
    x, y, groups = _training_arrays([data], {canonical_key(keto), canonical_key(holdout)})
    assert set(groups) == {3}
    assert len(x) == len(y) == 2
    assert int(y.sum()) == 1


def test_metrics_count_empty_pools_and_split_direct_from_expanded_answers():
    data = _fold({1: "CCO", 2: "CCCO", 3: "CCCC"}, {
        1: [_candidate("CCO", 0.9, direct=True)],
        2: [_candidate("CCCO", 0.7), _candidate("COC", 0.8, direct=True)],
        3: [],
    }, {1: True, 2: False, 3: False})
    scores = data.heuristic_grid[PENALTIES.index((0.0, 0.0))]
    ranks = _ranks(data, scores)
    assert ranks.tolist() == [1, 2, 0]
    measured = _metrics(data, ranks)
    assert measured["all"]["mrr_at_25"] == 0.5
    assert measured["all"]["pool_recall"] == pytest.approx(2 / 3)
    assert measured["answer_in_library"]["mrr_at_25"] == 1.0
    assert measured["answer_requires_expansion"]["mrr_at_25"] == 0.25
    assert measured["answer_requires_expansion"]["queries"] == 2
    direct = _direct_ranks(data)
    assert direct.tolist() == [1, 0, 0]
    assert _metrics(data, direct, direct_only=True)["all"]["pool_recall"] == pytest.approx(1 / 3)


def test_combined_metrics_weight_queries_not_folds():
    small = _fold({1: "CCO"}, {1: [_candidate("CCO", 1.0)]})
    large = _fold({2: "CCCO", 3: "CCCC"}, {2: [], 3: []})
    result = _combined_metrics([small, large], [np.array([1]), np.array([0, 0])])
    assert result["all"]["mrr_at_25"] == pytest.approx(1 / 3)
    assert result["all"]["queries"] == 3


def _train(smiles):
    molecules = [Chem.MolFromSmiles(value) for value in smiles]
    frame = pd.DataFrame({
        "normalized_smiles": smiles,
        "inchikey14": [Chem.MolToInchiKey(molecule)[:14] for molecule in molecules],
        "molecular_formula": [rdMolDescriptors.CalcMolFormula(molecule) for molecule in molecules],
        "adduct": ["[M+H]+"] * len(smiles),
        "precursor_mz": [rdMolDescriptors.CalcExactMolWt(molecule) + 1.007276452321 for molecule in molecules],
    })
    return frame.astype({column: "category" for column in main.CATEGORICAL_COLUMNS})


def test_library_identity_index_matches_tautomers_without_matching_isomers():
    train = _train(["CC(=O)C", "C=C(C)O", "CCOC", "CCCC"])
    sources = np.array([11, 12, 13, 14])
    identities = _identity_sources(train, sources, ["CC(=O)C"], ChemistryCache())
    assert identities[canonical_key("CC(=O)C")] == {11, 12}
    assert identities[canonical_key("CCOC")] == {13}
    assert canonical_key("CCCC") not in identities
    assert _composition("C3H6O") == _composition("C3H9O+")


def test_preparation_holds_query_source_out_of_real_spectral_retrieval(monkeypatch):
    monkeypatch.setattr(main, "ANALOGS", True)  # the answer is only among methanol's methyl analogs
    monkeypatch.setattr(main, "PUBCHEM", False)  # the legacy guesses' PubChem list reads a dataset; spectra are prepared
    train = _train(["CCO", "COC", "CO"])
    sources = np.array([0, 1, 2])
    peaks = pa.table({
        "ms2_mzs": [[15.0, 30.0], [15.0, 40.0], [15.0, 30.0]],
        "ms2_normalized_intensities": [[0.5, 1.0], [1.0, 0.25], [0.5, 1.0]],
    })
    vectors = main._vectors(peaks)
    chemistry = ChemistryCache()
    identities = _identity_sources(train, sources, ["CCO"], chemistry)
    result = _prepare_fold(
        train, sources, np.array([0]), np.array([0]), lambda rows: vectors[rows], chemistry,
        identities, {"parent_limit": 25, "direct_limit": 25, "modified": False},
    )
    assert result.query_ids.tolist() == [0]
    assert not result.direct_present[0]
    correct = np.flatnonzero(result.labels)
    assert len(correct) == 1
    assert result.candidate_keys[correct[0]] == canonical_key("CCO")
    assert result.features[correct[0], 1] == 0  # answer has no own library spectrum


def test_cross_fitting_uses_other_query_groups_and_evaluates_a_real_cpu_model():
    datasets = []
    for fold in range(3):
        answers, pools = {}, {}
        for offset in range(15):
            query = fold * 15 + offset + 1
            answer = "C" * query + "O"
            answers[query] = answer
            pools[query] = [_candidate(answer, 0.95), _candidate("C" * query, 0.8, direct=True)]
        datasets.append(_fold(answers, pools))
    report, penalties = _evaluate_cv(datasets, set())
    assert report["methods"]["model"]["all"]["mrr_at_25"] == 1.0
    assert report["methods"]["heuristic"]["all"]["mrr_at_25"] == 1.0
    assert report["methods"]["direct_only"]["all"]["pool_recall"] == 0.0
    assert penalties == (0.0, 0.0)
    assert [fold["fitting_queries"] for fold in report["fold_fitting"]] == [30, 30, 30]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
