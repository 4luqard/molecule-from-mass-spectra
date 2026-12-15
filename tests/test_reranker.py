#!/usr/bin/env python3
"""Candidate ranking through real chemistry, cache files and LightGBM models."""

import math
import os
import sys

import numpy as np
import pytest

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from casmi26 import metric
from casmi26.reranker import (
    Candidate, CandidateRanker, ChemistryCache, Evidence, FEATURE_NAMES, candidate_features,
    canonical_key, heuristic_scores, rank_candidates,
)


def _candidate(smiles, *evidence):
    return Candidate(smiles, canonical_key(smiles), list(evidence))


def test_identity_matches_the_metric_for_tautomers_and_stereoisomers():
    """Alternative pyridone tautomers and alanine stereochemistry consume one slot."""
    metric.install_dependencies()
    for smiles in ["O=c1cccc[nH]1", "Oc1ccccn1", "C[C@H](N)C(=O)O", "CC(N)C(=O)O"]:
        assert canonical_key(smiles) == metric.canonicalize_smiles_to_ik14(smiles)
    assert canonical_key("O=c1cccc[nH]1") == canonical_key("Oc1ccccn1")
    assert canonical_key("C[C@H](N)C(=O)O") == canonical_key("CC(N)C(=O)O")


def test_global_ranking_keeps_a_strong_direct_match_ahead_of_many_siblings():
    """The analog parent's marginally better spectrum does not automatically win."""
    direct = _candidate("COc1ccccc1", Evidence("anisole", 0.90, direct=True))
    analog = _candidate("Cc1ccc(O)cc1", Evidence("phenol", 0.94, modification="methyl", sign=1, sibling_count=4))
    assert rank_candidates([analog, direct]) == [direct, analog]


def test_features_count_independent_parents_and_preserve_direct_evidence():
    """Two spectra of one parent are weaker corroboration than another parent."""
    candidate = _candidate(
        "COc1ccccc1", Evidence("anisole", 0.83, direct=True), Evidence("phenol", 0.96, sibling_count=4),
        Evidence("phenol", 0.89, sibling_count=4), Evidence("guaiacol", 0.90, sibling_count=2),
    )
    row = dict(zip(FEATURE_NAMES, candidate_features([candidate])[0]))
    assert row["direct_available"] == 1
    assert row["direct_score"] == pytest.approx(0.83)
    assert row["best_parent_score"] == pytest.approx(0.96)
    assert row["second_parent_score"] == pytest.approx(0.90)
    assert row["log_parent_count"] == pytest.approx(math.log1p(3))


def test_heuristic_uses_the_best_penalized_path():
    """Selective removal can beat a slightly better but ambiguous addition path."""
    candidate = _candidate(
        "COc1ccccc1", Evidence("phenol", 0.96, sibling_count=4), Evidence("guaiacol", 0.93, sibling_count=1),
    )
    assert heuristic_scores([candidate])[0] == pytest.approx(0.83)


def test_equal_sibling_scores_have_a_canonical_order():
    """Atom enumeration order cannot change submission ranks when evidence ties."""
    evidence = Evidence("phenol", 0.9, modification="methyl", sign=1, sibling_count=4)
    candidates = [_candidate(smiles, evidence) for smiles in ["Cc1ccc(O)cc1", "COc1ccccc1", "Cc1cccc(O)c1", "Cc1ccccc1O"]]
    forward = rank_candidates(candidates, limit=3)
    assert forward == rank_candidates(list(reversed(candidates)), limit=3)
    assert [candidate.key for candidate in forward] == sorted(candidate.key for candidate in candidates)[:3]


def test_modified_similarity_is_used_only_when_available():
    """An unmatched shifted spectrum keeps ordinary cosine as its fallback."""
    candidates = [
        _candidate("COc1ccccc1", Evidence("phenol", 0.4, modified_score=0.92, modified_available=True)),
        _candidate("Cc1ccc(O)cc1", Evidence("cresol", 0.8, direct=True)),
    ]
    assert rank_candidates(candidates)[0] is candidates[1]
    assert rank_candidates(candidates, modified=True)[0] is candidates[0]


def test_chemistry_cache_reopens_without_recomputing_payloads(tmp_path):
    """Warm runs recover both canonical identity and atom-site analog records."""
    path = tmp_path / "chemistry.sqlite"
    smiles = "COc1ccccc1"
    key = canonical_key(smiles)
    payload = [[smiles, key, 8, False, 1, 0]]
    with ChemistryCache(path) as cache:
        cache.put("identity", smiles, key)
        cache.put("analogs-v1", "phenol:methyl:1", payload)
    with ChemistryCache(path) as cache:
        assert cache.get("identity", smiles) == key
        assert cache.get("analogs-v1", "phenol:methyl:1") == payload
        assert cache.get("identity", "CCO") is None


def _methylation_queries(count, offset=0):
    """Equal-scoring methylation siblings differ in their attachment atoms."""
    rows, labels, groups = [], [], []
    for query in range(offset, offset + count):
        evidence = dict(score=0.8 + 0.001 * (query % 10), modification="methyl", sign=1, sibling_count=4)
        candidates = [
            _candidate("COc1ccccc1", Evidence("phenol", site_atomic_num=8, site_degree=1, **evidence)),
            _candidate("Cc1ccc(O)cc1", Evidence("phenol", site_atomic_num=6, site_aromatic=True, site_degree=2, **evidence)),
        ]
        candidates.sort(key=lambda candidate: candidate.key)
        rows.extend(candidate_features(candidates))
        labels.extend(candidate.smiles == "COc1ccccc1" for candidate in candidates)
        groups.extend([f"query_{query}"] * 2)
    return np.asarray(rows), np.asarray(labels), np.asarray(groups)


def test_ranker_learns_a_site_preference_and_reloads_identical_predictions(tmp_path):
    """Fit real LightGBM and reuse its model string in a fresh ranker instance."""
    train = _methylation_queries(32)
    validation = _methylation_queries(8, offset=32)
    ranker = CandidateRanker(n_estimators=30, min_data_in_leaf=2).fit(*train, validation=validation)
    predictions = ranker.predict(validation[0])
    assert np.min(predictions[validation[1]]) > np.max(predictions[~validation[1]])
    assert ranker.model.best_score["validation"]["mrr_at_25"] == 1.0
    path = tmp_path / "ranker.json"
    ranker.metadata = {"training_queries": 32, "selected_method": "classifier"}
    ranker.save(path)
    loaded = CandidateRanker.load(path)
    np.testing.assert_array_equal(loaded.predict(validation[0]), predictions)
    assert loaded.metadata == ranker.metadata
    assert candidate_features([]).shape == (0, len(FEATURE_NAMES))


def test_ranker_rejects_query_overlap_between_fit_and_validation():
    """The same query cannot select its own model iteration."""
    queries = _methylation_queries(8)
    with pytest.raises(ValueError, match="disjoint"):
        CandidateRanker().fit(*queries, validation=queries)


def test_model_breaks_equal_parent_scores_without_overriding_stronger_spectra():
    """A learned methylation-site preference resolves siblings after spectral ranking."""
    model = CandidateRanker(n_estimators=30, min_data_in_leaf=2).fit(*_methylation_queries(32))
    anisole = _candidate("COc1ccccc1", Evidence(
        "phenol", 0.80, modification="methyl", sign=1, sibling_count=4, site_atomic_num=8, site_degree=1,
    ))
    para_cresol = _candidate("Cc1ccc(O)cc1", Evidence(
        "phenol", 0.80, modification="methyl", sign=1, sibling_count=4,
        site_atomic_num=6, site_aromatic=True, site_degree=2,
    ))
    ortho_cresol = _candidate("Cc1ccccc1O", Evidence(
        canonical_key("Cc1ccccc1O"), 0.95, direct=True,
    ))
    candidates = [para_cresol, anisole, ortho_cresol]
    assert rank_candidates(candidates, model=model)[0] == anisole
    assert rank_candidates(candidates, model=model, model_tiebreak=True) == [ortho_cresol, anisole, para_cresol]
    assert rank_candidates(list(reversed(candidates)), model=model, model_tiebreak=True) == [
        ortho_cresol, anisole, para_cresol,
    ]


def test_model_tie_breaking_requires_a_model():
    with pytest.raises(ValueError, match="requires a fitted"):
        rank_candidates([_candidate("CCO", Evidence("ethanol", 1.0, direct=True))], model_tiebreak=True)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
