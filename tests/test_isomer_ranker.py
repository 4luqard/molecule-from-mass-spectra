#!/usr/bin/env python3
"""ISOMER_RANKER: a formula's members reordered within its own slots by a learned ranker over their features."""
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from casmi26 import pipeline as main

BENZOIC, SALICYLALDEHYDE, HYDROXYBENZALDEHYDE = "OC(=O)c1ccccc1", "O=Cc1ccccc1O", "O=Cc1ccc(O)cc1"  # C7H6O2
ETHANOL = "CCO"  # alone of its formula


def _scored():
    return [(BENZOIC, "BENZOICBENZOIC", 3.0), (ETHANOL, "ETHANOLETHANOL", 2.5), (SALICYLALDEHYDE, "SALICYLSALICYL", 2.0),
            (HYDROXYBENZALDEHYDE, "HYDROXYHYDROXY", 1.0)]


def _model(column, monkeypatch):
    """a stand-in ranker scoring by one feature, and the features it was handed"""
    seen = []
    monkeypatch.setattr(main, "ISOMER_RANKER", ("o", "d", "f"))
    monkeypatch.setattr(main, "_ISOMER_MODEL", SimpleNamespace(predict=lambda x: seen.append(x) or x[:, column]))
    return seen


def test_members_move_only_within_their_formula_s_slots_by_the_model(monkeypatch):
    seen = _model(1, monkeypatch)  # the first simulator's standardized score
    monkeypatch.setattr(main, "_pool_keys", lambda: np.array(sorted(key.encode() for _, key, _ in _scored()), dtype="S14"))
    simulated = [{BENZOIC: 0.1, SALICYLALDEHYDE: 0.2, HYDROXYBENZALDEHYDE: 0.9}, {BENZOIC: 0.5, SALICYLALDEHYDE: 0.4,
                                                                                   HYDROXYBENZALDEHYDE: 0.6}]
    ranked = main._fragment_reranked(_scored(), [], simulated)
    assert [smiles for smiles, _ in ranked] == [HYDROXYBENZALDEHYDE, ETHANOL, SALICYLALDEHYDE, BENZOIC]
    assert len(seen) == 1 and seen[0].shape == (3, 16)  # one formula of three members, sixteen features


def test_the_pool_flag_marks_what_the_pool_lacks_and_an_outside_answer(monkeypatch):
    seen = _model(4, monkeypatch)  # the flag
    pool = [b"BENZOICBENZOIC", b"ETHANOLETHANOL", b"HYDROXYHYDROXY"]  # the pool lacks salicylaldehyde
    monkeypatch.setattr(main, "_pool_keys", lambda: np.array(sorted(pool), dtype="S14"))
    main._fragment_reranked(_scored(), [], [])
    assert list(seen[-1][:, 4]) == [0.0, 1.0, 0.0]
    main._fragment_reranked(_scored(), [], [], outside="HYDROXYHYDROXY")
    assert list(seen[-1][:, 4]) == [0.0, 1.0, 1.0]


def test_features_are_standardized_within_the_formula_and_simulators_count_only_where_both_score():
    columns = [np.array([1.0, 2.0, np.nan]), np.array([3.0, 1.0, 2.0])]
    x = main._isomer_features(np.array([3.0, 2.0, 1.0]), columns, [0, 2, 3], np.zeros(3))
    assert np.allclose(x[:, 0], [1.2247, 0.0, -1.2247], atol=1e-4)
    assert x[2, 1] == 0.0 and x[2, 2] == 0.0 and x[2, 15] == 0.0  # the third member lacks the first simulator
    assert np.allclose(x[:, 3], -np.log([1.0, 3.0, 4.0]))


def test_without_a_ranker_the_re_rank_is_the_one_before(monkeypatch):
    monkeypatch.setattr(main, "ISOMER_RANKER", None)
    monkeypatch.setattr(main, "FRAGMENT_RERANK", 0.0)
    assert main._fragment_reranked(_scored(), [], None) == [(smiles, key) for smiles, key, _ in _scored()]
