#!/usr/bin/env python3
"""main's MetFrag-lite fragment score and the same-formula re-rank it drives."""
import os
import sys

import numpy as np
import pytest

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import main

BENZOIC = "OC(=O)c1ccccc1"  # C7H6O2
HYDROXYBENZALDEHYDE = "O=Cc1ccc(O)cc1"  # C7H6O2 too
ETHER = "C#COC=CC#COC"  # C7H6O2, explains neither peak
SPECTRUM = (np.array([105.0335, 77.0386]), np.array([1.0, 0.5]), "[M+H]+", "positive")  # benzoic acid's fragments


def test_ethanol_breaks_into_its_pieces():
    """The intact molecule at no cut, CH3 and CH2OH at one"""
    masses, cuts = main._fragment_masses("CCO")
    found = dict(zip(np.round(masses, 4), cuts))
    assert found[46.0419] == 0 and found[15.0235] == 1 and found[31.0184] == 1


def test_the_structure_whose_fragments_are_seen_scores_highest():
    scores = main._fragment_scores([SPECTRUM], [BENZOIC, HYDROXYBENZALDEHYDE, ETHER, "not a smiles"])
    assert scores[0] == pytest.approx(1.0)
    assert scores[0] > scores[1] > scores[2] == 0.0
    assert scores[3] is None


def test_the_rerank_reorders_a_formula_within_its_own_slots(monkeypatch):
    """A same-formula candidate explaining the peaks takes its group's first slot; the other formula keeps its"""
    monkeypatch.setattr(main, "FRAGMENT_RERANK", 5.0)
    scored = [(ETHER, "KEY1", 3.0), ("CCO", "KEY2", 2.0), (BENZOIC, "KEY3", 1.0), (HYDROXYBENZALDEHYDE, "KEY4", 0.5)]
    reranked = main._fragment_reranked(scored, [SPECTRUM])
    assert [key for _, key in reranked] == ["KEY3", "KEY2", "KEY4", "KEY1"]


def test_no_weight_reorders_nothing(monkeypatch):
    monkeypatch.setattr(main, "FRAGMENT_RERANK", 0.0)
    scored = [(HYDROXYBENZALDEHYDE, "KEY1", 3.0), ("CCO", "KEY2", 2.0), (BENZOIC, "KEY3", 1.0)]
    assert [key for _, key in main._fragment_reranked(scored, [SPECTRUM])] == ["KEY1", "KEY2", "KEY3"]


def test_metric_identities_join_tautomers_the_raw_keys_tell_apart():
    """Acetone and its enol have two InChIKey14s but one canonical tautomer, which the metric compares"""
    assert main._inchikey14("CC(C)=O") != main._inchikey14("C=C(C)O")
    assert main._metric_identity("CC(C)=O") == main._metric_identity("C=C(C)O") is not None


def test_distinct_guesses_drop_a_repeated_identity_and_fill_from_below():
    """A guess the metric reads as an earlier one is dropped and the next takes its place, the rest in order"""
    guesses = [("CC(C)=O", "KEY0"), ("C=C(C)O", "KEY1"), ("CCO", "KEY2"), ("CCN", "KEY3")]
    assert main._metric_distinct(guesses, 3) == [("CC(C)=O", "KEY0"), ("CCO", "KEY2"), ("CCN", "KEY3")]


def test_distinct_guesses_are_skipped_once_the_run_is_late(monkeypatch):
    """Past METRIC_DISTINCT_UNTIL seconds from the start a molecule's guesses are kept as fused, so a slow machine's
    run still ends inside 15 minutes; before it they are deduplicated"""
    guesses = [("CC(C)=O", "KEY0"), ("C=C(C)O", "KEY1"), ("CCO", "KEY2")]
    monkeypatch.setattr(main, "METRIC_DISTINCT_UNTIL", 100.0)
    monkeypatch.setattr(main, "_STARTED", main.time.time() - 1000.0)
    assert main._distinct(guesses) == guesses
    monkeypatch.setattr(main, "_STARTED", main.time.time())
    assert main._distinct(guesses) == [("CC(C)=O", "KEY0"), ("CCO", "KEY2")]


def test_distinct_guesses_never_lower_a_first_hit():
    """Dropping repeats moves no guess down: every kept guess's rank is at most its rank before"""
    guesses = [(smiles, f"KEY{index}") for index, smiles in enumerate(["CC(C)=O", "C=C(C)O", "CCO", "OCC", "CCN"])]
    kept = main._metric_distinct(guesses, 5)
    assert all(kept.index(guess) <= guesses.index(guess) for guess in kept)
