#!/usr/bin/env python3
"""main's forward-model evidence (SIMULATORS): which candidates are simulated, the runners' input, the re-rank of a
formula's members by their scores within its own slots, and the commit run's smoke switch."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import main

ROOT = Path(parent_dir)
BENZOIC = "OC(=O)c1ccccc1"  # C7H6O2
HYDROXYBENZALDEHYDE = "O=Cc1ccc(O)cc1"  # C7H6O2 too
SALICYLALDEHYDE = "O=Cc1ccccc1O"  # C7H6O2 too
ETHANOL = "CCO"  # alone of its formula
SPECTRUM = (np.array([105.0335, 77.0386]), np.array([1.0, 0.5]), "[M+H]+", "positive")  # benzoic acid's fragments


def test_only_members_of_a_formula_with_isomers_in_the_window_are_simulated():
    """A structure alone of its formula has no isomer to be told from, so the simulators skip it"""
    window = [(HYDROXYBENZALDEHYDE, "KEY1", 3.0), (ETHANOL, "KEY2", 2.0), (BENZOIC, "KEY3", 1.0)]
    assert main._isomers(window) == [HYDROXYBENZALDEHYDE, BENZOIC]


def test_the_runners_read_a_molecule_s_covered_spectra_and_its_isomers():
    """Each molecule's [M+H]+ and [M+Na]+ spectra go with its candidates; other adducts are not sent"""
    peaks = pd.DataFrame({
        "molecule_id": ["m_0", "m_0", "m_1"], "adduct": ["[M+H]+", "[M-H]-", "[M+Na]+"],
        "precursor_mz": [123.0441, 121.0295, 145.0260], "ionization_mode": ["positive", "negative", "positive"],
        "collision_energy_ev": [[20.0, 40.0], [30.0], None], "ms2_mzs": [np.array([105.0335, 77.0386])] * 3,
        "ms2_normalized_intensities": [np.array([1.0, 0.5])] * 3, "instrument_type": ["timsTOF"] * 3,
        "collision_energy_orig": ["20,40", "30", None], "collision_energy_orig_units": ["eV", "eV", None]})
    items = main._simulator_items(peaks, {"m_0": [BENZOIC, SALICYLALDEHYDE], "m_1": [ETHANOL, "OCC"]})
    assert [item["mid"] for item in items] == ["m_0", "m_1"]
    assert items[0]["cands"] == [BENZOIC, SALICYLALDEHYDE]
    assert [spectrum["adduct"] for spectrum in items[0]["spectra"]] == ["[M+H]+"]
    first = items[0]["spectra"][0]
    assert first["mz"] == [105.0335, 77.0386] and first["it"] == [1.0, 0.5] and first["prec"] == 123.0441
    assert first["ce_ev"] == [20.0, 40.0] and first["ce_orig"] == "20,40" and first["instrument"] == "timsTOF"
    assert items[1]["spectra"][0]["ce_ev"] is None and items[1]["spectra"][0]["ce_units"] is None
    unread = main._simulator_items(peaks.drop(columns=main.SIMULATOR_COLUMNS), {"m_0": [BENZOIC, SALICYLALDEHYDE]})
    assert unread[0]["spectra"][0]["instrument"] is None and unread[0]["spectra"][0]["mz"] == first["mz"]


def test_simulator_scores_reorder_a_formula_within_its_own_slots(monkeypatch):
    """The isomer both simulators prefer, second of its formula, takes the formula's first slot (z within the formula:
    1.13 - 0.69 against -0.38 + 1.15); the last stays last, and another formula keeps its slot"""
    monkeypatch.setattr(main, "FRAGMENT_RERANK", 0.0)
    scored = [(HYDROXYBENZALDEHYDE, "KEY1", 3.0), (ETHANOL, "KEY2", 2.0), (BENZOIC, "KEY3", 1.0),
              (SALICYLALDEHYDE, "KEY4", 0.5)]
    simulated = [{HYDROXYBENZALDEHYDE: 0.1, BENZOIC: 0.9, SALICYLALDEHYDE: 0.2},
                 {HYDROXYBENZALDEHYDE: 0.1, BENZOIC: 0.9, SALICYLALDEHYDE: 0.2}]
    reranked = main._fragment_reranked(scored, [SPECTRUM], simulated)
    assert [key for _, key in reranked] == ["KEY3", "KEY2", "KEY1", "KEY4"]


def test_without_simulator_scores_the_fragment_rerank_is_unchanged():
    """No scores, or a formula fewer than two of whose members are scored, keeps the fragment re-rank's order"""
    scored = [(HYDROXYBENZALDEHYDE, "KEY1", 3.0), (ETHANOL, "KEY2", 2.0), (BENZOIC, "KEY3", 1.0)]
    alone = main._fragment_reranked(scored, [SPECTRUM])
    assert main._fragment_reranked(scored, [SPECTRUM], None) == alone
    assert main._fragment_reranked(scored, [SPECTRUM], [{BENZOIC: 0.9}, {}]) == alone


def test_the_visible_placeholder_test_is_told_from_the_hidden_one(tmp_path):
    """The commit run reads the visible placeholder test; any other test is the scoring rerun's"""
    assert main._placeholder(ROOT / "data" / "raw")
    test = pd.read_parquet(ROOT / "data" / "raw" / "test.parquet", columns=["molecule_id", "spectrum_id"])
    test.iloc[1:].to_parquet(tmp_path / "test.parquet")
    assert not main._placeholder(tmp_path)
