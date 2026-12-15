#!/usr/bin/env python3
"""MASS_BAND: a guess whose mass error lies outside the molecule's instrument band moves below the guesses inside."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from casmi26 import pipeline as main

ETHANOL, METHOXYMETHANE, PROPANOL = "CCO", "COC", "CCCO"  # 46.04186, the same, 60.05751


def _peaks(mzs, instrument="timsTOF"):
    return pd.DataFrame({"molecule_id": ["m"] * len(mzs), "adduct": ["[M+H]+"] * len(mzs), "precursor_mz": mzs,
                         "instrument_type": [instrument] * len(mzs)})


def test_a_guess_outside_the_band_moves_below_those_inside_and_order_is_kept_otherwise(monkeypatch):
    monkeypatch.setattr(main, "MASS_BAND", {"timsTOF": [-5.0, 1.0]})
    proton = 46.04186 + 1.007276  # an [M+H]+ of ethanol read 2 ppm high, as timsTOF reads: its error is -2 ppm
    found = [(PROPANOL, "P"), (ETHANOL, "E"), (METHOXYMETHANE, "M")]
    moved = main._mass_banded({"m": found}, _peaks([proton + 46.04186 * 2e-6]))
    assert moved["m"] == [(ETHANOL, "E"), (METHOXYMETHANE, "M"), (PROPANOL, "P")]


def test_a_molecule_of_another_instrument_or_without_one_keeps_its_order(monkeypatch):
    monkeypatch.setattr(main, "MASS_BAND", {"timsTOF": [-5.0, 1.0]})
    found = [(PROPANOL, "P"), (ETHANOL, "E")]
    assert main._mass_banded({"m": found}, _peaks([47.04914], "Orbitrap"))["m"] == found
    assert main._mass_banded({"m": found}, _peaks([47.04914]).drop(columns="instrument_type"))["m"] == found


def test_the_measured_mass_is_the_median_of_the_molecule_s_spectra(monkeypatch):
    monkeypatch.setattr(main, "MASS_BAND", {"timsTOF": [-5.0, 1.0]})
    exact = 46.04186 + 1.007276
    found = [(PROPANOL, "P"), (ETHANOL, "E")]
    moved = main._mass_banded({"m": found}, _peaks([exact, exact - 1e-5, 61.06479]))  # one stray spectrum
    assert moved["m"] == [(ETHANOL, "E"), (PROPANOL, "P")]
