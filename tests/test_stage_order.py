#!/usr/bin/env python3
"""main._legacy_guesses ranks the pool list, whose fragment scores stop at FPNET_FRAGMENT_UNTIL seconds from the
start, before it reads the PubChem documented list, which has no guard and took 45-315 s on Kaggle's machines, so that a
slow scoring machine still gives every molecule's pool list its fragment scores; the PubChem tier, cut at
PUBCHEM_FPNET_UNTIL, still comes last."""
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from casmi26 import pipeline as main  # noqa: E402

EXTERNAL = ROOT / "data" / "external"
GENISTEIN = ("O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12", "TZBJGXHYKVUXJN", "C15H10O5")  # apigenin's isomer, in the library
GENISTEIN_SPECTRUM = {153.0182: 0.35, 215.0703: 1.0, 271.0601: 0.6}
APIGENIN_SPECTRUM = {119.0491: 0.45, 153.0182: 1.0, 271.0601: 0.3}  # [M+H]+ at m/z 271.0601
STAGES = {"pool": "_fingerprinted", "documented": "_documented", "tier": "_pubchem_fingerprinted"}


def _peaks(spectra: list[dict]) -> pa.Table:
    return pa.table({"ms2_mzs": [list(spectrum) for spectrum in spectra],
                     "ms2_normalized_intensities": [list(spectrum.values()) for spectrum in spectra]})


def test_the_pool_list_is_ranked_before_the_documented_list_and_the_tier_after(monkeypatch):
    """The stages run in the order pool list, PubChem documented list, PubChem tier"""
    models = EXTERNAL / "casmi26-fold-safe-fpnet"
    if not all((models / name).is_file() for name in main.FPNET_CHECKPOINTS):
        pytest.skip(f"FPNet's checkpoints are not in {models}")
    monkeypatch.setattr(main, "PUBCHEM", True)
    monkeypatch.setattr(main, "FPNET", True)
    monkeypatch.setattr(main, "SIMULATORS", ())  # their runners install a Python 3.12 RDKit: Kaggle's notebooks only
    order = []
    for stage, name in STAGES.items():  # each stage's own function, noting when it is called
        function = getattr(main, name)
        monkeypatch.setattr(main, name, lambda *args, _stage=stage, _function=function, **kwargs: (
            order.append(_stage), _function(*args, **kwargs))[1])
    train = pd.DataFrame([(*GENISTEIN, "[M+H]+", 271.0601)],
                         columns=["normalized_smiles", "inchikey14", "molecular_formula", "adduct", "precursor_mz"]
                         ).astype(dict.fromkeys(main.CATEGORICAL_COLUMNS, "category"))
    spectra = pd.DataFrame({"molecule_id": ["m_0"], "adduct": ["[M+H]+"], "precursor_mz": [271.0601]})
    peaks = spectra.assign(ionization_mode="positive", collision_energy_ev=[[30.0]],
                           ms2_mzs=[np.array(list(APIGENIN_SPECTRUM))],
                           ms2_normalized_intensities=[np.array(list(APIGENIN_SPECTRUM.values()))])
    guesses = main._legacy_guesses(train, train.iloc[[0]], spectra, main._vectors(_peaks([APIGENIN_SPECTRUM])),
                                   partial(main._row_vectors, [_peaks([GENISTEIN_SPECTRUM])]), peaks=peaks)
    assert order == ["pool", "documented", "tier"]
    assert len(guesses["m_0"]) == main.TOP_K


def test_no_stage_is_cut_by_the_clock():
    """Every molecule gets every stage, however slow the machine: a guard that fires makes the scored rerun depend on
    the machine it lands on (the same ranking code scored 0.302 and 0.319), and the competition allows 9 hours"""
    guards = ("ANALOG_MODIFIED_UNTIL", "ANALOG_SEARCH_UNTIL", "FPNET_FRAGMENT_UNTIL", "PUBCHEM_DOCUMENTED_UNTIL",
              "PUBCHEM_FPNET_UNTIL")
    assert {guard: getattr(main, guard) for guard in guards} == dict.fromkeys(guards)
