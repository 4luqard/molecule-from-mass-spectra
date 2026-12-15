"""CHAIN_RERANK: the fragmentation-chain consistency term beside the simulators in _fragment_reranked
(docs/isomer-spectral-veto.md; scripts/studies/isomer_chain_filter.py's study)."""
import numpy as np
import pytest

from casmi26 import pipeline as main

DIOL = "OCCCC(O)C"  # C5H12O2, pentane-1,4-diol: two O-H, so two waters in a row
METHOXY = "COCC(O)CC"  # C5H12O2, 1-methoxybutan-2-ol: one O-H
PROTON = 1.00727646677
WATER = 18.0105646863


@pytest.fixture(autouse=True)
def chain_only(monkeypatch):
    """The re-rank's other terms off, so that only the chain term can move a member"""
    monkeypatch.setattr(main, "FRAGMENT_RERANK", 0.0)
    monkeypatch.setattr(main, "ISOMER_VETOES", False)
    monkeypatch.setattr(main, "CHAIN_RERANK", 0.25)
    monkeypatch.setattr(main, "ISOMER_VETO_ADDUCTS", False)
    monkeypatch.setattr(main, "SPECTRAL_VETO", False)
    monkeypatch.setattr(main, "SPECTRAL_LL_RERANK", 0.0)


def two_waters() -> list:
    precursor = main._exact_mass(DIOL) + PROTON
    mzs = np.array([precursor - 2 * WATER, precursor - WATER])
    return [(mzs, np.array([0.5, 1.0]), "[M+H]+", "positive")]


def reranked(smiles: list[str], spectra: list) -> list[str]:
    scored = [(s, f"KEY{i}", 1.0 - 0.1 * i) for i, s in enumerate(smiles)]
    return [s for s, _ in main._fragment_reranked(scored, spectra)]


def test_the_second_water_needs_a_second_hydroxyl():
    scores = main._chain_scores([DIOL, METHOXY], "C5H12O2", two_waters())
    assert scores.tolist() == [0.0, 2.0]  # the methoxy alcohol misses the depth-2 node


def test_a_strong_term_puts_the_consistent_member_first(monkeypatch):
    monkeypatch.setattr(main, "CHAIN_RERANK", 2.0)
    assert reranked([METHOXY, DIOL], two_waters()) == [DIOL, METHOXY]


def test_at_its_weight_the_term_does_not_overturn_a_two_member_fused_order():
    assert reranked([METHOXY, DIOL], two_waters()) == [METHOXY, DIOL]


def test_off_the_term_changes_nothing(monkeypatch):
    monkeypatch.setattr(main, "CHAIN_RERANK", 0)
    assert reranked([METHOXY, DIOL], two_waters()) == [METHOXY, DIOL]


def test_an_ammonium_adducts_protonated_peak_demands_no_amine():
    mass = main._exact_mass(DIOL)
    ammonium = main._adduct_mz("[M+NH4]+", mass)
    spectra = [(np.array([mass + PROTON - WATER, mass + PROTON]), np.array([0.8, 1.0]), "[M+NH4]+", "positive")]
    assert main._chain_scores([DIOL, METHOXY], "C5H12O2", spectra).tolist() == [0.0, 0.0]
    assert np.isfinite(ammonium)


def test_no_loss_between_peaks_reads_nothing():
    spectra = [(np.array([57.07, 71.05]), np.array([1.0, 0.4]), "[M+H]+", "positive")]
    assert main._chain_scores([DIOL, METHOXY], "C5H12O2", spectra) is None
