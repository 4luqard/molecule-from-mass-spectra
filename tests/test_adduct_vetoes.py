"""ISOMER_VETO_ADDUCTS (A5) and NEIGHBOUR_YIELDS (U1): the adduct-pattern veto and the test-neighbour rule
(docs/isomer-spectral-veto.md)."""
import numpy as np
import pytest

from casmi26 import pipeline as main

ACID = "CCCCC(=O)O"  # C5H10O2, pentanoic acid: a strong acid's O-H
ESTER = "CCCC(=O)OC"  # C5H10O2, methyl butanoate: none
SPECTRA = [(np.array([57.07, 85.06]), np.array([1.0, 0.4]), "[M+H]+", "positive")]


@pytest.fixture(autouse=True)
def vetoes_only(monkeypatch):
    """The re-rank's other terms off, so that only the vetoes can move a member"""
    monkeypatch.setattr(main, "FRAGMENT_RERANK", 0.0)
    monkeypatch.setattr(main, "ISOMER_VETOES", False)
    monkeypatch.setattr(main, "ISOMER_VETO_ADDUCTS", True)
    monkeypatch.setattr(main, "CHAIN_RERANK", 0.0)
    monkeypatch.setattr(main, "SPECTRAL_VETO", False)
    monkeypatch.setattr(main, "SPECTRAL_LL_RERANK", 0.0)


def reranked(smiles: list[str], adducts: set[str] | None, margins: dict | None = None) -> list[str]:
    scored = [(s, f"KEY{i}", 1.0 - 0.1 * i) for i, s in enumerate(smiles)]
    return [s for s, _ in main._fragment_reranked(scored, SPECTRA, None, None, adducts, margins)]


def test_a_formate_adduct_without_deprotonation_moves_the_acid_down():
    assert reranked([ACID, ESTER], {"[M+H]+", "[M+CH2O2-H]-"}) == [ESTER, ACID]


def test_a_chloride_adduct_without_deprotonation_moves_the_acid_down():
    assert reranked([ACID, ESTER], {"[M+Cl]-"}) == [ESTER, ACID]


def test_a_deprotonated_spectrum_keeps_the_order():
    assert reranked([ACID, ESTER], {"[M+CH2O2-H]-", "[M-H]-"}) == [ACID, ESTER]


def test_no_anion_adduct_keeps_the_order():
    assert reranked([ACID, ESTER], {"[M+H]+", "[M+Na]+"}) == [ACID, ESTER]
    assert reranked([ACID, ESTER], None) == [ACID, ESTER]


def test_off_the_adduct_veto_changes_nothing(monkeypatch):
    monkeypatch.setattr(main, "ISOMER_VETO_ADDUCTS", False)
    assert reranked([ACID, ESTER], {"[M+CH2O2-H]-"}) == [ACID, ESTER]


def test_the_rerank_records_each_formulas_lead_and_margin():
    margins = {}
    reranked([ACID, ESTER], {"[M+H]+"}, margins)
    key, margin = margins["C5H10O2"]
    assert key == "KEY0" and margin > 0


def test_the_less_confident_neighbour_yields_the_shared_lead():
    documented = {"a": [(ACID, "K1"), (ESTER, "K2")], "b": [(ACID, "K1"), (ESTER, "K2")]}
    margins = {"a": {"C5H10O2": ("K1", 2.0)}, "b": {"C5H10O2": ("K1", 0.5)}}
    out = main._neighbours_yielded(documented, margins)
    assert out["a"] == [(ACID, "K1"), (ESTER, "K2")]
    assert out["b"] == [(ESTER, "K2"), (ACID, "K1")]


def test_different_leads_yield_nothing():
    documented = {"a": [(ACID, "K1"), (ESTER, "K2")], "b": [(ESTER, "K2"), (ACID, "K1")]}
    margins = {"a": {"C5H10O2": ("K1", 2.0)}, "b": {"C5H10O2": ("K2", 0.5)}}
    assert main._neighbours_yielded(documented, margins) == documented
