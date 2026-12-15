"""ISOMER_VETOES: two first-principles rules demote a formula's members a spectrum rules out (docs/isomer-first-principles.md,
section 11) inside _fragment_reranked, the fused order otherwise kept."""
import numpy as np
import pytest

from casmi26 import pipeline as main

NON_METHOXY = "Cc1ccc(-c2oc3cc(O)cc(O)c3c(=O)c2O)cc1"  # C16H12O5, a 4'-methyl flavonol: no aryl methoxy
ACACETIN = "COc1ccc(-c2cc(=O)c3c(O)cc(O)cc3o2)cc1"  # C16H12O5, 4'-methoxy flavone
ASTRAGALIN = "OCC1OC(Oc2c(-c3ccc(O)cc3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O"  # kaempferol 3-O-glucoside
POPULNIN = "OCC1OC(Oc2cc(O)c3c(=O)c(O)c(-c4ccc(O)cc4)oc3c2)C(O)C(O)C1O"  # kaempferol 7-O-glucoside
KAEMPFEROL = 286.0477380  # Da, C15H10O6
PROTON = 1.00727646677
HYDROGEN = 1.00782503207


@pytest.fixture(autouse=True)
def fused_order_only(monkeypatch):
    """The re-rank's own terms off, so that only the vetoes can move a member: the fused order is the input's"""
    monkeypatch.setattr(main, "FRAGMENT_RERANK", 0.0)
    monkeypatch.setattr(main, "ISOMER_VETOES", True)


def spectrum(peaks: dict[float, float], adduct: str, mode: str) -> tuple:
    mzs = np.array(sorted(peaks))
    return mzs, np.array([peaks[mz] for mz in mzs]), adduct, mode


def reranked(smiles: list[str], spectra: list) -> list[str]:
    scored = [(s, f"KEY{i}", 1.0 - 0.1 * i) for i, s in enumerate(smiles)]
    return [s for s, _ in main._fragment_reranked(scored, spectra)]


def test_a_strong_methyl_radical_loss_puts_the_aryl_methoxy_first():
    precursor = 284.0684734 + PROTON  # [M+H]+ of C16H12O5
    spectra = [spectrum({precursor - 15.02347509: 1.0, 153.0182: 0.3, precursor: 0.4}, "[M+H]+", "positive")]
    assert reranked([NON_METHOXY, ACACETIN], spectra) == [ACACETIN, NON_METHOXY]


def test_a_strong_radical_aglycone_puts_the_3_o_glycoside_first():
    spectra = [spectrum({KAEMPFEROL - PROTON: 0.6, KAEMPFEROL - PROTON - HYDROGEN: 1.0}, "[M-H]-", "negative")]
    assert reranked([POPULNIN, ASTRAGALIN], spectra) == [ASTRAGALIN, POPULNIN]


def test_a_weak_radical_aglycone_puts_the_7_o_glycoside_first():
    spectra = [spectrum({KAEMPFEROL - PROTON: 1.0, KAEMPFEROL - PROTON - HYDROGEN: 0.1}, "[M-H]-", "negative")]
    assert reranked([ASTRAGALIN, POPULNIN], spectra) == [POPULNIN, ASTRAGALIN]


def test_where_no_rule_fires_the_order_is_kept():
    spectra = [spectrum({153.0182: 1.0, 121.0284: 0.5}, "[M+H]+", "positive"),
               spectrum({KAEMPFEROL - PROTON: 0.02}, "[M-H]-", "negative")]
    assert reranked([NON_METHOXY, ACACETIN], spectra[:1]) == [NON_METHOXY, ACACETIN]
    assert reranked([POPULNIN, ASTRAGALIN], spectra) == [POPULNIN, ASTRAGALIN]


def test_off_the_vetoes_change_nothing(monkeypatch):
    monkeypatch.setattr(main, "ISOMER_VETOES", False)
    precursor = 284.0684734 + PROTON
    spectra = [spectrum({precursor - 15.02347509: 1.0}, "[M+H]+", "positive")]
    assert reranked([NON_METHOXY, ACACETIN], spectra) == [NON_METHOXY, ACACETIN]
