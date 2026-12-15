#!/usr/bin/env python3
import pytest
import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from casmi26.pipeline import METRIC_MEMOS, _score

GLUCOSE = "OCC1OC(O)C(O)C(O)C1O"
FRUCTOSE = "O=C(CO)C(O)C(O)C(O)CO"
INOSITOL = "OC1C(O)C(O)C(O)C(O)C1O"
APIGENIN = "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"
GENISTEIN = "O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12"
BAICALEIN = "O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12"
CREATININE = "CN1CC(=O)N=C1N"
PHLOROGLUCINOL = "Oc1cc(O)cc(O)c1"
PHLOROGLUCINOL_KETO = "O=C1CC(=O)CC(=O)C1"  # its keto tautomer, a different standard InChIKey14


def _memos():
    """Empty memos of the metric's RDKit calls, as on a first run"""
    return {name: {} for name in METRIC_MEMOS}


def test_scores_the_first_correct_guess():
    """Glucose guessed second scores 1/2, apigenin guessed first 1 and creatinine missed 0, an MRR of 0.5"""
    guesses = {"m_0014ef": [FRUCTOSE, GLUCOSE], "m_004d06": [APIGENIN, GENISTEIN], "m_005e53": [INOSITOL]}
    answers = {"m_0014ef": GLUCOSE, "m_004d06": APIGENIN, "m_005e53": CREATININE}
    assert _score(guesses, answers, _memos()) == 0.5


def test_averages_over_molecules():
    """Two of five molecules guessed first give an MRR of 2/5, however the molecules are shared out to score"""
    guesses = {
        "m_0014ef": [GLUCOSE],
        "m_004d06": [APIGENIN],
        "m_005e53": [FRUCTOSE],
        "m_006153": [GENISTEIN],
        "m_00b5aa": [INOSITOL],
    }
    answers = {
        "m_0014ef": GLUCOSE,
        "m_004d06": APIGENIN,
        "m_005e53": INOSITOL,
        "m_006153": BAICALEIN,
        "m_00b5aa": CREATININE,
    }
    assert _score(guesses, answers, _memos()) == 0.4


def test_tautomers_match():
    """Phloroglucinol guessed as its keto tautomer counts, as the competition canonicalizes tautomers"""
    assert _score({"m_0014ef": [PHLOROGLUCINOL_KETO]}, {"m_0014ef": PHLOROGLUCINOL}, _memos()) == 1.0


def test_scores_again_from_the_memos():
    """A second scoring, reusing the canonical InChIKey14s the first one memoized, scores the same"""
    guesses = {"m_0014ef": [FRUCTOSE, GLUCOSE], "m_004d06": [APIGENIN, GENISTEIN], "m_005e53": [INOSITOL]}
    answers = {"m_0014ef": GLUCOSE, "m_004d06": APIGENIN, "m_005e53": CREATININE}
    memos = _memos()
    first = _score(guesses, answers, memos)
    assert memos["canonicalize_smiles_to_ik14"][GLUCOSE] == "WQZGKKKJIJFFOK"
    assert _score(guesses, answers, memos) == first == 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
