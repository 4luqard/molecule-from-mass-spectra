#!/usr/bin/env python3
import pytest
import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from casmi26.pipeline import _submission


def test_matches_the_competition_example():
    """The example rows from the competition's submission file description"""
    guesses = {
        "m_0014ef": ["CC1=CC(=O)C=CC1=O", "OC(=O)c1ccccc1O", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"],
        "m_004d06": ["NCCc1ccc(O)cc1", "CC(=O)Nc1ccc(O)cc1", "OCC(O)CO"],
    }
    assert _submission(guesses).to_csv(index=False) == (
        "molecule_id,smiles\n"
        "m_0014ef,CC1=CC(=O)C=CC1=O;OC(=O)c1ccccc1O;CN1C=NC2=C1C(=O)N(C)C(=O)N2C\n"
        "m_004d06,NCCc1ccc(O)cc1;CC(=O)Nc1ccc(O)cc1;OCC(O)CO\n"
    )


def test_single_guess():
    """A molecule with a single guess has no semicolon"""
    assert _submission({"m_005e53": ["CCO"]}).to_csv(index=False) == "molecule_id,smiles\nm_005e53,CCO\n"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
