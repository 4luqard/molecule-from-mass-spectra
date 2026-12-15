#!/usr/bin/env python3
import pytest
import numpy as np
import pandas as pd
import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from casmi26.pipeline import SEED, _random_molecules

MOLECULES = pd.Series([  # train SMILES, one per InChIKey14, categorical as main reads them
    "OCC1OC(O)C(O)C(O)C1O", "O=C(CO)C(O)C(O)C(O)CO", "OC1C(O)C(O)C(O)C(O)C1O", "OCC1(O)OCC(O)C(O)C1O",
    "OCC1OC(O)(CO)C(O)C1O", "O=CC(O)C(O)C(O)C(O)CO", "OCC1(O)COC(O)(CO)CO1", "O=C1OC(CO)C(O)C(O)C1O",
    "O=C1OC(C(O)CO)C(O)C1O", "CN1CC(=O)N=C1N", "O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12",
    "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12", "Cc1cc(O)c2c(c1)C(=O)c1cc(O)cc(O)c1C2=O",
    "O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12", "O=c1c(-c2ccc(O)cc2)coc2c(O)c(O)ccc12",
    "O=c1c(Oc2ccccc2)coc2cc(O)cc(O)c12", "O=c1cc(-c2ccc(O)c(O)c2)oc2ccc(O)cc12",
    "O=c1c(-c2ccc(O)c(O)c2)coc2cc(O)ccc12", "O=c1c(-c2ccc(O)cc2)coc2cc(O)c(O)cc12",
    "O=c1cc(-c2ccc(O)cc2)oc2c(O)c(O)ccc12", "O=c1cc(-c2ccccc2O)oc2c(O)c(O)ccc12",
    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2ccccc12", "O=c1cc(-c2ccc(O)c(O)c2)oc2cccc(O)c12",
    "O=c1c(O)c(-c2cccc(O)c2)oc2ccc(O)cc12", "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)ccc12",
    "O=c1cc(-c2ccccc2O)oc2cc(O)cc(O)c12", "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)ccc12",
    "O=c1c(O)c(-c2ccc(O)cc2)oc2ccc(O)cc12", "O=C1C(=Cc2ccc(O)c(O)c2)Oc2cc(O)ccc21",
    "O=c1c(O)c(-c2ccccc2)oc2cc(O)cc(O)c12", "O=c1cc(-c2cccc(O)c2O)oc2ccc(O)cc12",
    "O=c1oc(-c2ccc(O)c(O)c2)cc2cccc(O)c12", "O=C1c2cccc(O)c2C(=O)c2c(O)cc(CO)cc21",
    "O=c1cc(-c2cccc(O)c2)oc2cc(O)c(O)cc12", "O=c1cc(-c2ccccc2)oc2c(O)c(O)cc(O)c12",
], dtype="category")


def test_draws_25_distinct_molecules():
    """25 different molecules, all from the pool"""
    guesses = _random_molecules(MOLECULES, np.random.default_rng(SEED))
    assert len(set(guesses)) == 25
    assert set(guesses) <= set(MOLECULES)


def test_same_seed_same_draw():
    """Two generators with the same seed draw the same molecules"""
    first = _random_molecules(MOLECULES, np.random.default_rng(SEED))
    second = _random_molecules(MOLECULES, np.random.default_rng(SEED))
    assert first == second


def test_draws_at_random_not_from_the_top():
    """The draw is not simply the first 25 molecules of the pool"""
    assert _random_molecules(MOLECULES, np.random.default_rng(SEED)) != MOLECULES[:25].tolist()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
