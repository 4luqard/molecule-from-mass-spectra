#!/usr/bin/env python3
import os
import sys

import numpy as np
import pandas as pd

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import formula_from_mass as ffm
from formula_from_spectrum import PROTON, _candidates
from main import _formula_mass

GLUCOSE = "C6H12O6"
BOUNDS = np.array([60, 120, 15, 33, 1, 3, 6, 2, 1, 1])  # formula_from_mass's library bounds at the 99.9% quantile


def _key(formula):
    """formula_from_mass's integer key of a formula"""
    counts, _ = ffm._parse(pd.Index([formula]))
    return int(counts[0] @ ffm.KEY_WEIGHTS)


def _library(formulas=()):
    """A fold library holding `formulas`, with no instrument offset"""
    return {"bounds": BOUNDS.copy(), "keys": np.array(sorted(_key(formula) for formula in formulas)),
            "offsets": np.zeros(1)}


def _molecule(*masses):
    """A molecule's spectra, one per mass, as formula_from_spectrum reads them"""
    return pd.DataFrame({"mass": masses, "offset_group": np.zeros(len(masses), dtype=int)})


def _listed(formula, masses, library=None):
    """Whether the formula is among the candidates the masses' spectra give"""
    return _candidates(_molecule(*masses), library or _library(), _key(formula))["true"] >= 0


def test_lists_a_formula_one_spectrum_weighs_though_their_median_misses():
    """Two spectra 30 ppm heavy put the median off glucose; the third, measured right, still lists it"""
    mass = _formula_mass(GLUCOSE)
    assert _listed(GLUCOSE, [mass * (1 + 30e-6), mass * (1 + 30e-6), mass])


def test_lists_a_formula_one_proton_off_an_adduct_misread():
    """An [M+H]+ ion read as [M]+ weighs glucose plus a proton, and still lists glucose"""
    assert _listed(GLUCOSE, [_formula_mass(GLUCOSE) + PROTON])


def test_lists_formulas_past_the_quantile_bounds():
    """Dibromo and triphosphate formulas exceed the 99.9% bounds and are still listed"""
    for formula in ("C11H11Br2N5O", "C10H16N5O12P3"):
        assert _listed(formula, [_formula_mass(formula)])



def warm_up():
    """Compiles formula_from_mass' enumeration (tests/conftest.py runs this before the first test): the first test runs
    here, untimed"""
    test_lists_a_formula_one_spectrum_weighs_though_their_median_misses()
