#!/usr/bin/env python3
import os
import sys

import numpy as np
import pandas as pd
import pytest

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import formula_from_mass as ffm
import formula_from_spectrum as fs
import formula_lists as fl
import formula_scoring as fsc
from main import _formula_mass

LIBRARY_BOUNDS = np.array([152, 232, 15, 33, 1, 3, 6, 2, 1, 1])  # formula_from_mass's bounds, the 99.9% quantile
BOUNDS = np.maximum(LIBRARY_BOUNDS, fs.BOUND_FLOORS)
NOT_GOLDEN = "C6H14O12P2"  # 340 Da: O/C and P/C past the golden ratios, past ODD_MAX_MASS, within the bounds
HEAVY = "C13H14N16O2"  # 426 Da: N past the bounds
PFAS = "C8HF15O2"  # 414 Da: F past the bounds, H/C below the golden ratios'


def _counts(formula):
    counts, _ = ffm._parse(pd.Index([formula]))
    return counts[0]


def _policy(*formulas):
    """A policy whose library holds `formulas`, with no windows or hypotheses of its own."""
    counts = np.array([_counts(formula) for formula in formulas]).reshape(-1, len(ffm.ELEMENTS))
    return fl.policy_of({}, {}, counts, BOUNDS)


def _molecule(formula, errors_ppm=(0.0,), look=0.0, enumeration=0.0, hypotheses=(), neighbours=None):
    """A molecule's spectra weighing `formula` off by errors_ppm, with these windows (Da) and hypothesis centers."""
    masses = _formula_mass(formula) * (1 + np.array(errors_ppm) * 1e-6)
    centers = np.array(hypotheses, float)
    return {"masses": masses, "offsets": np.zeros(len(masses)), "look": np.full(len(masses), look),
            "enumeration": np.full(len(masses), enumeration), "hyp_center": centers,
            "hyp_window": centers * fl.CANDIDATE_PPM * 1e-6,
            "hyp_neighbours": np.full(len(centers), bool(neighbours)), "true": _counts(formula)}


def _reference(molecule, policy):
    return fl.listing(molecule["masses"], molecule["offsets"], molecule["look"], molecule["enumeration"],
                      molecule["hyp_center"], molecule["hyp_window"], molecule["hyp_neighbours"], BOUNDS, policy,
                      molecule["true"])


def _kernel(molecule, policy, capacity=200_000):
    out_counts, out_mass = np.zeros((capacity, 10), np.int16), np.zeros(capacity)
    listed = fsc._list_molecule(molecule["masses"], molecule["offsets"], molecule["look"], molecule["enumeration"],
                                molecule["hyp_center"], molecule["hyp_window"], molecule["hyp_neighbours"], BOUNDS,
                                *fsc._fold_lists(policy, BOUNDS), molecule["true"].astype(np.int64), out_counts,
                                out_mass, np.empty(fsc.LOOKUP_ROOM, np.int64), np.empty(fsc.LOOKUP_ROOM, np.int64))
    return listed, out_counts[:min(listed[0], capacity)], out_mass[:min(listed[0], capacity)]


def _listed(formula, molecule, policy):
    return _reference(molecule, policy)["true"] >= 0


def _rows(counts):
    return counts[np.lexsort(counts.T[::-1])]


@pytest.mark.parametrize("formula, errors_ppm", [("C20H25NO6", [3.0, 3.5, -1.0]), ("C27H30O16", [2.0])])
def test_lists_fs_candidates_golden_formulas_when_the_policy_adds_nothing(formula, errors_ppm):
    """With no library, windows or hypotheses, past ODD_MAX_MASS, the list is fs._candidates' calibrated golden one"""
    molecule = _molecule(formula, errors_ppm)
    group = pd.DataFrame({"mass": molecule["masses"], "offset_group": np.zeros(len(errors_ppm), dtype=int)})
    library = {"bounds": LIBRARY_BOUNDS, "keys": np.zeros(0, np.int64), "offsets": np.zeros(1)}
    candidates = fs._candidates(group, library, int(_counts(formula) @ ffm.KEY_WEIGHTS))
    members = candidates["golden"] & candidates["listed"]["_calibrated"]
    found = _reference(molecule, _policy())
    np.testing.assert_array_equal(_rows(found["counts"]), _rows(candidates["counts"][members]))


def test_lists_a_library_formula_the_golden_rules_reject():
    """A library formula past the golden ratios is listed within the lookup window, and only there"""
    molecule = _molecule(NOT_GOLDEN, [30.0])
    assert not _listed(NOT_GOLDEN, molecule, _policy())
    assert not _listed(NOT_GOLDEN, molecule, _policy(NOT_GOLDEN))  # 30 ppm off, past CANDIDATE_PPM
    assert _listed(NOT_GOLDEN, _molecule(NOT_GOLDEN, [30.0], look=0.02), _policy(NOT_GOLDEN))


def test_lists_a_library_formula_s_neighbours_within_the_enumeration_window():
    """One edit off a library formula, a formula the golden rules reject is listed within the enumeration window"""
    neighbour = "C6H14O13P2"  # NOT_GOLDEN plus an O
    assert not _listed(neighbour, _molecule(neighbour), _policy())
    assert _listed(neighbour, _molecule(neighbour, [5.0]), _policy(NOT_GOLDEN))
    assert not _listed(neighbour, _molecule(neighbour, [40.0]), _policy(NOT_GOLDEN))
    assert _listed(neighbour, _molecule(neighbour, [40.0], enumeration=0.02), _policy(NOT_GOLDEN))


def test_lists_golden_formulas_within_a_wide_enumeration_window():
    """A spectrum 40 ppm off lists its golden formula once its enumeration window reaches it"""
    assert not _listed("C20H25NO6", _molecule("C20H25NO6", [40.0]), _policy())
    assert _listed("C20H25NO6", _molecule("C20H25NO6", [40.0], enumeration=0.02), _policy())


def test_lists_library_formulas_and_neighbours_at_a_hypothesis():
    """A hypothesis' mass lists the library formulas within its window, and their neighbours where marked"""
    mass = _formula_mass(NOT_GOLDEN)
    misread = _molecule(NOT_GOLDEN, [22.0 / mass * 1e6], hypotheses=[mass])  # weighed as if Na had replaced an H
    assert _listed(NOT_GOLDEN, misread, _policy(NOT_GOLDEN))
    assert not _listed(NOT_GOLDEN, _molecule(NOT_GOLDEN, [22.0 / mass * 1e6]), _policy(NOT_GOLDEN))
    neighbour = "C6H14O13P2"
    at = _formula_mass(neighbour)
    assert not _listed(neighbour, _molecule(neighbour, [9e3], hypotheses=[at]), _policy(NOT_GOLDEN))
    assert _listed(neighbour, _molecule(neighbour, [9e3], hypotheses=[at], neighbours=True), _policy(NOT_GOLDEN))


def test_lists_heavy_formulas_past_the_bounds_n_o_and_s():
    """A formula past the bounds' N, heavier than and no neighbour of a library one holding as many, is listed"""
    other = "C16H20N16O2"  # HEAVY plus C3H6, which no edit adds
    assert not _listed(other, _molecule(other), _policy())
    policy = _policy(HEAVY)
    assert policy.heavy_bounds[2] == 16 and _listed(other, _molecule(other), policy)
    assert not _listed("C13H8N16O2", _molecule("C13H8N16O2"), policy)  # lighter than any heavy library formula


def test_lists_halogenated_formulas_a_library_formula_holds_as_many_halogens_of():
    """Perfluorinated formulas with no more F than a library one, heavier than it, are listed from the halogen table"""
    longer = "C12H5F15O2"  # PFAS plus C4H4, which no edit adds
    assert not _listed(longer, _molecule(longer), _policy())
    assert _listed(longer, _molecule(longer), _policy(PFAS))
    assert not _listed("C12HF23O2", _molecule("C12HF23O2"), _policy(PFAS))  # more F than any library formula


def test_lists_light_formulas_past_the_golden_ratios_or_without_carbon():
    """Below ODD_MAX_MASS, formulas within the extended ratios and formulas without carbon are listed"""
    for formula in ("C2H6ClO3P", "HNO3", "H4O7P2"):
        assert _listed(formula, _molecule(formula), _policy()), formula
    assert not _listed(NOT_GOLDEN, _molecule(NOT_GOLDEN), _policy())  # past ODD_MAX_MASS


CASES = [
    ("C20H25NO6", dict(errors_ppm=[3.0, 3.5, -1.0]), ()),
    ("C27H30O16", dict(errors_ppm=[2.0], look=0.05), ("C27H30O15", "C27H30O17", "C26H28O16")),
    (NOT_GOLDEN, dict(errors_ppm=[30.0], look=0.02, enumeration=0.008), (NOT_GOLDEN, "C6H12O12P2")),
    ("C6H14O13P2", dict(errors_ppm=[9e3], neighbours=True), (NOT_GOLDEN,)),
    ("C16H20N16O2", dict(errors_ppm=[1.0]), (HEAVY,)),
    ("C12H5F15O2", dict(errors_ppm=[2.0, -3.0]), (PFAS, "C9H9Cl5O2")),
    ("HNO3", dict(errors_ppm=[1.0]), ()),
    ("C2H6ClO3P", dict(errors_ppm=[4.0], enumeration=0.003), ("C2H6ClO3P",)),
    ("C10H12Br4O2", dict(errors_ppm=[1.0]), ("C6HBr4N3", "C15H12Br4O2")),
    ("C20H25NO6", dict(errors_ppm=[40.0, 3.0], enumeration=0.05), ("C20H27NO6",)),  # probed: wider than PROBE_WIDTH
]


@pytest.mark.parametrize("formula, spectra, library", CASES)
def test_kernel_lists_what_the_reference_lists(formula, spectra, library):
    """formula_scoring's kernel lists formula_lists.listing's formulas, places the true one and ranks it alike"""
    errors = spectra.get("errors_ppm", [0.0])
    hypotheses = [_formula_mass(formula)] if spectra.get("neighbours") else []
    molecule = _molecule(formula, errors, spectra.get("look", 0.0), spectra.get("enumeration", 0.0), hypotheses,
                         spectra.get("neighbours"))
    policy = _policy(*library)
    expected = _reference(molecule, policy)
    (n, place, listed_true, ahead, pooled), counts, masses = _kernel(molecule, policy)
    assert n == len(expected["mass"])
    np.testing.assert_array_equal(_rows(counts), _rows(expected["counts"]))
    assert pooled == expected["pooled"]
    assert listed_true == (expected["true"] >= 0)
    if listed_true:
        assert (counts[place] == molecule["true"]).all() and ahead == expected["ahead"]


@pytest.mark.parametrize("formula, spectra, library", [CASES[1], CASES[2], CASES[3], CASES[4], CASES[5], CASES[-1]])
def test_kernel_past_its_room_still_finds_and_ranks_the_formula(formula, spectra, library):
    """A list longer than the kernel's room stops one past it, with the reference's verdict and rank, whether its
    windows are probed first or the formula is listed by a lookup alone"""
    hypotheses = [_formula_mass(formula)] if spectra.get("neighbours") else []
    molecule = _molecule(formula, spectra.get("errors_ppm", [0.0]), spectra.get("look", 0.0),
                         spectra.get("enumeration", 0.0), hypotheses, spectra.get("neighbours"))
    policy = _policy(*library)
    expected = _reference(molecule, policy)
    room = 30
    assert len(expected["mass"]) > room
    (n, place, listed_true, ahead, _), _, _ = _kernel(molecule, policy, capacity=room)
    assert (n, place, listed_true) == (room + 1, -1, expected["true"] >= 0)
    assert ahead == min(expected["ahead"], fsc.MAX_READ_CANDIDATES)


def test_decimals_read_how_many_places_an_m_z_was_recorded_with():
    """349.0 has none, 349.2 one, 349.24 two, and 349.2373 or more places read as MAX_DECIMALS"""
    found = fl._decimals(np.array([349.0, 349.2, 349.24, 349.237, 349.2373, 349.23734]))
    np.testing.assert_array_equal(found, [0, 1, 2, 3, 3, 3])


def warm_up():
    """Compiles formula_scoring's listing kernel, half a minute of compiling, and the enumeration the reference lists by
    (tests/conftest.py runs this before the first test): the first case runs here, untimed"""
    test_kernel_lists_what_the_reference_lists(*CASES[0])
