#!/usr/bin/env python3
import os
import sys

import numpy as np
import pytest

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import formula_from_mass as ffm
import formula_from_spectrum as fs
from main import _formula_mass

LIBRARY_BOUNDS = np.array([152, 232, 15, 33, 1, 3, 6, 2, 1, 1])  # formula_from_mass's bounds, the 99.9% quantile
FLOORED_BOUNDS = np.maximum(LIBRARY_BOUNDS, fs.BOUND_FLOORS)  # formula_from_spectrum's candidate bounds
LIGHT_BOUNDS = np.array([200, 300, 2, 3, 0, 0, 0, 0, 0, 0])  # few heteroatoms, so carbon and hydrogen carry the mass


def _looped(low, high, bounds):
    """Formulas within [low, high] Da and their golden flags, as _enumerate's nested loop lists them, in its order"""
    capacity = 1 << 10
    while True:
        out, golden = np.empty((capacity, len(ffm.ELEMENTS)), np.int16), np.empty(capacity, np.bool_)
        written = ffm._enumerate(low, high, bounds, ffm.ELEMENT_MASSES, ffm.RATIO_LOW, ffm.RATIO_HIGH, out, golden,
                                 0, True)
        if written >= 0:
            return out[:written], golden[:written]
        capacity *= 4


def _window(mass, ppm):
    """The window `ppm` around `mass`, as formula_from_mass._windows makes it"""
    return mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)


@pytest.mark.parametrize("mass, ppm, bounds", [
    (180.0634, 10, LIBRARY_BOUNDS),  # glucose
    (237.0305, 15, FLOORED_BOUNDS),  # C10H8ClN3O2, the "Peak by Peak" molecule
    (_formula_mass("C11H11Br2N5O"), 15, FLOORED_BOUNDS),  # past the 99.9% bounds
    (_formula_mass("C10H16N5O12P3"), 15, FLOORED_BOUNDS),
    (431.2, 15, FLOORED_BOUNDS),
    (612.4, 15, FLOORED_BOUNDS),
    (944.6, 15, FLOORED_BOUNDS),
    (1_850.3, 15, LIGHT_BOUNDS),  # above every heteroatom combination's mass
    (0.5, 15, FLOORED_BOUNDS),  # lighter than any formula
])
def test_lists_the_nested_loops_formulas_in_its_order(mass, ppm, bounds):
    """The heteroatom table lists the formulas the nested loop does, row for row, with the same golden flags"""
    counts, golden = ffm._formulas(*_window(mass, ppm), bounds)
    expected_counts, expected_golden = _looped(*_window(mass, ppm), bounds)
    assert counts.dtype == expected_counts.dtype and golden.dtype == expected_golden.dtype
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_array_equal(golden, expected_golden)


def test_lists_formulas_without_the_nested_loop(monkeypatch):
    """Candidate formulas come from the heteroatom table, not the loop whose cost grows with every heteroatom bound"""
    expected_counts, expected_golden = _looped(*_window(612.4, 15), FLOORED_BOUNDS)

    def loop(*args):
        raise AssertionError("_formulas ran the nested loop")

    monkeypatch.setattr(ffm, "_enumerate", loop)
    counts, golden = ffm._formulas(*_window(612.4, 15), FLOORED_BOUNDS)
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_array_equal(golden, expected_golden)


def test_refuses_heteroatom_bounds_the_table_cannot_count():
    """A heteroatom bound past the table's 8-bit counts is refused rather than wrapped around"""
    with pytest.raises(ValueError):
        ffm._formulas(100.0, 100.001, np.array([10, 20, 128, 0, 0, 0, 0, 0, 0, 0]))


def test_lists_a_window_s_formulas_at_their_exact_mass():
    """Each sampled formula within the bounds is found in a micro-dalton window at its own mass"""
    rng = np.random.default_rng(13)
    checked = 0
    while checked < 50:
        formula = np.array([rng.integers(1, 40), 0, *(rng.integers(0, bound + 1) for bound in FLOORED_BOUNDS[2:])])
        most = ffm._twice_rdbe(formula)  # an H count of the same parity leaves a whole RDBE
        if most < 0:
            continue
        formula[1] = most % 2 + 2 * rng.integers(0, most // 2 + 1)
        checked += 1
        mass = float(formula @ ffm.ELEMENT_MASSES)
        counts, _ = ffm._formulas(mass - 1e-6, mass + 1e-6, FLOORED_BOUNDS)
        assert (counts == formula).all(axis=1).any(), ffm._hill(formula)


def test_near_matches_every_center_s_window():
    """A mass is near when it lies within CANDIDATE_PPM of some center, as the pairwise matrix of distances says"""
    rng = np.random.default_rng(7)
    centers = np.sort(rng.uniform(100, 1_000, 40))
    masses = np.concatenate([rng.uniform(100, 1_000, 5_000),
                             centers * (1 + rng.choice([-1, 1], 40) * fs.CANDIDATE_PPM * 1e-6)])
    expected = (np.abs(masses[:, None] - centers[None, :]) <= centers[None, :] * fs.CANDIDATE_PPM * 1e-6).any(axis=1)
    np.testing.assert_array_equal(fs._near(masses, centers), expected)


def warm_up():
    """Compiles formula_from_mass' enumerations, by its heteroatom table and by the nested loop (tests/conftest.py runs
    this before the first test): glucose's window runs here, untimed"""
    test_lists_the_nested_loops_formulas_in_its_order(180.0634, 10, LIBRARY_BOUNDS)
