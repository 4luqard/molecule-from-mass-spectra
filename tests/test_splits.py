#!/usr/bin/env python3
import pytest
import numpy as np
import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from casmi26.pipeline import SEED, TEST_LIKE, VALIDATION_MOLECULES, _splits, _test_like

SOURCES = np.repeat(np.arange(2_000), 3)  # sources of train spectra in train order, 2,000 of 3 spectra each


def test_holdout_size():
    """The holdout takes VALIDATION_MOLECULES sources"""
    holdout, _ = _splits(SOURCES, np.random.default_rng(SEED))
    assert len(holdout) == VALIDATION_MOLECULES


def test_each_source_in_exactly_one_split():
    """Every source lands in the holdout or one fold, never in two"""
    holdout, folds = _splits(SOURCES, np.random.default_rng(SEED))
    assert sorted(np.concatenate([holdout, *folds])) == list(range(2_000))


def test_three_folds_by_default():
    """The CV has 3 folds unless told otherwise"""
    _, folds = _splits(SOURCES, np.random.default_rng(SEED))
    assert len(folds) == 3


def test_fold_count_is_adjustable():
    """Asking for 5 folds gives 5"""
    _, folds = _splits(SOURCES, np.random.default_rng(SEED), n_folds=5)
    assert len(folds) == 5


def test_same_seed_same_splits():
    """Two generators with the same seed split alike"""
    first_holdout, first_folds = _splits(SOURCES, np.random.default_rng(SEED))
    second_holdout, second_folds = _splits(SOURCES, np.random.default_rng(SEED))
    assert first_holdout.tolist() == second_holdout.tolist()
    assert [fold.tolist() for fold in first_folds] == [fold.tolist() for fold in second_folds]


def test_holds_out_at_random_not_the_first_sources():
    """The holdout is drawn at random, not the first sources in train order, which all come from one library"""
    holdout, _ = _splits(SOURCES, np.random.default_rng(SEED))
    assert sorted(holdout) != list(range(VALIDATION_MOLECULES))


def test_sources_kept_apart_leave_the_others_where_they_were():
    """Sources kept apart are in no split, and every other source stays where the split without them puts it"""
    apart = np.arange(0, 2_000, 7)
    holdout, folds = _splits(SOURCES, np.random.default_rng(SEED))
    kept_holdout, kept_folds = _splits(SOURCES, np.random.default_rng(SEED), apart=apart)
    assert kept_holdout.tolist() == holdout[~np.isin(holdout, apart)].tolist()
    assert [fold.tolist() for fold in kept_folds] == [fold[~np.isin(fold, apart)].tolist() for fold in folds]


def test_test_like_sources_hold_a_spectrum_of_the_test_like_library():
    """A source is test-like when any of its spectra comes from TEST_LIKE"""
    sources = np.array([0, 0, 1, 2, 2, 3])
    libraries = np.array(["gnps", TEST_LIKE, "riken", "riken", "riken", TEST_LIKE])
    assert _test_like(sources, libraries).tolist() == [0, 3]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
