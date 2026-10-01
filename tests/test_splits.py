#!/usr/bin/env python3
import pytest
import numpy as np
import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from main import SEED, VALIDATION_MOLECULES, _splits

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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
