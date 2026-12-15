#!/usr/bin/env python3
"""scripts/validation/compare_runs.py on synthetic validation records: real changes are proven, chance ones are not."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.validation.compare_runs import (
    ALPHA, NOVEL_SPLIT, TEST_LIKE, TEST_LIKE_SPLIT, Comparison, bootstrap_changes, compare, lb_interval, main, paired, sign_flip_p,
    verdict,
)

SPLITS = {"fold1": 400, "fold2": 400, "fold3": 400, "holdout": 400, TEST_LIKE_SPLIT: 250}  # molecules of each
PER_SPLIT = 400


def _record(seed: int = 0) -> pd.DataFrame:
    """A run's records: the molecules of each of SPLITS, TEST_LIKE's in their split, most of them missed"""
    rng = np.random.default_rng(seed)
    n = sum(SPLITS.values())
    splits = np.repeat(list(SPLITS), list(SPLITS.values()))
    ranks = rng.choice([0, 1, 2, 3, 5, 10, 25], size=n, p=[0.85, 0.07, 0.03, 0.02, 0.01, 0.01, 0.01])
    return pd.DataFrame({
        "split": splits, "molecule": np.arange(n),
        "inchikey14": [f"K{molecule:013d}" for molecule in range(n)],
        "library": np.where(splits == TEST_LIKE_SPLIT, TEST_LIKE, np.where(np.arange(n) % 3, "enveda-180", "gnps")),
        "reciprocal_rank": np.where(ranks > 0, 1 / np.maximum(ranks, 1), 0.0),
    })


def _moved(record: pd.DataFrame, rows, reciprocal_rank) -> pd.DataFrame:
    """The record with the molecules of `rows` given `reciprocal_rank`"""
    moved = record.copy()
    moved.loc[rows, "reciprocal_rank"] = reciprocal_rank
    return moved


def _cv(pairs: pd.DataFrame) -> pd.DataFrame:
    return pairs[pairs["split"].str.startswith("fold")]


def _cv_rows(record: pd.DataFrame, reciprocal_rank: float, count: int) -> pd.Index:
    """The first `count` CV molecules the record ranks at reciprocal_rank"""
    return _split_rows(record, reciprocal_rank, count, "fold")


def _split_rows(record: pd.DataFrame, reciprocal_rank: float, count: int, split: str) -> pd.Index:
    """The first `count` molecules of the splits named `split...` the record ranks at reciprocal_rank"""
    return record.index[(record["reciprocal_rank"] == reciprocal_rank) & record["split"].str.startswith(split)][:count]


def test_identical_runs_show_no_change():
    """Runs that rank every molecule alike change nothing, with certainty"""
    record = _record()
    result = compare(_cv(paired(record, record)), "CV")
    assert (result.up, result.down, result.low, result.high, result.p) == (0, 0, 0.0, 0.0, 1.0)
    assert result.verdict == "NO CHANGE"


def test_a_real_gain_is_proven():
    """40 of 1,200 missed molecules found first is a gain of 40/1,200 that chance does not explain"""
    record = _record()
    result = compare(_cv(paired(record, _moved(record, _cv_rows(record, 0.0, 40), 1.0))), "CV")
    assert result.change == pytest.approx(40 / 1_200)
    assert result.low > 0 and result.p < ALPHA
    assert result.verdict == "IMPROVED"


def test_a_real_loss_is_flagged():
    """40 molecules found first and then missed is a loss chance does not explain"""
    record = _record()
    result = compare(_cv(paired(record, _moved(record, _cv_rows(record, 1.0, 40), 0.0))), "CV")
    assert result.high < 0 and result.p < ALPHA
    assert result.verdict == "WORSE"


def test_gains_cancelled_by_losses_are_not_proven():
    """30 molecules found first and 30 others lost from first change the score by nothing provable"""
    record = _record()
    moved = _moved(_moved(record, _cv_rows(record, 0.0, 30), 1.0), _cv_rows(record, 1.0, 30), 0.0)
    result = compare(_cv(paired(record, moved)), "CV")
    assert (result.up, result.down) == (30, 30)
    assert result.p > 0.5
    assert result.verdict == "NOT PROVEN"


def test_a_few_moved_molecules_are_not_proven():
    """4 molecules found first are too few: their 4 gains have 1 chance in 8 to share one sign, gain or loss"""
    record = _record()
    result = compare(_cv(paired(record, _moved(record, _cv_rows(record, 0.0, 4), 1.0))), "CV")
    assert result.p == pytest.approx(2 / 16)
    assert result.verdict == "NOT PROVEN"


def test_the_best_of_several_tries_must_clear_a_stricter_bar():
    """6 equal gains prove a gain when they were the one try (p 1/32), not the best of 5 tries (bar 0.05/5)"""
    record = _record()
    pairs = _cv(paired(record, _moved(record, _cv_rows(record, 0.0, 6), 1.0)))
    once, best_of_five = compare(pairs, "CV"), compare(pairs, "CV", alpha=ALPHA / 5)
    assert once.p == best_of_five.p == pytest.approx(2 / 64)
    assert (once.verdict, best_of_five.verdict) == ("IMPROVED", "NOT PROVEN")
    assert best_of_five.low <= once.low and best_of_five.high >= once.high


def test_sign_flips_are_enumerated_when_few_molecules_moved():
    """Of the 8 sign flips of changes 0.5, 0.5 and -0.25, 4 sum at least 0.75 away from 0"""
    assert sign_flip_p(np.array([0.5, 0.0, 0.5, 0.0, -0.25]), np.random.default_rng(0)) == 0.5


def test_sign_flips_are_drawn_when_many_molecules_moved():
    """30 equal gains are as far from 0 as only 2 of 2^30 flips, so p is as small as the drawn flips can show"""
    p = sign_flip_p(np.ones(30), np.random.default_rng(0), flips=1_000)
    assert p == pytest.approx(1 / 1_001)
    assert sign_flip_p(np.r_[np.ones(15), -np.ones(15)], np.random.default_rng(0), flips=1_000) == 1.0


def test_bootstrap_keeps_every_split_whole():
    """Resampling within splits keeps each split's size, so a change all of fold1 shares never varies"""
    changes = np.r_[np.ones(PER_SPLIT), np.zeros(2 * PER_SPLIT)]
    strata = np.repeat(["fold1", "fold2", "fold3"], PER_SPLIT)
    np.testing.assert_allclose(bootstrap_changes(changes, strata, np.random.default_rng(0), resamples=500), 1 / 3)


def test_chance_is_rarely_called_an_improvement():
    """Of 100 pairs of versions ranking 20 molecules apart, which version is which a coin toss, few are improved"""
    record = _record()
    rng = np.random.default_rng(1)
    improved = 0
    for _ in range(100):
        rows = rng.choice(np.flatnonzero(record["split"].str.startswith("fold")), 20, replace=False)
        other = rng.choice([0.0, 1.0, 1 / 2, 1 / 3, 1 / 5, 1 / 10, 1 / 25], 20)
        swapped = rng.random(20) < 0.5
        baseline, candidate = _moved(record, rows[swapped], other[swapped]), _moved(record, rows[~swapped],
                                                                                    other[~swapped])
        result = compare(_cv(paired(baseline, candidate)), "CV", resamples=1_000, flips=1_000)
        improved += result.verdict == "IMPROVED"
    assert improved <= 8  # a two-sided 5% test calls ~2.5% of chance changes improved


def test_runs_of_other_molecules_are_refused():
    """Runs that scored other molecules, as other splits do, cannot be compared"""
    record = _record()
    with pytest.raises(ValueError, match="scored other molecules"):
        paired(record, record.drop(index=[0, 1]))


def test_runs_with_other_answers_are_refused():
    """Runs whose same molecule has another answer, as other train sources give, cannot be compared"""
    record = _record()
    other = record.copy()
    other.loc[5, "inchikey14"] = "ZZZZZZZZZZZZZZ"
    with pytest.raises(ValueError, match="other answers"):
        paired(record, other)


def test_the_test_like_split_heads_the_verdict(tmp_path):
    """A gain only on CV molecules is real overall but no gain where the test set's molecules are like"""
    from scripts.validation.compare_runs import report
    record = _record()
    cv_only = _moved(record, _cv_rows(record, 0.0, 40), 1.0)
    text = report(_save(tmp_path / "baseline", record), _save(tmp_path / "cv-only", cv_only))
    assert f"Verdict: NO CHANGE on the 250 molecules of {TEST_LIKE}" in text
    assert "Overall: IMPROVED. The CV changes +0.0333" in text
    assert f"no molecule of {TEST_LIKE} moved" in text
    test_like = _moved(record, _split_rows(record, 0.0, 30, TEST_LIKE_SPLIT), 1.0)
    text = report(tmp_path / "baseline", _save(tmp_path / "test-like", test_like))
    assert f"Verdict: IMPROVED on the 250 molecules of {TEST_LIKE}, the closest to the test set: +0.1200" in text
    assert "Overall: NO CHANGE." in text


def test_lb_range_widens_as_the_leaderboard_shrinks():
    """A leaderboard of a quarter as many molecules spreads a change about twice as far"""
    changes = np.random.default_rng(0).choice([0.0, 0.5, -0.5, 1.0], 1_000)
    (low, high), (small_low, small_high) = lb_interval(changes, 400), lb_interval(changes, 100)
    assert low < changes.mean() < high
    assert 1.7 < (small_high - small_low) / (high - low) < 2.3


def test_lb_range_of_a_few_movers_is_skewed():
    """3 gains of 0.5 among 250 molecules: a leaderboard of 400 shows a gain, though a smaller one than a normal
    approximation's lower bound allows for, and never a loss"""
    changes = np.r_[np.full(3, 0.5), np.zeros(247)]
    low, high = lb_interval(changes, 400)
    assert 0 <= low < changes.mean() < high


def _comparison(verdict_wanted: str, scope: str = "CV") -> Comparison:
    up, down, low, high, p = {"IMPROVED": (10, 0, 0.01, 0.03, 0.001), "WORSE": (0, 10, -0.03, -0.01, 0.001),
                              "NOT PROVEN": (3, 2, -0.01, 0.02, 0.4), "NO CHANGE": (0, 0, 0.0, 0.0, 1.0)}[verdict_wanted]
    return Comparison(scope, 400, 0.1, 0.1 + (low + high) / 2, low, high, p, up, down)


@pytest.mark.parametrize("cv, holdout, expected", [
    ("IMPROVED", "IMPROVED", "IMPROVED"),
    ("IMPROVED", "NOT PROVEN", "IMPROVED"),
    ("IMPROVED", "WORSE", "CONFLICT"),
    ("WORSE", "NOT PROVEN", "WORSE"),
    ("WORSE", "IMPROVED", "CONFLICT"),
    ("NOT PROVEN", "IMPROVED", "NOT PROVEN"),
    ("NO CHANGE", "NO CHANGE", "NO CHANGE"),
])
def test_the_cv_decides_and_the_holdout_can_only_object(cv, holdout, expected):
    """A version is what the CV proves unless the holdout proves the opposite"""
    assert verdict(_comparison(cv), _comparison(holdout, "holdout")) == expected


@pytest.mark.parametrize("baseline, candidate, expected", [
    ({"settings": {"main.DENOVO": False}, "commit": "abc", "code": "1"},
     {"settings": {"main.DENOVO": True, "denovo.GUESSES": 1}, "commit": "abc", "code": "2"},
     ["main.DENOVO False -> True"]),
    ({"settings": {}, "commit": "abc", "code": "1"}, {"settings": {}, "commit": "def", "code": "2"},
     ["code abc -> def"]),
    ({"settings": {}, "commit": "abc-dirty", "code": "1"}, {"settings": {}, "commit": "abc-dirty", "code": "2"},
     ["code abc-dirty -> abc-dirty"]),
    ({"settings": {}, "code": "1"}, {"settings": {}, "code": "1"}, []),
])
def test_changes_name_what_differs(baseline, candidate, expected):
    """Settings both runs read and differ are named, and code unless both ran one clean commit"""
    from scripts.validation.compare_runs import _changes
    assert _changes(baseline, candidate) == expected


def test_de_novo_gains_show_on_the_test_like_molecules_withheld(tmp_path):
    """TEST_LIKE's molecules again, every spectrum of theirs out of train: only de novo guesses can move them"""
    from scripts.validation.compare_runs import report
    record = _record()
    withheld = record[record["split"] == TEST_LIKE_SPLIT].assign(split=NOVEL_SPLIT, reciprocal_rank=0.0)
    record = pd.concat([record, withheld], ignore_index=True)
    text = report(_save(tmp_path / "baseline", record), _save(tmp_path / "same", record))
    assert "De novo: NO CHANGE on the same 250 molecules" in text
    denovo = _moved(record, _split_rows(record, 0.0, 30, NOVEL_SPLIT), 1.0)
    text = report(tmp_path / "baseline", _save(tmp_path / "denovo", denovo))
    assert f"Verdict: NO CHANGE on the 250 molecules of {TEST_LIKE}" in text
    assert "De novo: IMPROVED on the same 250 molecules with no spectrum of theirs in train: +0.1200" in text
    assert "Overall: NO CHANGE." in text


def _save(directory: Path, record: pd.DataFrame) -> Path:
    directory.mkdir()
    record.to_parquet(directory / "molecules.parquet", index=False)
    (directory / "run.json").write_text(json.dumps({"settings": {"main.DENOVO": True}}))
    return directory


def test_a_holdout_only_run_is_decided_by_its_holdout(tmp_path):
    """A frozen fitted ranker's runs score only the holdout, which then decides"""
    from scripts.validation.compare_runs import report
    record = _record()
    holdout = record[record["split"] == "holdout"].reset_index(drop=True)
    moved = _moved(holdout, holdout.index[holdout["reciprocal_rank"] == 0.0][:30], 1.0)
    text = report(_save(tmp_path / "baseline", holdout), _save(tmp_path / "candidate", moved))
    assert "Verdict: IMPROVED. The holdout changes +0.0750" in text
    assert "\nCV " not in text


def test_main_reports_the_verdict_and_saves_it(tmp_path, capsys):
    """The command prints the verdict and saves its report in the candidate's run directory"""
    record = _record()
    moved = _moved(record, _split_rows(record, 0.0, 30, TEST_LIKE_SPLIT), 1.0)
    baseline, candidate = _save(tmp_path / "baseline", record), _save(tmp_path / "candidate", moved)
    assert main([str(baseline), str(candidate)]) == 0
    output = capsys.readouterr().out
    assert "Verdict: IMPROVED" in output
    assert (candidate / "vs-baseline.txt").read_text() == output


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
