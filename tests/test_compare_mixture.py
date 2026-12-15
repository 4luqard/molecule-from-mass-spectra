#!/usr/bin/env python3
"""scripts/validation/compare_mixture.py on synthetic validation records: the leaderboard change the splits' changes predict."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.validation.compare_mixture import WEIGHTS, main, predicted_change

SPLITS = {"fold1": 400, "fold2": 400, "fold3": 400, "holdout": 400, "np": 250, "novel": 250}  # molecules of each


def _run(directory: Path, reciprocal_ranks: np.ndarray) -> Path:
    """A run directory whose records give the molecules of each of SPLITS these reciprocal ranks"""
    splits = np.repeat(list(SPLITS), list(SPLITS.values()))
    directory.mkdir()
    pd.DataFrame({"split": splits, "molecule": np.arange(len(splits)),
                  "inchikey14": [f"K{molecule:013d}" for molecule in range(len(splits))],
                  "library": "gnps", "reciprocal_rank": reciprocal_ranks}).to_parquet(directory / "molecules.parquet")
    return directory


def _moved(tmp_path: Path, changes: dict[str, tuple[int, float]]) -> tuple[Path, Path]:
    """A baseline at reciprocal rank 0.5 everywhere, and a candidate moving the first n molecules of each named split
    by the change given"""
    baseline = np.full(sum(SPLITS.values()), 0.5)
    candidate = baseline.copy()
    starts = dict(zip(SPLITS, np.cumsum([0, *SPLITS.values()])))
    for split, (count, change) in changes.items():
        candidate[starts[split]:starts[split] + count] += change
    return _run(tmp_path / "baseline", baseline), _run(tmp_path / "candidate", candidate)


def test_the_prediction_weighs_each_split_mean_change():
    """The predicted change is the fitted weights times each scope's mean change"""
    pairs = pd.DataFrame({"split": ["np", "novel", "fold1", "holdout"], "change": [0.4, 1.0, 0.2, 0.0]})
    expected = WEIGHTS["np"] * 0.4 + WEIGHTS["novel"] * 1.0 + WEIGHTS["cv"] * 0.1
    assert predicted_change(pairs) == pytest.approx(expected)


def test_a_cv_gain_outweighing_an_np_loss_is_promotable(tmp_path, capsys):
    """Many CV molecules gaining and a few np ones losing predict a leaderboard gain"""
    baseline, candidate = _moved(tmp_path, {"fold1": (300, 0.5), "holdout": (300, 0.5), "np": (10, -0.5)})
    assert main([str(baseline), str(candidate)]) == 0
    assert capsys.readouterr().out.strip().endswith("PROMOTABLE")


def test_a_catastrophic_np_loss_is_refused_whatever_the_cv(tmp_path, capsys):
    """np losing more than the guard refuses a candidate even when the prediction is positive"""
    baseline, candidate = _moved(tmp_path, {"fold1": (400, 0.5), "fold2": (400, 0.5), "np": (60, -0.5)})
    assert main([str(baseline), str(candidate)]) == 0
    assert capsys.readouterr().out.strip().endswith("REFUSED: np")


def test_no_change_is_not_proven(tmp_path, capsys):
    baseline, candidate = _moved(tmp_path, {})
    assert main([str(baseline), str(candidate)]) == 0
    assert capsys.readouterr().out.strip().endswith("NOT PROVEN")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
