#!/usr/bin/env python3
"""scripts/validation/compare_unseen.py on synthetic validation records: it tests the molecules FPNet never saw apart."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.validation.compare_unseen import main, unseen_pairs

SPLITS = {"fold1": 400, "fold2": 400, "fold3": 400, "holdout": 400, "np": 250}  # molecules of each


def _record(reciprocal_ranks: np.ndarray) -> pd.DataFrame:
    """A run's records: the molecules of each of SPLITS, with these reciprocal ranks"""
    splits = np.repeat(list(SPLITS), list(SPLITS.values()))
    return pd.DataFrame({"split": splits, "molecule": np.arange(len(splits)),
                         "inchikey14": [f"K{molecule:013d}" for molecule in range(len(splits))],
                         "library": "gnps", "reciprocal_rank": reciprocal_ranks})


def _run(directory: Path, record: pd.DataFrame) -> Path:
    directory.mkdir()
    record.to_parquet(directory / "molecules.parquet", index=False)
    return directory


def _runs(tmp_path: Path, moved: np.ndarray, unseen: np.ndarray) -> tuple[Path, Path, Path]:
    """A baseline that misses every molecule, a candidate finding the `moved` ones first, and a split leaving
    the `unseen` molecules out of fold 0, the np split's out of the panel"""
    baseline = _record(np.zeros(sum(SPLITS.values())))
    candidate = baseline.assign(reciprocal_rank=np.isin(baseline["molecule"], moved).astype(float))
    split = pd.DataFrame({"sid": np.arange(len(unseen) + 250), "key": "",
                          "inchikey14": [*baseline["inchikey14"].iloc[unseen], *baseline["inchikey14"].iloc[-250:]],
                          "fold": ["hold"] * len(unseen) + ["np"] * 250})
    split.to_parquet(tmp_path / "split.parquet", index=False)
    return _run(tmp_path / "baseline", baseline), _run(tmp_path / "candidate", candidate), tmp_path / "split.parquet"


def test_only_cv_and_holdout_molecules_are_paired_and_unseen_ones_marked(tmp_path):
    """np molecules are left to compare_runs; the CV and holdout ones fold 0 left out are unseen"""
    baseline, candidate, split = _runs(tmp_path, np.arange(10), np.arange(0, 1600, 5))
    pairs = unseen_pairs(baseline, candidate, split)
    assert len(pairs) == 1600
    assert pairs["unseen"].sum() == 320
    assert set(pairs.loc[pairs["unseen"], "molecule"]) == set(range(0, 1600, 5))


def test_a_gain_on_unseen_molecules_is_proven_there_alone(tmp_path, capsys):
    """Thirty unseen molecules found first: the unseen scope improves, the seen one does not move"""
    unseen = np.arange(0, 1600, 5)
    baseline, candidate, split = _runs(tmp_path, unseen[:30], unseen)
    assert main([str(baseline), str(candidate), "--split", str(split)]) == 0
    unseen_row, seen_row = capsys.readouterr().out.splitlines()
    assert unseen_row.startswith("CV + holdout, unseen by FPNet") and unseen_row.endswith("IMPROVED")
    assert seen_row.startswith("CV + holdout, seen by FPNet") and seen_row.endswith("NO CHANGE")
