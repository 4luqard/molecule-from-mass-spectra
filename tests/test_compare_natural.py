#!/usr/bin/env python3
"""scripts/validation/compare_natural.py on synthetic validation records: the natural-product splits decide."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.validation.compare_natural import main

SPLITS = {"fold1": 400, "fold2": 400, "fold3": 400, "holdout": 400, "np": 250, "novel": 250}  # molecules of each
NATURAL = 300  # the first CV molecules' answers are natural products


def _runs(tmp_path: Path, changes: dict[str, tuple[int, float]]) -> tuple[Path, Path, Path]:
    """A baseline at reciprocal rank 0.5, a candidate moving the first n molecules of each named scope ("natural" the
    natural-product CV answers, "other" the rest) by the change given, and the natural products' keys"""
    splits = np.repeat(list(SPLITS), list(SPLITS.values()))
    keys = np.array([f"K{molecule:013d}" for molecule in range(len(splits))])
    cv = np.flatnonzero(np.isin(splits, ["fold1", "fold2", "fold3", "holdout"]))
    scopes = {"natural": cv[:NATURAL], "other": cv[NATURAL:], **{s: np.flatnonzero(splits == s) for s in ("np", "novel")}}
    baseline = np.full(len(splits), 0.5)
    candidate = baseline.copy()
    for scope, (count, change) in changes.items():
        candidate[scopes[scope][:count]] += change
    paths = []
    for name, ranks in (("baseline", baseline), ("candidate", candidate)):
        (tmp_path / name).mkdir()
        pd.DataFrame({"split": splits, "molecule": np.arange(len(splits)), "inchikey14": keys, "library": "gnps",
                      "reciprocal_rank": ranks}).to_parquet(tmp_path / name / "molecules.parquet")
        paths.append(tmp_path / name)
    natural = tmp_path / "natural.parquet"
    pd.DataFrame({"key": keys[cv[:NATURAL]]}).to_parquet(natural)
    return paths[0], paths[1], natural


def _verdict(tmp_path, capsys, changes) -> str:
    baseline, candidate, natural = _runs(tmp_path, changes)
    assert main([str(baseline), str(candidate), "--natural", str(natural)]) == 0
    return capsys.readouterr().out.strip().splitlines()[-1]


def test_a_natural_product_gain_with_no_loss_is_promotable(tmp_path, capsys):
    assert _verdict(tmp_path, capsys, {"natural": (60, 0.5)}).endswith("PROMOTABLE")


def test_a_cv_gain_on_other_answers_alone_is_not(tmp_path, capsys):
    """The drug-like CV answers improving decides nothing"""
    assert _verdict(tmp_path, capsys, {"other": (600, 0.5)}).endswith("NOT PROVEN")


def test_a_loss_on_a_natural_product_split_refuses(tmp_path, capsys):
    assert _verdict(tmp_path, capsys, {"novel": (60, 0.5), "np": (60, -0.5)}).endswith("REFUSED: np WORSE")


def test_a_loss_on_the_other_answers_refuses(tmp_path, capsys):
    assert _verdict(tmp_path, capsys, {"novel": (60, 0.5), "other": (300, -0.5)}).endswith("REFUSED: cv other WORSE")


def test_new_natural_product_splits_are_their_own_scope(tmp_path, capsys):
    """Molecules of splits named natural<k> are reported apart from the CV's"""
    baseline, candidate, natural = _runs(tmp_path, {})
    for path in (baseline, candidate):
        records = pd.read_parquet(path / "molecules.parquet")
        records.loc[records["split"] == "fold3", "split"] = "natural3"
        records.to_parquet(path / "molecules.parquet")
    assert main([str(baseline), str(candidate), "--natural", str(natural)]) == 0
    assert any(line.startswith("natural new") for line in capsys.readouterr().out.splitlines())
