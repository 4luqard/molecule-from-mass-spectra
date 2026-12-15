#!/usr/bin/env python3
"""scripts/validation/compare_record.py: fresh natural products split by whether their answer has a record the library holds."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.validation.compare_record import main, with_record

DUMP = ROOT / "runs" / "20261029T121148Z-nat3dump"  # 600 fresh natural products with their library matches


def test_a_record_is_another_source_of_the_identity_outside_the_fold_and_apart():
    """Only another source of the answer's identity (stored or scorer key) in another fold, not set apart, counts"""
    keys = pd.Series({0: "A", 1: "A", 2: "B", 3: "B", 4: "C", 5: "C", 6: "D", 7: "E", 8: "F"})
    alias = {"D": {"D", "E"}, "E": {"E", "D"}}  # E is D's scorer (tautomer-canonical) key
    fold_of = {0: 1, 1: 2, 2: 1, 3: 1, 4: 1, 6: 1, 7: 3, 8: 1}
    molecules = pd.DataFrame({"split": "natural1", "molecule": [0, 2, 4, 6, 8]})
    found = with_record(molecules, keys, alias, fold_of, apart={5})
    # 0: A's other source is in fold 2; 2: B's only in its own fold; 4: C's set apart; 6: through E; 8: none
    assert found.tolist() == [True, False, False, True, False]


def test_a_natural_split_names_its_fold():
    """natural3's molecules are judged against fold 3, whose sources its library lacks"""
    keys = pd.Series({0: "A", 1: "A"})
    molecules = pd.DataFrame({"split": ["natural3", "natural2"], "molecule": [0, 0]})
    assert with_record(molecules, keys, {}, {0: 3, 1: 3}, apart=set()).tolist() == [False, True]


def _runs(tmp_path: Path, record: list[bool], change: list[float]) -> tuple[Path, Path]:
    paths = []
    for name, ranks in (("baseline", np.full(len(change), 0.5)), ("candidate", 0.5 + np.asarray(change))):
        (tmp_path / name).mkdir()
        pd.DataFrame({"split": "natural1", "molecule": np.arange(len(change)),
                      "inchikey14": [f"K{m:013d}" for m in range(len(change))], "library": "gnps",
                      "reciprocal_rank": ranks}).to_parquet(tmp_path / name / "molecules.parquet")
        paths.append(tmp_path / name)
    return paths[0], paths[1]


def test_a_loss_on_the_no_record_molecules_refuses(tmp_path, capsys):
    """Gains on record molecules do not buy a loss on the others: the no-record verdict decides"""
    record = [True] * 60 + [False] * 60
    change = [0.5] * 60 + [-0.5] * 40 + [0.0] * 20
    baseline, candidate = _runs(tmp_path, record, change)
    assert main([str(baseline), str(candidate)],
                recorded={("natural1", molecule): found for molecule, found in enumerate(record)}) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert out[-1] == "REFUSED: no record WORSE"


def test_no_loss_on_the_no_record_molecules_passes(tmp_path, capsys):
    record = [True] * 60 + [False] * 60
    change = [0.5] * 60 + [0.0] * 60
    baseline, candidate = _runs(tmp_path, record, change)
    assert main([str(baseline), str(candidate)],
                recorded={("natural1", molecule): found for molecule, found in enumerate(record)}) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == "no record not WORSE"


def test_the_proxy_finds_the_dump_s_library_held_answers():
    """On a fresh set's dump, every molecule whose answer is among its library matches has a record, and nearly
    every other one has none (567 and 613 of 633 on nat3dump + nat4dump)"""
    if not (DUMP / "candidates.parquet").is_file() or not (ROOT / "data" / "raw" / "train.parquet").is_file():
        pytest.skip("the fresh set's dump or train.parquet is not here")
    from scripts.validation import compare_record
    from scripts.validation import tune_fusion as tf
    candidates, records = tf.load(DUMP)
    molecules = tf.prepare(candidates, records)
    held = np.array([m.library is not None and bool(set(map(str, m.library["key"])) & m.answers) for m in molecules])
    found = with_record(pd.DataFrame({"split": [m.split for m in molecules],
                                      "molecule": [int(m.molecule) for m in molecules]}), *compare_record.context())
    assert found[held].all()
    assert found[~held].mean() < 0.05
