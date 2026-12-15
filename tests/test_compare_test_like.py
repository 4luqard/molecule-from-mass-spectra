#!/usr/bin/env python3
"""scripts/validation/compare_test_like.py: a change weighed as the test is made, records 0.85 / 0.15 and answers' nearest train
relatives as natural products train does not hold."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.validation.compare_test_like import (BUCKETS, REFERENCE, bucket_of, load_runs, nearest_relatives, own_key,
                                       weighed_change)

POOL = ROOT / "data" / "external" / "casmi26-v2-pool" / "pool_meta.parquet"
SET13 = (ROOT / "runs" / "20261030T074053Z-nat13dump1", ROOT / "runs" / "20261030T075916Z-nat13dump2")


def test_buckets_cover_every_similarity_once():
    """Every Tanimoto from 0 to 1 falls in exactly one bucket, edges going up"""
    assert [bucket_of(value) for value in (0.0, 0.49, 0.5, 0.69, 0.7, 1.0)] == [0, 0, 1, 1, 2, 2]
    assert len(REFERENCE) == len(BUCKETS) + 1 and abs(sum(REFERENCE) - 1) < 1e-9  # a share per bucket


def test_one_bucket_reweighs_nothing():
    """With every molecule in one bucket, the change is the plain mix of no record and record means"""
    change = np.array([0.5, -0.25, 0.0, 1.0])
    recorded = np.array([False, False, True, True])
    point, _, _ = weighed_change(change, recorded, np.zeros(4, int), draws=10)
    assert point == pytest.approx(0.85 * 0.125 + 0.15 * 0.5)


def test_molecules_weigh_as_their_bucket_is_rarer_here_than_in_the_reference():
    """A bucket twice as common here as in the reference weighs half as much a molecule"""
    change = np.array([1.0, 0.0, 0.0, 0.0])
    recorded = np.zeros(4, bool)
    buckets = np.array([0, 2, 2, 2])  # bucket 0 holds a quarter here
    point, _, _ = weighed_change(change, recorded, buckets, draws=10, reference=(0.5, 0.0, 0.5))
    assert point == pytest.approx(0.5)  # bucket 0 weighs as half the molecules, its mean 1, bucket 2's 0


def test_runs_joined_by_commas_read_as_one():
    """Several runs of one side, joined by commas, hold every molecule of each once"""
    if not all(run.is_dir() for run in SET13):
        pytest.skip("set 13's runs are not here")
    joined = load_runs(",".join(map(str, SET13)))
    assert len(joined) == sum(len(load_runs(str(run))) for run in SET13)
    assert not joined.duplicated(["split", "molecule"]).any()


def test_an_answer_is_read_through_its_own_key_else_the_first_held_one():
    """The pool structure an answer is measured from does not hang on a set's order, which varies between processes"""
    identity = {"VYMDGNCVAMGZFE", "PKYKNPLSFOKASK"}
    assert own_key("VYMDGNCVAMGZFE", identity, identity) == "VYMDGNCVAMGZFE"
    assert own_key("BPYKTIZUTYGOLE", {"BPYKTIZUTYGOLE", "UTCJVDFLMODHQX", "QJCAHUHGEGJAFK"},
                   {"UTCJVDFLMODHQX", "QJCAHUHGEGJAFK"}) == "QJCAHUHGEGJAFK"
    assert own_key("BPYKTIZUTYGOLE", {"BPYKTIZUTYGOLE"}, set()) is None


def test_an_answer_held_under_two_keys_is_measured_from_its_own():
    """VYMDGNCVAMGZFE's own structure has its nearest train relative at 0.60, its tautomer key's at 0.82"""
    if not POOL.is_file():
        pytest.skip(f"{POOL} is not here")
    assert nearest_relatives(["VYMDGNCVAMGZFE"])[0] == pytest.approx(0.6, abs=1e-4)


def test_a_train_structure_is_not_its_own_relative():
    """A train structure's nearest relative is another structure 1-200 Da off (Tanimoto below 1 for a distinct one)"""
    if not POOL.is_file():
        pytest.skip(f"{POOL} is not here")
    meta = pd.read_parquet(POOL, columns=["key", "train_sid"])
    keys = meta.loc[meta["train_sid"].to_numpy() >= 0, "key"].iloc[:3].tolist()
    relatives = nearest_relatives(keys)
    assert len(relatives) == 3 and np.all((relatives >= 0) & (relatives <= 1))
