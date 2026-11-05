#!/usr/bin/env python3
"""The verdict's instrument check, scripts/verify_change.py."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import verify_change as verdict


def _reader(moves: dict[str, list[float]]):
    """verify_change.changes over fixed moves: each split's molecules are m0, m1, ..., in the same order on every split"""
    def changes(base, other, splits, half):
        values = moves[splits[0]]
        return pd.DataFrame({"key": [f"m{index}" for index in range(len(values))], "change": values, "weight": 1.0})
    return changes


def test_a_change_that_moves_both_instruments_alike_has_no_gap(monkeypatch):
    move = list(np.linspace(-0.5, 0.5, 40))
    monkeypatch.setattr(verdict, "changes", _reader({"other": move, "tims": move}))
    monkeypatch.setattr(verdict, "TRANSFERS", [("other", "tims")])
    assert verdict.instrument_gap("a", "b") == (0.0, 0.0, 0.0)


def test_a_change_only_other_instruments_feel_has_a_gap_off_zero(monkeypatch):
    monkeypatch.setattr(verdict, "changes", _reader({"other": [0.5] * 40, "tims": [0.0] * 40}))
    monkeypatch.setattr(verdict, "TRANSFERS", [("other", "tims")])
    mean, low, high = verdict.instrument_gap("a", "b")
    assert mean == 0.5 and low > 0 and high > 0


def test_the_gap_reads_only_molecules_both_instruments_read(monkeypatch):
    frames = {"other": pd.DataFrame({"key": ["a", "b"], "change": [1.0, 0.5], "weight": 1.0}),
              "tims": pd.DataFrame({"key": ["b", "c"], "change": [0.5, 9.0], "weight": 1.0})}
    monkeypatch.setattr(verdict, "changes", lambda base, other, splits, half: frames[splits[0]])
    monkeypatch.setattr(verdict, "TRANSFERS", [("other", "tims")])
    assert verdict.instrument_gap("a", "b")[0] == 0.0


def test_no_transfer_means_no_gap_to_read(monkeypatch):
    monkeypatch.setattr(verdict, "TRANSFERS", [])
    assert verdict.instrument_gap("a", "b") is None


def test_a_gap_off_zero_does_not_carry():
    assert not verdict.carries({}, {}, (0.02, 0.01, 0.03))
    assert not verdict.carries({}, {}, (-0.02, -0.03, -0.01))
    assert verdict.carries({}, {}, (0.02, -0.01, 0.05))
    assert verdict.carries({}, {}, None)


def test_timstof_proving_a_class_the_other_way_does_not_carry():
    proven_up = {"pool": (0.02, 0.01, 0.03, 0.02)}
    proven_down = {"pool": (-0.02, -0.03, -0.01, -0.02)}
    assert not verdict.carries(proven_up, {"pool": (-0.02, -0.03, -0.01)}, None)
    assert not verdict.carries(proven_down, {"pool": (0.02, 0.01, 0.03)}, None)
    assert verdict.carries(proven_up, {"pool": (0.02, 0.01, 0.03)}, None)
    assert verdict.carries(proven_up, {"pool": (-0.01, -0.02, 0.01)}, None)
