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


def test_a_change_that_moves_nothing_reads_zero_on_the_board():
    frames = {"a": pd.DataFrame({"change": [0.0, 0.0], "weight": [1.0, 1.0]})}
    assert not verdict._reading(frames, np.array([0.5]), np.array([0.0])).any()


def test_a_reading_is_the_class_share_times_its_change():
    frames = {"a": pd.DataFrame({"change": [1.0, 1.0], "weight": [1.0, 3.0]}),
              "b": pd.DataFrame({"change": [0.0, 0.0], "weight": [1.0, 1.0]})}
    readings = verdict._reading(frames, np.array([0.2, 0.4]), np.array([0.0, 0.0]))
    assert abs(readings.mean() - 0.2) < 0.002  # class 3, the 0.4 left, and class b move nothing


def test_a_reading_draws_molecules_as_the_population_weighs_them():
    frames = {"a": pd.DataFrame({"change": [1.0, 0.0], "weight": [3.0, 1.0]})}
    readings = verdict._reading(frames, np.array([1.0]), np.array([0.0]))
    assert abs(readings.mean() - 0.75) < 0.002


def test_a_reading_spreads_as_125_molecules_do():
    frames = {"a": pd.DataFrame({"change": [1.0, -1.0], "weight": [1.0, 1.0]})}
    readings = verdict._reading(frames, np.array([1.0]), np.array([0.0]))
    assert abs(readings.std() - 1 / np.sqrt(verdict.BOARD_MOLECULES)) < 0.002


def _weighed_reader(values: list[float], weights: list[float]):
    return lambda base, other, splits, half: pd.DataFrame({"key": [str(index) for index in range(len(values))],
                                                           "change": values, "weight": weights})


def test_the_effect_on_the_test_is_the_share_times_the_weighed_mean(monkeypatch):
    monkeypatch.setattr(verdict, "changes", _weighed_reader([1.0, 0.0], [3.0, 1.0]))
    monkeypatch.setattr(verdict, "SHARES", {"a": 0.4})
    monkeypatch.setattr(verdict.report, "share_ranges", lambda draws: {"a": (0.4, 0.4)})
    assert abs(verdict.test_effect("a", "b", classes={"a": ("split",)})[0] - 0.3) < 1e-9


def test_the_range_of_the_effect_holds_its_point(monkeypatch):
    values = list(np.linspace(-1, 1, 41))
    monkeypatch.setattr(verdict, "changes", _weighed_reader(values, [1.0] * 41))
    monkeypatch.setattr(verdict, "SHARES", {"a": 0.5})
    monkeypatch.setattr(verdict.report, "share_ranges", lambda draws: {"a": (0.4, 0.6)})
    point, low, high = verdict.test_effect("a", "b", classes={"a": ("split",)})
    assert low < point < high and abs(point) < 1e-12


def test_no_ordinary_verdict_reads_the_fresh_molecules():
    """Their worth is that nothing was chosen on them, so they stay out of every class's verdict and timsTOF reading"""
    fresh = {split for splits in verdict.FRESH_CLASSES.values() for split in splits}
    assert fresh
    assert not fresh & {split for splits in verdict.VERDICT_CLASSES.values() for split in splits}
    assert not fresh & {split for splits in verdict.TIMSTOF_CLASSES.values() for split in splits}


def test_the_fresh_reading_judges_only_the_splits_it_is_given(monkeypatch, capsys):
    read = []

    def changes(base, other, splits, half):
        read.extend(splits)
        return pd.DataFrame({"key": [str(index) for index in range(40)], "change": [0.5] * 40, "weight": 1.0})

    monkeypatch.setattr(verdict, "changes", changes)
    monkeypatch.setattr(verdict, "SHARES", {})
    assert verdict.judge("a", "b", classes={"pool": ("fnovel",)}) == "IMPROVES"
    assert set(read) == {"fnovel"} and "fresh molecules" in capsys.readouterr().out

