#!/usr/bin/env python3
"""The verdict's instrument check, scripts/validation/verify_change.py."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "validation"))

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


def _kernel_log(path, printed: list[str]) -> None:
    """A kernel's saved log: one JSON object a line, in an array"""
    path.write_text("[" + "\n,".join(json.dumps({"stream_name": "stdout", "time": 1.0, "data": text}) for text in printed)
                    + "\n]\n")


def test_a_version_s_coverage_is_read_from_its_own_part_of_the_kernel_log(tmp_path, monkeypatch):
    (tmp_path / "run.json").write_text(json.dumps({"overrides": {"VALIDATION_SPLITS": "one|two"}}))
    twice = "[  10.0 s] Simulator cache: 1,000 isomers known, 5 missing\n"
    _kernel_log(tmp_path / "kaggle.log", [
        twice, twice, "[  90.0 s] Simulator cache: 100 isomers known, 2 missing\n",
        "Saved every scored molecule's reciprocal rank to\nruns/first\n", "Saved every scored molecule's reciprocal rank to\n",
        "runs/first\n", "[   4.0 s] Simulator cache: 200 isomers known, 0 missing\n",
        "[2026-11-05 06:38:28] Saved every scored molecule's reciprocal rank to\nruns/second\n"])
    monkeypatch.setattr(verdict.report, "runs_of", lambda label: [tmp_path])
    assert verdict.report.simulator_coverage("first", ["one"]) == (7, 1107)
    assert verdict.report.simulator_coverage("second", ["two"]) == (0, 200)
    assert verdict.report.simulator_coverage("second", ["three"]) == (0, 0)


def test_a_fresh_reading_with_holes_in_the_simulators_opens_nothing(monkeypatch, capsys):
    def opened(*_):
        raise AssertionError("a fresh record was opened")
    monkeypatch.setattr(verdict, "changes", opened)
    monkeypatch.setattr(verdict.report, "simulator_coverage", lambda label, splits: (50 if label == "b" else 0, 1000))
    assert verdict.judge("a", "b", classes={"library": ("fresh",)}) == "NOT READ"
    assert "b 50 of 1,000" in capsys.readouterr().out


def test_a_fresh_reading_opens_past_what_a_simulator_cannot_score(monkeypatch, capsys):
    monkeypatch.setattr(verdict, "changes", _reader({"fresh": [0.5] * 40}))
    monkeypatch.setattr(verdict.report, "simulator_coverage", lambda label, splits: (10, 1000))
    monkeypatch.setattr(verdict, "SHARES", {})
    assert verdict.judge("a", "b", classes={"library": ("fresh",)}) == "IMPROVES"
    assert "isomers unscored by the simulators: a 10 of 1,000; b 10 of 1,000" in capsys.readouterr().out


def test_a_verdict_with_holes_in_the_simulators_says_it_is_provisional(monkeypatch, capsys):
    monkeypatch.setattr(verdict, "changes", _reader({"a_split": [0.5] * 40}))
    monkeypatch.setattr(verdict, "VERDICT_CLASSES", {"library": ("a_split",)})
    monkeypatch.setattr(verdict, "TIMSTOF_CLASSES", {})
    monkeypatch.setattr(verdict, "TRANSFERS", [])
    monkeypatch.setattr(verdict, "SHARES", {})
    monkeypatch.setattr(verdict.report, "simulator_coverage", lambda label, splits: (20 if label == "b" else 0, 1000))
    assert verdict.judge("a", "b") == "IMPROVES"
    assert "a 0 of 1,000; b 20 of 1,000, so this is provisional" in capsys.readouterr().out


def test_a_fresh_reading_reads_every_molecule_unless_told_a_half(monkeypatch):
    halves = []
    monkeypatch.setattr(verdict, "judge", lambda base, other, half, classes=None: halves.append(half))
    for arguments in (["--fresh"], ["--fresh", "--half", "confirm"], []):
        monkeypatch.setattr(sys, "argv", ["verify_change.py", *arguments, "a", "b"])
        verdict.main()
    assert halves == ["all", "confirm", "develop"]


def test_a_run_read_again_no_longer_counts_towards_coverage(tmp_path, monkeypatch):
    older, newer = tmp_path / "older", tmp_path / "newer"
    for run, splits, missing in ((older, "one|two", 500), (newer, "one", 0)):
        run.mkdir()
        (run / "run.json").write_text(json.dumps({"overrides": {"VALIDATION_SPLITS": splits}}))
        _kernel_log(run / "kaggle.log", [f"[  10.0 s] Simulator cache: 1,000 isomers known, {missing} missing\n",
                                         "Saved every scored molecule's reciprocal rank to\nruns/label\n"])
    monkeypatch.setattr(verdict.report, "runs_of", lambda label: [older, newer])
    assert verdict.report.simulator_coverage("label", ["one"]) == (0, 1000)
    assert verdict.report.simulator_coverage("label", ["one", "two"]) == (500, 2500)


def test_the_matched_reading_reads_its_own_classes_whole(monkeypatch):
    seen = []
    monkeypatch.setattr(verdict, "MATCHED_CLASSES", {"pool": ("mnovel",)})
    monkeypatch.setattr(verdict, "judge", lambda base, other, half, classes=None: seen.append((half, classes)))
    monkeypatch.setattr(sys, "argv", ["verify_change.py", "--matched", "a", "b"])
    verdict.main()
    assert seen == [("all", {"pool": ("mnovel",)})]



def test_a_setting_at_its_value_before_ilv3_shipped_reads_as_unset():
    normalized = verdict.report.normalized
    assert normalized({"FRAGMENT_WINDOW": 40, "SPEC2MOL_TIER": 1.0, "MATCHED_TIER_WEIGHT": None}) == normalized({"FRAGMENT_WINDOW": 40})
    assert normalized({"SPEC2MOL_TIER": 2.0}) != normalized({})
