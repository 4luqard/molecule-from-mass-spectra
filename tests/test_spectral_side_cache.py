#!/usr/bin/env python3
"""The simulators' side readings (SPECTRAL_VETO's missing peaks, SPECTRAL_LL_RERANK's likelihood) are kept in the
simulator cache beside the scores (*.side.pickle), and every molecule's are rebuilt from it, so an isomer read from the
cache has its readings as a freshly simulated one has. Before 7 Dec the cache kept scores alone: a cached-only run had
no readings and its spectral veto never acted, and a later split kept only what it simulated itself."""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from casmi26 import pipeline as main  # noqa: E402

DUMMY = (("owner", "slug-a", "ice_runner.py", None, 60.0, False), ("owner", "slug-b", "gl_runner.py", None, 60.0, False))


def _write(path, data):
    with open(path, "wb") as file:
        pickle.dump(data, file)


def _setup(monkeypatch, tmp_path, wanted_seen, cached_only=True, side_missing=True):
    monkeypatch.setattr(main, "SIMULATORS", DUMMY)
    monkeypatch.setattr(main, "SIMULATOR_CACHE", tmp_path / "scores.pickle")
    monkeypatch.setattr(main, "SIMULATOR_CACHED_ONLY", cached_only)
    monkeypatch.setattr(main, "SIMULATOR_SIDE_MISSING", side_missing)
    monkeypatch.setattr(main, "SPECTRAL_VETO", True)
    monkeypatch.setattr(main, "SIMULATED_MOLECULES", None)
    monkeypatch.setattr(main, "_isomers", lambda window: [smiles for smiles, _, _ in window])
    monkeypatch.setattr(main, "_simulator_keys", lambda peaks: {"m1": "k1"})
    monkeypatch.setattr(main, "_simulator_items", lambda peaks, wanted: wanted_seen.update(wanted) or [])
    monkeypatch.setattr(main, "_SPECTRAL_SIDE", {})
    _write(tmp_path / "scores.pickle", {"k1": {"CCO": [0.5, 0.6], "CCC": [0.4, None], "CCN": [0.3, 0.2]}})
    _write(tmp_path / "scores.side.pickle", {"k1": {"CCO": [[1, -2.0], [0, -1.0]], "CCC": [[2, -3.0], None]}})


WINDOW = {"m1": [("CCO", "KEYO", 1.0), ("CCC", "KEYC", 0.9), ("CCN", "KEYN", 0.8)]}


def test_the_score_reader_skips_side_files(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, {})
    assert set(main._simulated_cache()["k1"]) == {"CCO", "CCC", "CCN"}  # the side file read as no scores


def test_side_files_merge_as_score_files_do(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, {})
    _write(tmp_path / "scores-fill.side.pickle", {"k1": {"CCC": [None, [3, -4.0]]}})
    side = main._simulated_side_cache()
    assert side["k1"]["CCC"] == [[2, -3.0], [3, -4.0]] and side["k1"]["CCO"] == [[1, -2.0], [0, -1.0]]


def test_a_cached_only_run_reads_every_cached_isomers_readings(monkeypatch, tmp_path):
    """The bug: a cached isomer had no readings, so the spectral veto never acted in a cached-only run"""
    _setup(monkeypatch, tmp_path, {})
    scores = main._simulated(WINDOW, peaks=None)
    assert scores["m1"][0] == {"CCO": 0.5, "CCC": 0.4, "CCN": 0.3}
    assert main._SPECTRAL_SIDE[0]["m1"] == {"CCO": [1, -2.0], "CCC": [2, -3.0]}
    assert main._SPECTRAL_SIDE[1]["m1"] == {"CCO": [0, -1.0]}


def test_isomers_without_readings_count_as_missing_only_with_the_setting(monkeypatch, tmp_path):
    """CCN has both scores cached but no readings: simulated again with SIMULATOR_SIDE_MISSING, read as scored without
    it; CCC lacks a score, so it is missing either way; CCO has everything"""
    wanted = {}
    _setup(monkeypatch, tmp_path, wanted, side_missing=True)
    main._simulated(WINDOW, peaks=None)
    assert sorted(wanted["m1"]) == ["CCC", "CCN"]
    wanted.clear()
    _setup(monkeypatch, tmp_path, wanted, side_missing=False)
    main._simulated(WINDOW, peaks=None)
    assert wanted["m1"] == ["CCC"]


def test_a_cached_only_run_keeps_its_scores_whatever_the_setting(monkeypatch, tmp_path):
    """Counting an isomer as missing for its readings never costs a cached-only run its cached scores"""
    _setup(monkeypatch, tmp_path, {}, side_missing=True)
    scores = main._simulated(WINDOW, peaks=None)
    assert scores["m1"][1] == {"CCO": 0.6, "CCN": 0.2}


def test_an_isomer_simulated_without_a_reading_is_not_simulated_again(tmp_path, monkeypatch):
    """The runners score both isomers but write no side readings (the wrapper's error): the cache keeps them as
    simulated ([None, None]), so the next run does not simulate them again for readings it cannot get"""
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from test_simulators import BENZOIC, SALICYLALDEHYDE, _peaks, _popen
    monkeypatch.setattr(main, "SIMULATOR_CACHE", tmp_path / "scores.pickle")
    monkeypatch.setattr(main, "SIMULATOR_SITE", tmp_path / "site")
    monkeypatch.setattr(main, "SIMULATORS", (("o", "a", "a.py", 1.0, 1, None), ("o", "b", "b.py", 1.0, 1, None)))
    monkeypatch.setattr(main, "_dataset_dir", lambda *_: tmp_path)
    monkeypatch.setattr(main, "SPECTRAL_VETO", True)
    monkeypatch.setattr(main, "SIMULATOR_SIDE_MISSING", True)
    monkeypatch.setattr(main, "SIMULATOR_CACHED_ONLY", False)
    monkeypatch.setattr(main, "_SPECTRAL_SIDE", {})
    monkeypatch.setattr(main, "_spectral_source", lambda runner, table: Path(runner).read_text() if Path(runner).is_file() else "")
    asked = []

    def runner(command, **_):
        asked.append([item["cands"] for item in json.loads(Path(command[3]).read_text())])
        Path(command[4]).write_text(json.dumps({"7": {BENZOIC: 0.5, SALICYLALDEHYDE: 0.25}}))
        return SimpleNamespace(stdout="")

    monkeypatch.setattr(main.subprocess, "Popen", _popen(runner))
    window = {7: [(BENZOIC, "KEY1", 3.0), (SALICYLALDEHYDE, "KEY2", 2.0)]}
    main._simulated(window, _peaks())
    first = len(asked)
    assert first >= 1
    side = main._simulated_side_cache()
    assert all(entry == [[None, None], [None, None]] for entry in next(iter(side.values())).values())
    main._simulated(window, _peaks())
    assert len(asked) == first  # nothing simulated again
