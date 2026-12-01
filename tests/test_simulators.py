#!/usr/bin/env python3
"""main's forward-model evidence (SIMULATORS): which candidates are simulated, the runners' input, the re-rank of a
formula's members by their scores within its own slots, and the commit run's smoke switch."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import main
from warm_kernels import main_kernels as warm_up  # noqa: F401 (conftest.py compiles these tests' kernels with it)

ROOT = Path(parent_dir)
POPEN = subprocess.Popen  # the real one, which every command but the runners' still runs with
BENZOIC = "OC(=O)c1ccccc1"  # C7H6O2
HYDROXYBENZALDEHYDE = "O=Cc1ccc(O)cc1"  # C7H6O2 too
SALICYLALDEHYDE = "O=Cc1ccccc1O"  # C7H6O2 too
ETHANOL = "CCO"  # alone of its formula
SPECTRUM = (np.array([105.0335, 77.0386]), np.array([1.0, 0.5]), "[M+H]+", "positive")  # benzoic acid's fragments


def test_only_members_of_a_formula_with_isomers_in_the_window_are_simulated():
    """A structure alone of its formula has no isomer to be told from, so the simulators skip it"""
    window = [(HYDROXYBENZALDEHYDE, "KEY1", 3.0), (ETHANOL, "KEY2", 2.0), (BENZOIC, "KEY3", 1.0)]
    assert main._isomers(window) == [HYDROXYBENZALDEHYDE, BENZOIC]


def test_the_runners_read_a_molecule_s_covered_spectra_and_its_isomers():
    """Each molecule's [M+H]+ and [M+Na]+ spectra go with its candidates; other adducts are not sent"""
    peaks = pd.DataFrame({
        "molecule_id": ["m_0", "m_0", "m_1"], "adduct": ["[M+H]+", "[M-H]-", "[M+Na]+"],
        "precursor_mz": [123.0441, 121.0295, 145.0260], "ionization_mode": ["positive", "negative", "positive"],
        "collision_energy_ev": [[20.0, 40.0], [30.0], None], "ms2_mzs": [np.array([105.0335, 77.0386])] * 3,
        "ms2_normalized_intensities": [np.array([1.0, 0.5])] * 3, "instrument_type": ["timsTOF"] * 3,
        "collision_energy_orig": ["20,40", "30", None], "collision_energy_orig_units": ["eV", "eV", None]})
    items = main._simulator_items(peaks, {"m_0": [BENZOIC, SALICYLALDEHYDE], "m_1": [ETHANOL, "OCC"]})
    assert [item["mid"] for item in items] == ["m_0", "m_1"]
    assert items[0]["cands"] == [BENZOIC, SALICYLALDEHYDE]
    assert [spectrum["adduct"] for spectrum in items[0]["spectra"]] == ["[M+H]+"]
    first = items[0]["spectra"][0]
    assert first["mz"] == [105.0335, 77.0386] and first["it"] == [1.0, 0.5] and first["prec"] == 123.0441
    assert first["ce_ev"] == [20.0, 40.0] and first["ce_orig"] == "20,40" and first["instrument"] == "timsTOF"
    assert items[1]["spectra"][0]["ce_ev"] is None and items[1]["spectra"][0]["ce_units"] is None
    unread = main._simulator_items(peaks.drop(columns=main.SIMULATOR_COLUMNS), {"m_0": [BENZOIC, SALICYLALDEHYDE]})
    assert unread[0]["spectra"][0]["instrument"] is None and unread[0]["spectra"][0]["mz"] == first["mz"]


def test_simulator_scores_reorder_a_formula_within_its_own_slots(monkeypatch):
    """The isomer both simulators prefer, second of its formula, takes the formula's first slot (z within the formula:
    1.13 - 0.69 against -0.38 + 1.15); the last stays last, and another formula keeps its slot"""
    monkeypatch.setattr(main, "FRAGMENT_RERANK", 0.0)
    scored = [(HYDROXYBENZALDEHYDE, "KEY1", 3.0), (ETHANOL, "KEY2", 2.0), (BENZOIC, "KEY3", 1.0),
              (SALICYLALDEHYDE, "KEY4", 0.5)]
    simulated = [{HYDROXYBENZALDEHYDE: 0.1, BENZOIC: 0.9, SALICYLALDEHYDE: 0.2},
                 {HYDROXYBENZALDEHYDE: 0.1, BENZOIC: 0.9, SALICYLALDEHYDE: 0.2}]
    reranked = main._fragment_reranked(scored, [SPECTRUM], simulated)
    assert [key for _, key in reranked] == ["KEY3", "KEY2", "KEY1", "KEY4"]


def test_without_simulator_scores_the_fragment_rerank_is_unchanged():
    """No scores, or a formula fewer than two of whose members are scored, keeps the fragment re-rank's order"""
    scored = [(HYDROXYBENZALDEHYDE, "KEY1", 3.0), (ETHANOL, "KEY2", 2.0), (BENZOIC, "KEY3", 1.0)]
    alone = main._fragment_reranked(scored, [SPECTRUM])
    assert main._fragment_reranked(scored, [SPECTRUM], None) == alone
    assert main._fragment_reranked(scored, [SPECTRUM], [{BENZOIC: 0.9}, {}]) == alone


def test_the_visible_placeholder_test_is_told_from_the_hidden_one(tmp_path):
    """The commit run reads the visible placeholder test; any other test is the scoring rerun's"""
    if not (ROOT / "data" / "raw" / "test.parquet").is_file():
        pytest.skip("the competition's test.parquet is not in data/raw")
    assert main._placeholder(ROOT / "data" / "raw")
    test = pd.read_parquet(ROOT / "data" / "raw" / "test.parquet", columns=["molecule_id", "spectrum_id"])
    test.iloc[1:].to_parquet(tmp_path / "test.parquet")
    assert not main._placeholder(tmp_path)


def test_a_test_is_the_placeholder_when_its_sorted_spectrum_ids_hash_to_it(tmp_path, monkeypatch):
    """The placeholder is told by the md5 of its spectrum ids sorted, whatever their order in the file: a test one
    spectrum short is another, and in the scoring rerun no test is the placeholder"""
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    monkeypatch.setattr(main, "PLACEHOLDER", hashlib.md5(b"s_1,s_10,s_2").hexdigest())
    test = pd.DataFrame({"molecule_id": ["m_2", "m_1", "m_1"], "spectrum_id": ["s_2", "s_10", "s_1"]})
    test.to_parquet(tmp_path / "test.parquet")
    assert main._placeholder(tmp_path)
    test.iloc[1:].to_parquet(tmp_path / "test.parquet")
    assert not main._placeholder(tmp_path)
    test.to_parquet(tmp_path / "test.parquet")
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "1")
    assert not main._placeholder(tmp_path)


def _peaks(molecule_id=7):
    """One covered spectrum of a molecule whose id is validation's, a number"""
    return pd.DataFrame({"molecule_id": [molecule_id], "ms2_mzs": [[105.0335]], "ms2_normalized_intensities": [[1.0]],
                         "adduct": ["[M+H]+"], "ionization_mode": ["positive"], "precursor_mz": [123.0441],
                         "collision_energy_ev": [[20.0]]})


def test_the_runners_read_a_numbered_molecule_s_spectra_as_they_read_a_named_one():
    """Validation numbers molecules by source: their spectra must reach the runners all the same"""
    items = main._simulator_items(_peaks(), {7: [BENZOIC, SALICYLALDEHYDE]})
    assert [item["mid"] for item in items] == ["7"] and len(items[0]["spectra"]) == 1


def test_a_cached_score_is_read_and_a_missing_one_goes_unscored_when_nothing_may_be_simulated(tmp_path, monkeypatch):
    """A weight or window run on the CPU reads what the GPU run simulated, and leaves the rest unscored"""
    cache = tmp_path / "scores.pickle"
    with open(cache, "wb") as file:
        main.pickle.dump({main._simulator_keys(_peaks())[7]: {BENZOIC: [0.5, 0.25], SALICYLALDEHYDE: [None, 0.75]}}, file)
    monkeypatch.setattr(main, "SIMULATOR_CACHE", cache)
    monkeypatch.setattr(main, "SIMULATOR_CACHED_ONLY", True)
    window = [(BENZOIC, "KEY1", 3.0), (SALICYLALDEHYDE, "KEY2", 2.0), (HYDROXYBENZALDEHYDE, "KEY3", 1.0)]
    scores = main._simulated({7: window}, _peaks())
    assert scores == {7: [{BENZOIC: 0.5}, {BENZOIC: 0.25, SALICYLALDEHYDE: 0.75}]}


def test_a_fill_simulates_again_what_one_simulator_s_budget_left_out(tmp_path, monkeypatch):
    """ICEBERG stops at its budget and GLACIER does not, so an isomer holds GLACIER's score alone: that is not known,
    or no later fill would reach it and the runs reading the cache would count it as covered"""
    cache = tmp_path / "scores.pickle"
    with open(cache, "wb") as file:
        main.pickle.dump({main._simulator_keys(_peaks())[7]: {BENZOIC: [0.5, 0.25], SALICYLALDEHYDE: [None, 0.75]}}, file)
    monkeypatch.setattr(main, "SIMULATOR_CACHE", cache)
    monkeypatch.setattr(main, "SIMULATOR_SITE", tmp_path / "site")
    monkeypatch.setattr(main, "SIMULATORS", (("o", "a", "a.py", 1.0, 1, None), ("o", "b", "b.py", 1.0, 1, None)))
    monkeypatch.setattr(main, "_dataset_dir", lambda *_: tmp_path)
    asked = []

    def runner(command, **_):
        asked.append([item["cands"] for item in json.loads(Path(command[3]).read_text())])
        Path(command[4]).write_text(json.dumps({"7": {SALICYLALDEHYDE: 0.125}}))
        return SimpleNamespace(stdout="")

    monkeypatch.setattr(main.subprocess, "Popen", _popen(runner))
    scores = main._simulated({7: [(BENZOIC, "KEY1", 3.0), (SALICYLALDEHYDE, "KEY2", 2.0)]}, _peaks())
    assert asked == [[[SALICYLALDEHYDE]], [[SALICYLALDEHYDE]]]
    assert scores == {7: [{BENZOIC: 0.5, SALICYLALDEHYDE: 0.125}, {BENZOIC: 0.25, SALICYLALDEHYDE: 0.125}]}


def test_kernels_filling_side_by_side_simulate_each_its_part_of_the_molecules(tmp_path, monkeypatch):
    """Each shard asks for its molecules and between them they ask for all, as _simulated_cache reads their files as one"""
    second = _peaks()
    second["molecule_id"] = 8
    peaks = pd.concat([_peaks(), second])
    monkeypatch.setattr(main, "SIMULATOR_SITE", tmp_path / "site")
    monkeypatch.setattr(main, "SIMULATORS", (("o", "a", "a.py", 1.0, 1, None),))
    monkeypatch.setattr(main, "_dataset_dir", lambda *_: tmp_path)
    monkeypatch.setattr(main, "SIMULATOR_SHARDS", 2)
    asked = []

    def runner(command, **_):
        asked.extend(item["mid"] for item in json.loads(Path(command[3]).read_text()))
        Path(command[4]).write_text("{}")
        return SimpleNamespace(stdout="")

    monkeypatch.setattr(main.subprocess, "Popen", _popen(runner))
    window = [(BENZOIC, "KEY1", 3.0), (SALICYLALDEHYDE, "KEY2", 2.0)]
    for shard in (0, 1):
        monkeypatch.setattr(main, "SIMULATOR_SHARD", shard)
        main._simulated({7: window, 8: window}, peaks)
    assert sorted(asked) == ["7", "8"]


def test_a_molecule_stays_in_its_shard_whatever_else_is_left_to_simulate(tmp_path, monkeypatch):
    """A list that shrinks as a kernel works must not move a molecule to another shard, or it falls between them"""
    peaks = pd.concat([_peaks(number) for number in range(1, 13)])
    monkeypatch.setattr(main, "SIMULATOR_SITE", tmp_path / "site")
    monkeypatch.setattr(main, "SIMULATORS", (("o", "a", "a.py", 1.0, 1, None),))
    monkeypatch.setattr(main, "_dataset_dir", lambda *_: tmp_path)
    monkeypatch.setattr(main, "SIMULATOR_SHARDS", 3)
    window = [(BENZOIC, "KEY1", 3.0), (SALICYLALDEHYDE, "KEY2", 2.0)]
    asked = []

    def runner(command, **_):
        asked.extend(item["mid"] for item in json.loads(Path(command[3]).read_text()))
        Path(command[4]).write_text("{}")
        return SimpleNamespace(stdout="")

    monkeypatch.setattr(main.subprocess, "Popen", _popen(runner))

    def shard_of(numbers):
        found = {}
        for shard in range(3):
            asked.clear()
            monkeypatch.setattr(main, "SIMULATOR_SHARD", shard)
            main._simulated({number: window for number in numbers}, peaks)
            found |= {mid: shard for mid in asked}
        return found

    everything, fewer = shard_of(range(1, 13)), shard_of(range(1, 13, 2))
    assert sorted(everything, key=int) == [str(number) for number in range(1, 13)]
    assert all(everything[mid] == shard for mid, shard in fewer.items()) and len(fewer) == 6


def test_a_molecule_s_cached_scores_belong_to_the_spectra_it_was_guessed_from():
    """Scores are reused between sets and splits only for the same molecule read from the same spectra"""
    first, second = _peaks(), _peaks()
    second.index = [5]
    assert main._simulator_keys(first) != main._simulator_keys(second)
    assert main._simulator_keys(first) == main._simulator_keys(_peaks())


def test_simulator_cache_files_filled_side_by_side_are_read_as_one(tmp_path, monkeypatch):
    """Kernels filling the cache in parallel each leave a file; a later run reads them all"""
    for name, scores in (("a.pickle", {"7:x": {BENZOIC: [0.5, None]}}), ("b.pickle", {"7:x": {BENZOIC: [None, 0.25]},
                                                                                     "8:y": {ETHANOL: [0.1, 0.2]}})):
        with open(tmp_path / name, "wb") as file:
            main.pickle.dump(scores, file)
    monkeypatch.setattr(main, "SIMULATOR_CACHE", tmp_path / "scores.pickle")
    assert main._simulated_cache() == {"7:x": {BENZOIC: [0.5, 0.25]}, "8:y": {ETHANOL: [0.1, 0.2]}}


def test_a_simulator_scale_weighs_the_simulators_as_their_weights_times_it(monkeypatch):
    """SIMULATOR_SCALE is how validation runs read other weights from one set of scores"""
    window = [(HYDROXYBENZALDEHYDE, "KEY1", 3.0), (BENZOIC, "KEY2", 2.9)]
    scores = [{HYDROXYBENZALDEHYDE: 0.1, BENZOIC: 0.9}, {HYDROXYBENZALDEHYDE: 0.1, BENZOIC: 0.9}]
    monkeypatch.setattr(main, "FRAGMENT_RERANK", 0.0)
    monkeypatch.setattr(main, "SIMULATOR_SCALE", 0.0)
    assert main._fragment_reranked(window, [], scores)[0][0] == HYDROXYBENZALDEHYDE
    monkeypatch.setattr(main, "SIMULATOR_SCALE", 1.0)
    assert main._fragment_reranked(window, [], scores)[0][0] == BENZOIC


def _runners_only(stand_in):
    """subprocess.Popen as a test patches it, process-wide: `stand_in` takes the runners' commands, which main starts
    with this interpreter, and any other command runs as ever. main imports torch only as it starts the runners, and a
    CUDA build of torch runs ldconfig as it is imported: a stand-in given that command breaks torch's import for the whole
    session."""
    def popen(command, **options):
        if isinstance(command, (list, tuple)) and command and command[0] == sys.executable:
            return stand_in(command, **options)
        return POPEN(command, **options)

    return popen


def _popen(work):
    """subprocess.Popen's stand-in for a runner whose work `work(command)` does at once, ending with status ok"""
    def started(command, **_):
        work(command)
        Path(f"{command[4]}.meta.json").write_text(json.dumps({"status": "ok"}))
        return SimpleNamespace(poll=lambda: 0, wait=lambda timeout=None: 0, kill=lambda: None)

    return _runners_only(started)


class _Runner:
    """subprocess.Popen's stand-in for a simulator runner that tells when it is started and waited for: it scores at
    once with the next status `statuses` holds for it, and a.py installs the site the runners share as it starts"""

    def __init__(self, command, events, statuses):
        self.name, self.events = Path(command[1]).name, events
        events.append(f"start {self.name}")
        status = statuses[self.name].pop(0)
        Path(command[4]).write_text(json.dumps({"7": {SALICYLALDEHYDE: 0.5 if status == "ok" else None}}))
        Path(f"{command[4]}.meta.json").write_text(json.dumps({"status": status}))
        if self.name == "a.py":
            site = Path(command[command.index("--site") + 1])
            site.mkdir(parents=True, exist_ok=True)
            (site / ".ice_site_ok").write_text("its wheels")

    def poll(self):
        return None

    def wait(self, timeout=None):
        self.events.append(f"wait {self.name}")
        return 0

    def kill(self):
        pass


def _two_runners(tmp_path, monkeypatch, statuses):
    monkeypatch.setattr(main, "SIMULATOR_SITE", tmp_path / "simulators")
    monkeypatch.setattr(main, "SIMULATORS", (("o", "a", "a.py", 1.0, 1, None), ("o", "b", "b.py", 1.0, 1, True)))
    monkeypatch.setattr(main, "_dataset_dir", lambda *_: tmp_path)
    events = []
    monkeypatch.setattr(main.subprocess, "Popen", _runners_only(lambda command, **_: _Runner(command, events, statuses)))
    scores = main._simulated({7: [(BENZOIC, "KEY1", 3.0), (SALICYLALDEHYDE, "KEY2", 2.0)]}, _peaks())
    return events, scores


def test_the_simulators_run_side_by_side_the_second_once_the_first_has_installed_their_site(tmp_path, monkeypatch):
    events, scores = _two_runners(tmp_path, monkeypatch, {"a.py": ["ok"], "b.py": ["ok"]})
    assert events == ["start a.py", "start b.py", "wait a.py", "wait b.py"]
    assert scores == {7: [{SALICYLALDEHYDE: 0.5}, {SALICYLALDEHYDE: 0.5}]}


def test_a_runner_that_fails_beside_the_other_runs_again_alone(tmp_path, monkeypatch):
    events, scores = _two_runners(tmp_path, monkeypatch, {"a.py": ["ok"], "b.py": ["error", "ok"]})
    assert events == ["start a.py", "start b.py", "wait a.py", "wait b.py", "start b.py", "wait b.py"]
    assert scores == {7: [{SALICYLALDEHYDE: 0.5}, {SALICYLALDEHYDE: 0.5}]}


def test_the_simulators_run_in_turn_when_not_at_once(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "SIMULATORS_AT_ONCE", False)
    events, scores = _two_runners(tmp_path, monkeypatch, {"a.py": ["ok"], "b.py": ["error"]})
    assert events == ["start a.py", "wait a.py", "start b.py", "wait b.py"]  # in turn, an error is not run again
    assert scores == {7: [{SALICYLALDEHYDE: 0.5}, {}]}
