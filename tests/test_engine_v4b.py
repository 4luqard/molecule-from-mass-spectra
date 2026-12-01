"""ENGINE_V4B: the v4b engine's list beside main's in the fused window."""
import json
import subprocess
import sys

import pandas as pd

import main

POPEN = subprocess.Popen  # the real one, which every command but the runner's still runs with


class _Ran:
    """subprocess.Popen's stand-in for a runner: the given function does its work at once"""

    def __init__(self, command, work, **_):
        self.returncode = work(command)

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        pass


def _runner(work):
    """subprocess.Popen as a test patches it, process-wide: _Ran stands in for the runner, which main starts with this
    interpreter, and any other command runs as ever. main imports torch only as it starts the runner, and a CUDA build of
    torch runs ldconfig as it is imported: a stand-in given that command breaks torch's import for the whole session."""
    def popen(command, **options):
        if isinstance(command, (list, tuple)) and command and command[0] == sys.executable:
            return _Ran(command, work, **options)
        return POPEN(command, **options)

    return popen


def test_its_list_joins_the_fusion_at_its_weight(monkeypatch):
    monkeypatch.setattr(main, "DOCUMENTED_WEIGHT", 1.0)
    monkeypatch.setattr(main, "FPNET_WEIGHT", 4.0)
    monkeypatch.setattr(main, "FPNET_OFFSET", 3)
    monkeypatch.setattr(main, "ENGINE_V4B_WEIGHT", 2.4)
    pool = [("A", "KA"), ("B", "KB")]
    alone = main._fused_scored([], pool)
    fused = main._fused_scored([], pool, engine=[("B", "KB"), ("G", "KG")])
    assert [key for _, key, _ in alone] == ["KA", "KB"]
    assert [key for _, key, _ in fused] == ["KB", "KA", "KG"]  # B: 4/5 + 2.4/4 beats A's 4/4; G enters after
    assert abs(dict((key, score) for _, key, score in fused)["KG"] - 2.4 / 5) < 1e-12
    assert main._fused_scored([], pool, engine=[]) == alone  # a molecule it did not reach keeps main's window


def test_its_lists_are_read_best_first(tmp_path, monkeypatch):
    def run(command, **_):
        out = command[command.index("--out") + 1]
        pd.DataFrame({"molecule_id": ["m2", "m1", "m1"], "rank": [1, 2, 1], "smiles": ["Z", "Y", "X"],
                      "key": ["KZ", "KY", "KX"], "score": [1.0, 0.5, 0.9], "generated": [False, True, False],
                      "lib_max": [0.0, 0.2, 0.2]}).to_parquet(out)
        (tmp_path / "v4b" / "lists.json").write_text(json.dumps({"listed": 2}))
        assert "--molecules" in command and command[command.index("--molecules") + 1] == "16"
        return 0

    monkeypatch.setattr(main.subprocess, "Popen", _runner(run))
    monkeypatch.setattr(main, "ENGINE_V4B_SITE", tmp_path / "v4b")
    monkeypatch.setattr(main, "_dataset_dir", lambda owner, slug: tmp_path)
    monkeypatch.setattr(main, "_pubchem_dir", lambda: tmp_path)
    monkeypatch.setattr(main, "ENGINE_V4B", "scripts/v4b_runner.py")
    lists = main._v4b_lists(tmp_path, 16)
    assert lists == {"m2": [("Z", "KZ")], "m1": [("X", "KX"), ("Y", "KY")]}


def test_its_first_structure_is_never_below_second(monkeypatch):
    identity = {"A": "KA", "B": "KB", "C": "KC", "G": "KG", "Btaut": "KB"}
    monkeypatch.setattr(main, "_metric_identity", lambda smiles: identity.get(smiles))
    monkeypatch.setattr(main, "_V4B_LISTS", {"m1": [("G", "KG")], "m2": [("Btaut", "KB")], "m3": [("A", "KA")]})
    placed = main._v4b_second({"m1": ["A", "B", "C"], "m2": ["A", "C", "B"], "m3": ["A", "B"], "m4": ["C"]})
    assert placed["m1"] == ["A", "G", "B", "C"]  # absent: inserted second
    assert placed["m2"] == ["A", "Btaut", "C"]  # lower down: moved up to second, its own copy dropped
    assert placed["m3"] == ["A", "B"]  # first already: unchanged
    assert placed["m4"] == ["C"]  # no list: unchanged


def test_a_full_list_stays_within_the_metric_s_limit_when_v4b_s_structure_joins_it(monkeypatch):
    """The metric refuses a submission with more than TOP_K guesses for a molecule: placed second, v4b's structure
    pushes the last of a full list out"""
    full = [f"C{'C' * i}O" for i in range(main.TOP_K)]
    monkeypatch.setattr(main, "_metric_identity", lambda smiles: f"KEY{smiles}")
    monkeypatch.setattr(main, "_V4B_LISTS", {"m1": [("N", "KN")]})
    placed = main._v4b_second({"m1": full})["m1"]
    assert placed == [full[0], "N", *full[1:-1]] and len(placed) == main.TOP_K


def test_the_v4b_runner_runs_beside_main_until_its_lists_are_needed(tmp_path, monkeypatch):
    order = []

    def run(command):
        order.append("started")
        out = command[command.index("--out") + 1]
        pd.DataFrame({"molecule_id": ["m1"], "rank": [1], "smiles": ["X"], "key": ["KX"], "score": [1.0]}).to_parquet(out)
        return 0

    monkeypatch.setattr(main.subprocess, "Popen", _runner(run))
    monkeypatch.setattr(main, "ENGINE_V4B_SITE", tmp_path / "v4b")
    monkeypatch.setattr(main, "_dataset_dir", lambda owner, slug: tmp_path)
    monkeypatch.setattr(main, "_pubchem_dir", lambda: tmp_path)
    monkeypatch.setattr(main, "ENGINE_V4B", "scripts/v4b_runner.py")
    started = main._v4b_started(tmp_path)
    order.append("main's own work")
    assert main._v4b_finished(started) == {"m1": [("X", "KX")]} and order == ["started", "main's own work"]


def test_the_tiers_structures_are_written_for_the_runner(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "ENGINE_V4B_SITE", tmp_path / "v4b")
    monkeypatch.setattr(main, "_TIER_DEEP", {"m1": [("A", "KA"), ("B", "KB")], "m2": [("C", "KC")]})
    written = pd.read_parquet(main._v4b_extra())
    assert written.values.tolist() == [["m1", "A"], ["m1", "B"], ["m2", "C"]]
    monkeypatch.setattr(main, "_TIER_DEEP", {})
    assert main._v4b_extra() is None


def test_the_runner_is_given_the_tiers_structures(tmp_path, monkeypatch):
    seen = {}

    def run(command):
        seen["extra"] = command[command.index("--extra") + 1] if "--extra" in command else None
        return 1

    monkeypatch.setattr(main.subprocess, "Popen", _runner(run))
    monkeypatch.setattr(main, "ENGINE_V4B_SITE", tmp_path / "v4b")
    monkeypatch.setattr(main, "_dataset_dir", lambda owner, slug: tmp_path)
    monkeypatch.setattr(main, "_pubchem_dir", lambda: tmp_path)
    monkeypatch.setattr(main, "ENGINE_V4B", "scripts/v4b_runner.py")
    main._v4b_finished(main._v4b_started(tmp_path, None, tmp_path / "tier.parquet"))
    assert seen["extra"] == str(tmp_path / "tier.parquet")
    main._v4b_finished(main._v4b_started(tmp_path))
    assert seen["extra"] is None


def test_a_molecule_takes_the_tier_runs_list_where_its_gap_stands_out(tmp_path, monkeypatch):
    def run(command):
        out = command[command.index("--out") + 1]
        pd.DataFrame({"molecule_id": ["m1", "m2"], "rank": [1, 1], "smiles": ["P", "Q"], "key": ["KP", "KQ"],
                      "score": [1.0, 1.0], "generated": [True, True], "lib_max": [0.0, 0.0], "extra": [True, True],
                      "gap": [5.0, 1.0]}).to_parquet(out)
        return 0

    monkeypatch.setattr(main.subprocess, "Popen", _runner(run))
    monkeypatch.setattr(main, "ENGINE_V4B_SITE", tmp_path / "v4b")
    monkeypatch.setattr(main, "_dataset_dir", lambda owner, slug: tmp_path)
    monkeypatch.setattr(main, "_pubchem_dir", lambda: tmp_path)
    monkeypatch.setattr(main, "ENGINE_V4B", "scripts/v4b_runner.py")
    monkeypatch.setattr(main, "_V4B_GAPS", {})
    lists = main._v4b_finished(main._v4b_started(tmp_path, None, tmp_path / "tier.parquet", "tier_lists.parquet"))
    assert lists == {"m1": [("P", "KP")], "m2": [("Q", "KQ")]} and main._V4B_GAPS == {"m1": 5.0, "m2": 1.0}
    assert (tmp_path / "v4b" / "tier_lists.parquet").is_file()


def test_a_molecule_whose_gate_opened_weighs_v4bs_list_more(monkeypatch):
    monkeypatch.setattr(main, "FPNET_WEIGHT", 4.0)
    monkeypatch.setattr(main, "FPNET_OFFSET", 3)
    monkeypatch.setattr(main, "ENGINE_V4B_WEIGHT", 2.4)
    plain = main._fused_scored([], [("A", "KA")], engine=[("B", "KB")])
    lifted = main._fused_scored([], [("A", "KA")], engine=[("B", "KB")], engine_weight=6.0)
    assert [key for _, key, _ in plain] == ["KA", "KB"]  # A 4/4, B 2.4/4
    assert [key for _, key, _ in lifted] == ["KB", "KA"]  # B 6/4 over A 4/4
