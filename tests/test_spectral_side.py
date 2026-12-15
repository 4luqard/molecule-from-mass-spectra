"""SPECTRAL_VETO and SPECTRAL_LL_RERANK: the runners' wrapper writes each candidate's missing and likelihood readings
beside their scores, and the formula re-rank uses them (docs/isomer-spectral-veto.md)."""
import json
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from casmi26 import pipeline as main

ACID = "CCCCC(=O)O"  # C5H10O2
ESTER = "CCCC(=O)OC"  # C5H10O2
SPECTRA = [(np.array([57.07, 85.06]), np.array([1.0, 0.4]), "[M+H]+", "positive")]
FAKE_RUNNER = '''
import json
import numpy as np
SUM_CE = (20.0, 40.0, 60.0)
TOL, PPM = 0.01, 20.0
def is_covered(sp):
    return sp.get("adduct") == "[M+H]+"
def clean_peaks(mz, it, prec, floor, topk, max_over_prec):
    keep = mz <= prec + max_over_prec
    order = np.argsort(mz[keep])
    return mz[keep][order].astype(np.float32), (it[keep][order] / it[keep].max()).astype(np.float32)
def merge(parts):
    return parts[0]
def molecule_plan(mol):
    out = []
    for sp in mol["spectra"]:
        if is_covered(sp):
            cm, ci = clean_peaks(np.asarray(sp["mz"], float), np.asarray(sp["it"], float), sp["prec"], 0, 0, 2.0)
            out.append((cm.astype(float), ci / ci.sum(), sp["adduct"], "QTOF", 20.0))
    return out
def score_molecule(plan, cands, cache):
    return {c: 0.5 for c in cands}
def main(argv):
    pkg, inp, out = argv[:3]
    result = {}
    for mol in json.load(open(inp)):
        plan = molecule_plan(mol)
        cache = {(c, "[M+H]+", "QTOF", 20.0): (np.array(p[0]), np.array(p[1])) for c, p in mol["predictions"].items()}
        result[mol["mid"]] = score_molecule(plan, mol["cands"], cache)
    json.dump(result, open(out, "w"))
    return 0
'''


@pytest.fixture(autouse=True)
def side_only(monkeypatch):
    """The re-rank's other terms off, so that only the side readings can move a member"""
    monkeypatch.setattr(main, "FRAGMENT_RERANK", 0.0)
    monkeypatch.setattr(main, "ISOMER_VETOES", False)
    monkeypatch.setattr(main, "SPECTRAL_VETO", False)
    monkeypatch.setattr(main, "SPECTRAL_LL_RERANK", 0.0)
    monkeypatch.setattr(main, "CHAIN_RERANK", 0.0)
    monkeypatch.setattr(main, "ISOMER_VETO_ADDUCTS", False)


def reranked(smiles: list[str], spectral: list[dict]) -> list[str]:
    scored = [(s, f"KEY{i}", 1.0 - 0.1 * i) for i, s in enumerate(smiles)]
    return [s for s, _ in main._fragment_reranked(scored, SPECTRA, None, None, spectral=spectral)]


def test_the_wrapper_writes_each_candidates_readings_beside_the_scores(tmp_path):
    (tmp_path / "fake_runner.py").write_text(FAKE_RUNNER)
    wrapper = tmp_path / "wrapper.py"
    wrapper.write_text(main._spectral_source(str(tmp_path / "fake_runner.py"), main.SPECTRAL_LL_TABLES["ice"]))
    items = [{"mid": "m1", "cands": [ACID, ESTER],
              "spectra": [{"mz": [100.0, 150.0], "it": [1.0, 0.5], "prec": 200.0, "adduct": "[M+H]+"}],
              "predictions": {ACID: ([100.0, 150.0], [1.0, 0.5]), ESTER: ([120.0, 150.0], [1.0, 0.5])}}]
    (tmp_path / "items.json").write_text(json.dumps(items))
    out = tmp_path / "out.json"
    subprocess.run([sys.executable, str(wrapper), str(tmp_path), str(tmp_path / "items.json"), str(out)], check=True)
    assert json.loads(out.read_text()) == {"m1": {ACID: 0.5, ESTER: 0.5}}  # the runner's own scores untouched
    side = json.loads((tmp_path / "out.json.spectral.json").read_text())["m1"]
    assert side[ACID][0] == 0.0 and side[ESTER][0] == 1.0  # the ester's predicted base peak is missing
    assert side[ACID][1] > side[ESTER][1]  # and its likelihood the lower


def test_the_veto_moves_a_member_whose_spectra_miss_beyond_the_limit(monkeypatch):
    monkeypatch.setattr(main, "SPECTRAL_VETO", True)
    spectral = [{ACID: [0.95, -5.0], ESTER: [0.10, -2.0]}, {ACID: [0.90, -5.0], ESTER: [0.20, -2.0]}]
    assert reranked([ACID, ESTER], spectral) == [ESTER, ACID]


def test_one_model_under_the_limit_keeps_the_member(monkeypatch):
    monkeypatch.setattr(main, "SPECTRAL_VETO", True)
    spectral = [{ACID: [0.95, -5.0], ESTER: [0.10, -2.0]}, {ACID: [0.50, -5.0], ESTER: [0.20, -2.0]}]
    assert reranked([ACID, ESTER], spectral) == [ACID, ESTER]


def test_the_likelihood_term_moves_the_better_explained_member_up(monkeypatch):
    monkeypatch.setattr(main, "SPECTRAL_LL_RERANK", 2.0)
    spectral = [{ACID: [0.1, -9.0], ESTER: [0.1, -1.0]}, {ACID: [0.1, -9.0], ESTER: [0.1, -1.0]}]
    assert reranked([ACID, ESTER], spectral) == [ESTER, ACID]


def test_off_the_readings_change_nothing():
    spectral = [{ACID: [0.95, -9.0], ESTER: [0.10, -1.0]}, {ACID: [0.95, -9.0], ESTER: [0.10, -1.0]}]
    assert reranked([ACID, ESTER], spectral) == [ACID, ESTER]


def test_the_adduct_and_spectral_vetoes_move_their_members_below_the_kept_one(monkeypatch):
    monkeypatch.setattr(main, "SPECTRAL_VETO", True)
    monkeypatch.setattr(main, "ISOMER_VETO_ADDUCTS", True)
    ethyl = "CCC(=O)OCC"  # C5H10O2, no strong acid, its readings under the limit
    spectral = [{ACID: [0.1, -1.0], ESTER: [0.95, -1.0], ethyl: [0.1, -1.0]},
                {ACID: [0.1, -1.0], ESTER: [0.90, -1.0], ethyl: [0.1, -1.0]}]
    scored = [(s, f"KEY{i}", 1.0 - 0.1 * i) for i, s in enumerate([ACID, ESTER, ethyl])]
    out = [s for s, _ in main._fragment_reranked(scored, SPECTRA, None, None, {"[M+Cl]-"}, None, spectral)]
    assert out == [ethyl, ACID, ESTER]  # the acid by its adduct, the ester by its missing peaks, in their order


def test_the_wrapper_source_compiles_for_both_tables():
    for table in main.SPECTRAL_LL_TABLES.values():
        compile(main._spectral_source("runner.py", table), "wrapper.py", "exec")
