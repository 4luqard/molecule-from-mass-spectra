#!/usr/bin/env python3
"""Per-molecule records of validation runs, which scripts/compare_runs.py tests versions on."""
import json
import os
import sys
import types
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main
from main import (
    METRIC_MEMOS, SEED, VALIDATION_MOLECULES, _Unmemoized, _molecule_records, _reciprocal_ranks, _save_run, _score,
    _splits,
)

GLUCOSE = "OCC1OC(O)C(O)C(O)C1O"
FRUCTOSE = "O=C(CO)C(O)C(O)C(O)CO"
INOSITOL = "OC1C(O)C(O)C(O)C(O)C1O"
APIGENIN = "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"
GENISTEIN = "O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12"
CREATININE = "CN1CC(=O)N=C1N"


def _memos():
    """Empty memos of the metric's RDKit calls, as on a first run"""
    return {name: {} for name in METRIC_MEMOS}


@pytest.fixture(scope="module")
def scored():
    """Glucose guessed second, apigenin first and creatinine missed, with the memos their _score filled"""
    guesses = {"m_0014ef": [FRUCTOSE, GLUCOSE], "m_004d06": [APIGENIN, GENISTEIN], "m_005e53": [INOSITOL]}
    answers = {"m_0014ef": GLUCOSE, "m_004d06": APIGENIN, "m_005e53": CREATININE}
    memos = _memos()
    return guesses, answers, memos, _score(guesses, answers, memos)


def test_reciprocal_ranks_score_each_molecule(scored):
    """Each molecule scores 1/rank of its first right guess, and 0 when none is right"""
    guesses, answers, memos, _ = scored
    ranks = _reciprocal_ranks(guesses, answers, memos)
    assert ranks.to_dict() == {"m_0014ef": 0.5, "m_004d06": 1.0, "m_005e53": 0.0}


def test_reciprocal_ranks_average_to_the_score(scored):
    """The molecules' reciprocal ranks average to the competition's score of all of them"""
    guesses, answers, memos, score = scored
    assert _reciprocal_ranks(guesses, answers, memos).mean() == pytest.approx(score, abs=1e-12)


def test_reciprocal_ranks_compute_nothing(scored):
    """The ranks read the metric's RDKit calls from the memos _score filled, and refuse to make one missing"""
    guesses, answers, _, _ = scored
    with pytest.raises(_Unmemoized):
        _reciprocal_ranks(guesses, answers, _memos())


def test_molecule_records():
    """A source's record holds its answer's InChIKey14 and the library holding most of its spectra, first by name"""
    train = pd.DataFrame({"inchikey14": pd.Categorical(["AAAAAAAAAAAAAA"] * 2 + ["BBBBBBBBBBBBBB"]
                                                       + ["CCCCCCCCCCCCCC"] * 3)})
    sources = np.array([0, 0, 1, 2, 2, 2])
    libraries = np.array(["riken", "gnps", "enveda-180", "riken", "gnps", "riken"])
    ranks = {"fold1": pd.Series({0: 0.5, 1: 0.0}), "holdout": pd.Series({2: 1.0})}
    assert _molecule_records(train, sources, libraries, ranks).to_dict("records") == [
        {"split": "fold1", "molecule": 0, "inchikey14": "AAAAAAAAAAAAAA", "library": "gnps", "reciprocal_rank": 0.5},
        {"split": "fold1", "molecule": 1, "inchikey14": "BBBBBBBBBBBBBB", "library": "enveda-180",
         "reciprocal_rank": 0.0},
        {"split": "holdout", "molecule": 2, "inchikey14": "CCCCCCCCCCCCCC", "library": "riken", "reciprocal_rank": 1.0},
    ]


def test_save_run(tmp_path):
    """A run saves its records as they are, and its scores, settings and code beside them"""
    records = pd.DataFrame({
        "split": ["fold1", "fold1", "fold2", "holdout"], "molecule": [0, 1, 2, 3],
        "inchikey14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD"],
        "library": ["gnps", "riken", "gnps", "enveda-180"], "reciprocal_rank": [1.0, 0.0, 0.5, 0.25],
    })
    _save_run(tmp_path / "run", records)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "run" / "molecules.parquet"), records)
    summary = json.loads((tmp_path / "run" / "run.json").read_text())
    assert summary["scores"] == {"fold1": 0.5, "fold2": 0.5, "cv": 0.5, "cv_std": 0.0, "holdout": 0.25}
    assert summary["settings"]["main.DENOVO"] == main.DENOVO
    assert summary["settings"]["main.PLACEMENT"] == main.PLACEMENT
    assert len(summary["code"]) == 64


def _job(name: str, memos: dict[str, dict]) -> pd.Series:
    """A split's ranks, memoizing one result per split as a scoring would"""
    memos["canonicalize_smiles_to_ik14"][f"S{name}"] = f"K{name}"
    return pd.Series({name: float(len(name))})


@pytest.mark.parametrize("processes", [1, 3])
def test_run_jobs_returns_every_result_and_memo(processes):
    """Jobs run in turn or in forked processes give the same results, and the memos they add reach the parent"""
    memos = {"canonicalize_smiles_to_ik14": {"known": "KNOWN"}, "heavy_atom_composition": {}}
    jobs = {name: partial(_job, name, memos) for name in ("fold1", "fold2", "holdout")}
    results = main._run_jobs(jobs, memos, processes)
    assert list(results) == ["fold1", "fold2", "holdout"]
    assert {name: ranks.to_dict() for name, ranks in results.items()} == {
        "fold1": {"fold1": 5.0}, "fold2": {"fold2": 5.0}, "holdout": {"holdout": 7.0}}
    assert memos["canonicalize_smiles_to_ik14"] == {
        "known": "KNOWN", "Sfold1": "Kfold1", "Sfold2": "Kfold2", "Sholdout": "Kholdout"}


class _Cache:
    """Stands in for the gitignored cache.py's GlobalCache, saving nothing"""
    def __init__(self):
        self.cache = {}

    def save(self):
        pass


@pytest.mark.parametrize("processes", [1, 4])
def test_validate_saves_every_split(tmp_path, monkeypatch, processes):
    """_validate saves the reciprocal rank of every molecule the CV folds, the holdout and the test-like split score,
    test-like molecules held out of every library as the holdout's are, whether the splits run in turn or at once"""
    sources = np.repeat(np.arange(1_300), 2)
    molecules = sources - (sources % 25 == 1)  # every test-like molecule has a second source, in another library
    train = pd.DataFrame({"inchikey14": pd.Categorical([f"K{molecule:013d}" for molecule in molecules])})
    libraries = np.where(sources % 25 == 0, main.TEST_LIKE, np.where(sources % 2, "gnps", "enveda-180"))
    pd.DataFrame({"ingest_lib": libraries}).to_parquet(tmp_path / "train.parquet")
    test_like = np.unique(sources[libraries == main.TEST_LIKE])
    others = np.unique(sources[sources % 25 == 1])
    calls = []

    def ranks(train, sources, held_out, scored, *args, **kwargs):
        assert np.isin(test_like, held_out).all() and np.isin(scored, held_out).all()
        calls.append((scored, held_out))
        return pd.Series(scored % 3 / 2, scored)

    monkeypatch.setattr(main, "DENOVO", False)
    monkeypatch.setattr(main, "ANALOGS", False)  # its Morgan table is made for the guessing these ranks stand in for
    monkeypatch.setattr(main, "FITTED_RANKER", False)
    monkeypatch.setattr(main, "PUBCHEM", False)  # its parts and FPNet's pool and peaks are read before the splits fork,
    monkeypatch.setattr(main, "FPNET", False)  # for the guessing these ranks stand in for: datasets of gigabytes
    monkeypatch.setattr(main, "VALIDATION_PROCESSES", processes)
    for name in ("ANALOG_CACHE", "CANDIDATES", "FPNET_CACHE", "FPNET_EXTRA", "FPNET_FRAGMENT_UNTIL", "METRIC_DISTINCT",
                 "PUBCHEM_FPNET_UNTIL", "SIMULATORS", "SPEC2MOL_POOL", "SPEC2MOL_TIER", "_QUERY_PEAKS"):
        monkeypatch.setattr(main, name, getattr(main, name))  # _validate sets them for itself; later tests keep theirs
    monkeypatch.setattr(main, "_train_vectors", lambda data_dir: None)
    pd.DataFrame({"inchikey14": pd.Series([], dtype=str), "identity_group": pd.Series([], dtype=np.int64)}).to_parquet(
        tmp_path / main.FPNET_FOLDS[2])  # no group names these keys, so each is its own identity, as on Kaggle's folds
    monkeypatch.setattr(main, "_dataset_dir", lambda owner, slug: tmp_path)
    monkeypatch.setattr(main, "_cached_train_sources", lambda data_dir, train: sources)
    monkeypatch.setattr(main, "_validation_ranks", ranks)
    monkeypatch.setitem(sys.modules, "cache", types.SimpleNamespace(GlobalCache=_Cache))
    main._validate(tmp_path, train, tmp_path / "run")
    records = pd.read_parquet(tmp_path / "run" / "molecules.parquet")
    holdout, folds = _splits(sources, np.random.default_rng(SEED), apart=test_like)
    expected = {"holdout": holdout, main.TEST_LIKE_SPLIT: test_like, main.TEST_LIKE_NOVEL_SPLIT: test_like,
                main.TEST_LIKE_OUTSIDE_SPLIT: test_like, main.TEST_LIKE_LOWDOC_SPLIT: test_like} | {
        f"fold{k}": fold[:VALIDATION_MOLECULES] for k, fold in enumerate(folds, 1)}
    assert {split: sorted(group.molecule) for split, group in records.groupby("split")} == {
        split: sorted(molecules) for split, molecules in expected.items()}
    np.testing.assert_allclose(records.reciprocal_rank, records.molecule % 3 / 2)
    assert (records.library == np.where(records.molecule % 25 == 0, main.TEST_LIKE,
                                        np.where(records.molecule % 2, "gnps", "enveda-180"))).all()
    assert (records.inchikey14 == [f"K{molecule - (molecule % 25 == 1):013d}" for molecule in records.molecule]).all()
    if processes == 1:  # forked jobs' calls stay in their processes
        withheld = [np.isin(others, held_out).all() for scored, held_out in calls if np.array_equal(scored, test_like)]
        assert sorted(withheld) == [False, True, True, True]  # np's library keeps its molecules' other sources,
        # novel's, outside's and lowdoc's do not


def test_twins_the_metric_reads_as_one_structure_are_withheld_together(tmp_path, monkeypatch):
    """A spectrum's identity is its InChIKey14's identity group, which tautomers the metric reads as one structure share,
    so withholding a molecule withholds every source of its twins; a key no group names is its own identity alone"""
    pd.DataFrame({"inchikey14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"],
                  "identity_group": [7, 7, 9]}).to_parquet(tmp_path / main.FPNET_FOLDS[2])
    monkeypatch.setattr(main, "_dataset_dir", lambda owner, slug: tmp_path)
    keys = ["BBBBBBBBBBBBBB", "AAAAAAAAAAAAAA", "DDDDDDDDDDDDDD", "CCCCCCCCCCCCCC", "EEEEEEEEEEEEEE", "DDDDDDDDDDDDDD"]
    identities = main._identities(pd.Series(keys))
    assert identities[0] == identities[1] == 7 and identities[3] == 9  # A and B are twins, C is apart
    assert identities[2] == identities[5] < 0 and identities[4] < 0 and identities[4] != identities[2]
    sources = np.array([10, 11, 12, 13, 14, 15])  # one source per spectrum
    assert main._sources_of_molecules(sources, identities, np.array([11])).tolist() == [10, 11]  # A's twin B goes too
    assert main._sources_of_molecules(sources, identities, np.array([12])).tolist() == [12, 15]  # D's other spectrum
    assert main._sources_of_molecules(sources, identities, np.array([13, 14])).tolist() == [13, 14]



def test_a_set_s_molecules_are_read_from_their_largest_source_on_test_adducts_at_most_its_limit():
    """One lab's measurements of a molecule, of the test's adducts, no more spectra than a test molecule's"""
    keys = np.array(["AAAAAAAAAAAAAA"] * 6 + ["BBBBBBBBBBBBBB"] * 2 + ["CCCCCCCCCCCCCC"])
    sources = np.array([1, 1, 1, 1, 2, 2, 3, 3, 4])
    adducts = np.array(["[M+H]+"] * 4 + ["[M-H]-"] * 2 + ["[M]+", "[M+Na]+", "[M+H]+"])
    chosen, only = main._set_sources(keys, sources, adducts, {"AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"}, None, 3)
    assert chosen.tolist() == [1, 3]  # A's larger source; C is not in the set
    assert only[:4].sum() == 3 and not only[4:6].any()  # capped, and the other source not read
    assert only.tolist()[6:] == [False, True, False]  # B's [M]+ is no test adduct


def test_what_a_molecule_is_guessed_from_does_not_depend_on_the_other_molecules_of_its_set():
    """Adding or removing molecules leaves the others' spectra, so their results and caches stay valid"""
    keys = np.array(["AAAAAAAAAAAAAA"] * 40 + ["BBBBBBBBBBBBBB"] * 40)
    sources = np.array([1] * 40 + [2] * 40)
    adducts = np.array(["[M+H]+"] * 80)
    alone = main._set_sources(keys, sources, adducts, {"AAAAAAAAAAAAAA"}, None, 16)[1]
    together = main._set_sources(keys, sources, adducts, {"AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"}, None, 16)[1]
    assert (alone[:40] == together[:40]).all() and alone.sum() == 16


def test_a_panel_molecule_s_other_instruments_source_leaves_its_panel_source_out():
    """pother reads the same answers from another instrument's spectra, never the panel's own"""
    keys = np.array(["AAAAAAAAAAAAAA"] * 4 + ["BBBBBBBBBBBBBB"])
    sources = np.array([1, 1, 1, 2, 3])
    adducts = np.array(["[M+H]+"] * 5)
    chosen, only = main._set_sources(keys, sources, adducts, {"AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"}, np.array([1, 3]))
    assert chosen.tolist() == [2] and only.tolist() == [False, False, False, True, False]


def test_the_registry_is_whole():
    """Every set's file holds keys, every split is unique and its condition known, every class reads registered splits"""
    registry = main._registry()
    directory = Path(main.__file__).with_name(main.VERIFICATION_SETS)
    splits = []
    for name, spec in registry["sets"].items():
        splits += list(spec["splits"])
        if not spec.get("built_in"):
            assert set(spec["splits"].values()) <= set(main.VERIFICATION_CONDITIONS)
        if spec.get("molecules", "@panel") != "@panel":
            keys = (directory / spec["molecules"]).read_text().split()
            assert len(keys) == len(set(keys)) and all(len(key) == 14 and key.isupper() for key in keys)
    assert len(splits) == len(set(splits))
    for spec in registry["classes"].values():
        assert set(spec["splits"]) <= set(splits)


def test_external_spectra_follow_train_s_rows_and_leave_train_s_own_as_they_are():
    """A set of data train does not hold is appended, so everything keyed by train's rows stays valid"""
    train = pd.DataFrame({"inchikey14": pd.Categorical(["AAAAAAAAAAAAAA"] * 2), "precursor_mz": [100.0, 101.0]})
    sources = np.array([0, 1])
    frame = pd.DataFrame({"inchikey14": ["BBBBBBBBBBBBBB"], "precursor_mz": [200.0], "ingest_lib": ["new"],
                          "adduct": ["[M+H]+"], "ionization_mode": ["positive"], "collision_energy_ev": [[20.0]],
                          "ms2_mzs": [[105.0]], "ms2_normalized_intensities": [[1.0]]})
    extended, numbers, libraries, vectors, adducts, peaks = main._with_external(
        train, sources, np.array(["a", "b"]), lambda rows: main.sparse.csr_matrix((len(rows), main.N_BINS)), np.array(["x", "y"]),
        [frame])
    assert len(extended) == 3 and extended["inchikey14"].astype(str).tolist()[-1] == "BBBBBBBBBBBBBB"
    assert numbers[:2].tolist() == [0, 1] and numbers[2] > 1
    assert libraries.tolist() == ["a", "b", "new"] and adducts.tolist() == ["x", "y", "[M+H]+"]
    assert peaks.index.tolist() == [2]
    assert vectors(np.array([1])).shape[0] == 1 and vectors(np.array([1, 2])).shape[0] == 2


def test_a_set_s_settings_hold_for_its_own_splits_alone(monkeypatch):
    """A set no spec2mol is fair to turns it off for itself; the next split reads it as before"""
    seen = []
    monkeypatch.setattr(main, "_validation_ranks", lambda *arguments, **options: seen.append(main.SPEC2MOL_POOL))
    before = main.SPEC2MOL_POOL
    main._set_ranks({"SPEC2MOL_POOL": 0.0})
    assert seen == [0.0] and main.SPEC2MOL_POOL == before


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
