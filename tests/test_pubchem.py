#!/usr/bin/env python3
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import main
from main import TOP_K, _documented, _documented_placed, _matched

PUBCHEM_DIR = Path(parent_dir) / "data" / "external" / main.PUBCHEM_DATASET  # the dataset's supplements, as on Kaggle
PROTON = 1.007276452321  # Da, what an [M+H]+ ion weighs more than its molecule


@pytest.fixture(autouse=True)
def documentation_alone(monkeypatch):
    """main ranking PubChem structures by their documentation alone, as these tests were written for; the bonus,
    the penalty and support have tests of their own"""
    monkeypatch.setattr(main, "PUBCHEM_NP_BONUS", 0.0)
    monkeypatch.setattr(main, "PUBCHEM_SEEN_PENALTY", 0.0)
    monkeypatch.setattr(main, "PUBCHEM_SUPPORT", 0.0)


@pytest.fixture(scope="module")
def delta():
    """The dataset's version-4 supplement, in the layout of every part main reads"""
    if not (PUBCHEM_DIR / "delta_pc_mass.npy").is_file():
        pytest.skip(f"the PubChem supplements are not in {PUBCHEM_DIR}")
    return {name: np.load(PUBCHEM_DIR / f"delta_pc_{name}.npy") for name in ("mass", "ik14", "lsid", "lpmid")}


def _spectra(*masses):
    """One [M+H]+ spectrum of each molecule of these masses, molecule i named m_i"""
    return pd.DataFrame({"molecule_id": [f"m_{i}" for i in range(len(masses))], "adduct": "[M+H]+",
                         "precursor_mz": [mass + PROTON for mass in masses]})


def _crowded_mass(delta):
    """The supplement's mass with the most distinct InChIKey14s within PUBCHEM_PPM of it"""
    mass = delta["mass"]
    stops = np.searchsorted(mass, mass * (1 + main.PUBCHEM_PPM * 1e-6), side="right")
    return float(mass[np.argmax(stops - np.arange(len(mass)))])


def test_guesses_the_best_documented_structures_of_the_molecules_mass(delta):
    """A molecule's PubChem guesses are the structures within PUBCHEM_PPM of its mass, best documented first"""
    mass = _crowded_mass(delta)
    guessed = _documented(_spectra(mass), PUBCHEM_DIR)["m_0"]
    near = np.abs(delta["mass"] - mass) <= mass * main.PUBCHEM_PPM * 1e-6
    documentation = delta["lsid"].astype(np.float32) + delta["lpmid"].astype(np.float32)
    best = {}
    for key, value in zip(delta["ik14"][near], documentation[near]):
        best[key.decode()] = max(best.get(key.decode(), -1.0), float(value))
    assert 1 < len(guessed) <= TOP_K
    assert {key for _, key in guessed} <= set(best)
    assert [best[key] for _, key in guessed] == sorted((best[key] for _, key in guessed), reverse=True)
    assert best[guessed[0][1]] == max(best.values())


def test_guesses_one_structure_per_inchikey14(delta):
    """Two PubChem rows of one InChIKey14 make one guess"""
    keys = [key for _, key in _documented(_spectra(_crowded_mass(delta)), PUBCHEM_DIR)["m_0"]]
    assert len(keys) == len(set(keys))


def test_guesses_readable_smiles_of_the_structures(delta):
    """Each guess is the SMILES PubChem holds for its InChIKey14"""
    for smiles, key in _documented(_spectra(_crowded_mass(delta)), PUBCHEM_DIR)["m_0"]:
        assert main._inchikey14(smiles) == key


def test_a_known_natural_product_gains_the_bonus(delta, monkeypatch):
    """With PUBCHEM_NP_BONUS, a structure in COCONUT, LOTUS or NPAtlas leads the better documented others"""
    flags = np.load(PUBCHEM_DIR / "delta_pc_np.npy")
    natural = {key.decode() for key in delta["ik14"][flags > 0]}
    masses = [float(delta["mass"][row]) for row in np.flatnonzero(flags)]
    led = [mass for mass in masses if _documented(_spectra(mass), PUBCHEM_DIR)["m_0"][0][1] not in natural]
    assert led  # a known natural product another structure leads
    monkeypatch.setattr(main, "PUBCHEM_NP_BONUS", 100.0)
    assert _documented(_spectra(led[0]), PUBCHEM_DIR)["m_0"][0][1] in natural


def test_a_structure_the_library_holds_loses_the_penalty_unless_matched(delta, monkeypatch):
    """With PUBCHEM_SEEN_PENALTY, the best-documented structure yields its lead when the library holds it and it is
    not one of the molecule's matched library matches, and keeps it when it is"""
    spectra = _spectra(_crowded_mass(delta))
    first = _documented(spectra, PUBCHEM_DIR)["m_0"][0][1]
    monkeypatch.setattr(main, "PUBCHEM_SEEN_PENALTY", 100.0)
    assert _documented(spectra, PUBCHEM_DIR, {first}, {})["m_0"][0][1] != first
    assert _documented(spectra, PUBCHEM_DIR, {first}, {"m_0": {first}})["m_0"][0][1] == first
    assert _documented(spectra, PUBCHEM_DIR)["m_0"][0][1] == first


@pytest.mark.parametrize("seen_below, kept", [(0.5, 2), (0.3, 3), (0.8, 1), (0.7, 1)])
def test_library_matches_keep_their_documentation_from_seen_below(monkeypatch, seen_below, kept):
    """Library matches whose cosine reaches PUBCHEM_SEEN_BELOW keep their documentation, those reaching PUBCHEM_BELOW
    always; an analog, which the library does not hold, is no library match"""
    monkeypatch.setattr(main, "PUBCHEM_SEEN_BELOW", seen_below)
    scored = [("CCO", "MATCH000000001", 0.9), ("CCN", "MATCH000000002", 0.6), ("CCC", "ANALOG00000001", 0.5),
              ("CCS", "MATCH000000003", 0.4), ("CCF", "MATCH000000004", 0.2)]
    library_keys = {key for _, key, _ in scored if key.startswith("MATCH")}
    assert _matched(scored, library_keys) == {f"MATCH00000000{i}" for i in range(1, kept + 1)}


def test_support_is_the_greatest_similarity_to_a_supporter_times_its_cosine():
    """A candidate that is a supporter is supported by its cosine; one unlike every supporter, barely"""
    support = main._support(["CCO", "c1ccc2ccccc2c1"], [("CCO", 0.8), ("CCCCO", 0.5)])
    assert support[0] == pytest.approx(0.8)
    assert support[1] < 0.1


def test_support_reranks_the_best_documented_structures(delta, monkeypatch):
    """With PUBCHEM_SUPPORT, a structure like the molecule's best library match leads; without it, documentation
    alone orders them"""
    spectra = _spectra(_crowded_mass(delta))
    alone = _documented(spectra, PUBCHEM_DIR)["m_0"]
    supporters = {"m_0": [(alone[1][0], 1.0)]}
    assert _documented(spectra, PUBCHEM_DIR, supporters=supporters)["m_0"] == alone
    monkeypatch.setattr(main, "PUBCHEM_SUPPORT", 100.0)
    assert _documented(spectra, PUBCHEM_DIR, supporters=supporters)["m_0"][0] == alone[1]


def test_dumped_pubchem_candidates_hold_the_guesses_and_their_documentation(delta, monkeypatch):
    """With CANDIDATES collecting, _documented records the best-documented structures with their documentation, its
    parts and their rank, its guesses first"""
    monkeypatch.setattr(main, "CANDIDATES", [])
    monkeypatch.setattr(main, "_CANDIDATE_SPLIT", "fold1")
    guesses = _documented(_spectra(_crowded_mass(delta)), PUBCHEM_DIR)["m_0"]
    rows = pd.DataFrame(main.CANDIDATES)
    assert set(rows["source"]) == {"pubchem"} and set(rows["split"]) == {"fold1"}
    assert {"key", "documentation", "cited", "natural", "seen", "rank"} <= set(rows.columns)
    assert rows["key"].is_unique
    assert list(rows.sort_values("rank")["key"][:len(guesses)]) == [key for _, key in guesses]


def test_a_mass_without_structures_gets_no_guess(delta):
    """No PubChem structure weighs 5,000 Da, and an unknown adduct gives no mass to search"""
    spectra = pd.concat([_spectra(5_000.0), _spectra(300.0).assign(molecule_id="m_1", adduct="[Cat]2+")])
    assert _documented(spectra, PUBCHEM_DIR) == {"m_0": [], "m_1": []}


LIBRARY = [(f"C{'C' * i}O", f"LIBRARY{i:07d}", 0.9 - 0.05 * i) for i in range(TOP_K)]  # cosines 0.9 down to -0.3
DOCUMENTED = [(f"N{'C' * i}N", f"DOCUMENTED{i:04d}") for i in range(5)]


@pytest.mark.parametrize("placement, best, first, after", [
    ("confident", 0.9, 0, 5), ("confident", 0.65, 0, 0), ("gate", 0.9, 0, TOP_K), ("gate", 0.65, 0, 0),
])
def test_placement_rules(monkeypatch, placement, best, first, after):
    """PUBCHEM_PLACEMENT puts the PubChem guesses right after the library matches whose cosine reaches PUBCHEM_BELOW
    ("confident"), or first when none does and else in free places only ("gate"); at a PUBCHEM_BELOW of 0.7"""
    monkeypatch.setattr(main, "PUBCHEM_PLACEMENT", placement)
    monkeypatch.setattr(main, "PUBCHEM_BELOW", 0.7)
    scored = [(smiles, key, cosine - 0.9 + best) for smiles, key, cosine in LIBRARY]
    placed = _documented_placed([smiles for smiles, _, _ in scored], scored, DOCUMENTED, {key for _, key, _ in scored})
    assert len(placed) == TOP_K
    assert placed[:after] == [smiles for smiles, _, _ in scored[:after]]
    assert placed[after:after + len(DOCUMENTED)] == [smiles for smiles, _ in DOCUMENTED][:TOP_K - after]


def test_a_library_match_is_not_guessed_again_from_pubchem(monkeypatch):
    """A PubChem structure the library guesses keeps the better of its two places, and is guessed once"""
    monkeypatch.setattr(main, "PUBCHEM_PLACEMENT", "confident")
    scored = [(smiles, key, cosine - 0.3) for smiles, key, cosine in LIBRARY]  # none confident
    documented = [DOCUMENTED[0], ("CCCCCCO", LIBRARY[5][1])]
    placed = _documented_placed([smiles for smiles, _, _ in scored], scored, documented, {key for _, key, _ in scored})
    assert placed[:2] == [DOCUMENTED[0][0], "CCCCCCO"]
    assert placed.count("CCCCCCO") == 1
    assert len(placed) == TOP_K


def test_pubchem_guesses_lead_random_ones(monkeypatch):
    """A molecule without library matches is guessed its PubChem structures before random library molecules"""
    monkeypatch.setattr(main, "PUBCHEM_PLACEMENT", "confident")
    placed = _documented_placed(["CCO", "CCN"], [], DOCUMENTED, set())
    assert placed == [smiles for smiles, _ in DOCUMENTED] + ["CCO", "CCN"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def _write_part(directory, structures, annotations, masses):
    """A PubChem part of these (sorted) masses in the dataset's layout: its structures' mass, off and smiles arrays,
    then its annotations' ik14, lsid, lpmid and np arrays, each file named by its prefix"""
    smiles = [f"C{'C' * i}O" for i in range(len(masses))]
    (directory / structures).parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"{structures}mass": np.asarray(masses, np.float64),
              f"{structures}off": np.cumsum([0] + [len(found) for found in smiles]).astype(np.int64),
              f"{structures}smiles": np.frombuffer("".join(smiles).encode(), np.uint8),
              f"{annotations}ik14": np.array([f"{structures[:4]}{i:010d}" for i in range(len(masses))], dtype="S14"),
              f"{annotations}lsid": np.linspace(0, 3, len(masses)).astype(np.float16),
              f"{annotations}lpmid": np.linspace(3, 0, len(masses)).astype(np.float16),
              f"{annotations}np": (np.arange(len(masses)) % 8).astype(np.uint8)}
    for name, array in arrays.items():
        np.save(directory / f"{name}.npy", array)


def test_a_prefetched_read_of_the_parts_equals_a_direct_one(tmp_path, monkeypatch):
    """_prefetched_pubchem reads the parts in a thread; the next _pubchem_parts waits for it and serves the same arrays
    a direct read gives, read once: PUBCHEM_LOADED's into memory, the rest memory-mapped"""
    for number, (structures, annotations) in enumerate(main.PUBCHEM_PARTS):
        _write_part(tmp_path, structures, annotations, 100.0 * (number + 1) + np.arange(5) / 10)
    monkeypatch.setattr(main, "PUBCHEM", True)
    monkeypatch.setattr(main, "PUBCHEM_PREFETCH", True)
    monkeypatch.setattr(main, "_pubchem_dir", lambda: tmp_path)
    monkeypatch.setattr(main, "_PUBCHEM", None)
    direct = main._pubchem_parts(tmp_path)
    monkeypatch.setattr(main, "_PUBCHEM", None)
    loaded, load = [], np.load
    monkeypatch.setattr(main.np, "load", lambda path, *args, **kwargs: loaded.append(path) or load(path, *args, **kwargs))
    thread = main._prefetched_pubchem()
    assert thread is not None
    prefetched = main._pubchem_parts(tmp_path)
    thread.join()
    assert len(prefetched) == len(direct) == len(main.PUBCHEM_PARTS)
    for ours, theirs in zip(prefetched, direct):
        assert ours.keys() == theirs.keys() == {"mass", "off", "smiles", "ik14", "lsid", "lpmid", "np"}
        assert all(np.array_equal(ours[name], theirs[name]) for name in ours)
        assert all(isinstance(ours[name], np.memmap) == (name not in main.PUBCHEM_LOADED) for name in ours)
    assert main._pubchem_parts(tmp_path) is prefetched
    assert len(loaded) == len(set(loaded)) == 7 * len(main.PUBCHEM_PARTS)  # each file read once, by the thread


def test_a_missing_part_is_left_out_locally_and_raises_on_kaggle(tmp_path, monkeypatch):
    """Locally the dataset holds its supplements alone, so a part not there is left out; on Kaggle every part must be
    mounted, and a read that fails leaves nothing cached"""
    structures, annotations = main.PUBCHEM_PARTS[1]
    _write_part(tmp_path, structures, annotations, [100.0, 100.1])
    monkeypatch.setattr(main, "_PUBCHEM", None)
    monkeypatch.setattr(main, "KAGGLE_INPUT", tmp_path / "not-kaggle")
    parts = main._pubchem_parts(tmp_path)
    assert len(parts) == 1 and parts[0]["mass"].tolist() == [100.0, 100.1]
    monkeypatch.setattr(main, "_PUBCHEM", None)
    monkeypatch.setattr(main, "KAGGLE_INPUT", tmp_path)  # a directory, as /kaggle/input is on Kaggle
    with pytest.raises(FileNotFoundError, match="lacks the PubChem part"):
        main._pubchem_parts(tmp_path)
    assert main._PUBCHEM is None


def test_a_dataset_is_found_where_kaggle_mounts_it_else_in_data_external(tmp_path, monkeypatch):
    """New notebooks mount a dataset under datasets/<owner>/, old ones at the input's root, and those come first;
    locally it is in data/external of the working directory or a parent; nowhere at all is an error"""
    kaggle, work = tmp_path / "input", tmp_path / "repo" / "notebooks"
    work.mkdir(parents=True)
    monkeypatch.setattr(main, "KAGGLE_INPUT", kaggle)
    monkeypatch.chdir(work)
    with pytest.raises(FileNotFoundError, match="No directory holds someone/some-data"):
        main._dataset_dir("someone", "some-data")
    for found in (tmp_path / "repo" / "data" / "external" / "some-data", kaggle / "some-data",
                  kaggle / "datasets" / "someone" / "some-data"):
        found.mkdir(parents=True)
        assert main._dataset_dir("someone", "some-data").resolve() == found.resolve()


def test_no_prefetch_without_pubchem(monkeypatch):
    """Off when PUBCHEM_PREFETCH or PUBCHEM is"""
    monkeypatch.setattr(main, "PUBCHEM_PREFETCH", False)
    assert main._prefetched_pubchem() is None
    monkeypatch.setattr(main, "PUBCHEM_PREFETCH", True)
    monkeypatch.setattr(main, "PUBCHEM", False)
    assert main._prefetched_pubchem() is None


def test_a_late_documented_list_leaves_every_molecule_an_empty_list(delta, monkeypatch):
    """Past PUBCHEM_DOCUMENTED_UNTIL seconds from the start, molecules not yet read get no PubChem guess, but each
    keeps its entry, so the fusion still ranks it by its other lists; in time, they are guessed as ever"""
    spectra = _spectra(_crowded_mass(delta), float(delta["mass"][0]))
    monkeypatch.setattr(main, "PUBCHEM_DOCUMENTED_UNTIL", None)
    in_time = _documented(spectra, PUBCHEM_DIR)
    assert all(in_time[molecule] for molecule in ("m_0", "m_1"))
    monkeypatch.setattr(main, "PUBCHEM_DOCUMENTED_UNTIL", -1.0)
    late = _documented(spectra, PUBCHEM_DIR)
    assert late == {"m_0": [], "m_1": []}
