#!/usr/bin/env python3
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import main
from main import TOP_K, _fpnet_merged, _fpnet_peaks

EXTERNAL = Path(parent_dir) / "data" / "external"  # the datasets as Kaggle mounts them
PROTON = 1.007276452321  # Da, what an [M+H]+ ion weighs more than its molecule
APIGENIN = ("KZNIFHPLKGYRTM", 270.0528)  # InChIKey14 and neutral monoisotopic mass
APIGENIN_SPECTRUM = [(153.0182, 1.0), (119.0491, 0.45), (271.0601, 0.3)]  # [M+H]+ fragments and intensities


def test_peaks_drop_those_past_the_precursor_and_under_a_thousandth():
    """FPNet reads peaks up to 2 past the precursor's m/z and from 0.1% of the base peak, by m/z, intensities
    square-rooted"""
    mz, intensities = _fpnet_peaks([300.0, 100.0, 150.0, 120.0], [0.5, 1.0, 0.0005, 0.25], 200.0)
    assert mz.tolist() == pytest.approx([100.0, 120.0])
    assert intensities.tolist() == pytest.approx([1.0, 0.5])


def test_peaks_keep_the_most_intense():
    """A query keeps its FPNET_PEAKS most intense peaks"""
    mz, intensities = _fpnet_peaks(np.arange(1, 201, dtype=float), np.arange(1, 201, dtype=float), 500.0)
    assert len(mz) == main.FPNET_PEAKS
    assert mz.min() == 41.0


def test_merged_spectra_keep_the_most_intense_of_near_duplicates():
    """Spectra merge relative to their base peaks; of peaks under 0.005 apart, the more intense stays"""
    mz, intensities = _fpnet_merged([([100.0, 200.0], [2.0, 4.0]), ([100.003, 300.0], [3.0, 3.0])])
    assert mz.tolist() == pytest.approx([100.003, 200.0, 300.0])
    assert intensities.tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_byte_scores_dot_packed_fingerprints_with_logits():
    """Summing a packed fingerprint's bytes' table entries gives its bits dotted with the logits, as unpacked"""
    rng = np.random.default_rng(13)
    logits = rng.normal(size=10226).astype(np.float32)
    packed = rng.integers(0, 256, (50, 1279), dtype=np.uint8)
    unpacked = np.unpackbits(packed, axis=1)[:, :10226].astype(np.float64)
    assert main._byte_scores(logits, packed) == pytest.approx(unpacked @ logits, abs=1e-3)


DOCUMENTED = [(f"C{'C' * i}O", f"DOCUMENTED{i:04d}") for i in range(TOP_K)]
FINGERPRINTED = [(f"N{'C' * i}N", f"PREDICTED{i:05d}") for i in range(TOP_K)]


def test_fusion_without_weight_keeps_the_pubchem_order(monkeypatch):
    """With FPNET_WEIGHT 0, the fused guesses are the PubChem guesses"""
    monkeypatch.setattr(main, "FPNET_WEIGHT", 0.0)
    assert main._fused(DOCUMENTED, FINGERPRINTED) == DOCUMENTED


def test_fusion_lifts_a_guess_both_rank_high(monkeypatch):
    """At FPNET_WEIGHT 1, a guess third in both lists outranks those first in only one"""
    monkeypatch.setattr(main, "FPNET_WEIGHT", 1.0)
    both = ("CCCCO", "BOTH0000000000")
    fused = main._fused(DOCUMENTED[:2] + [both] + DOCUMENTED[2:], FINGERPRINTED[:2] + [both] + FINGERPRINTED[2:])
    assert fused[0] == both
    assert len(fused) == TOP_K
    assert len({key for _, key in fused}) == TOP_K


def test_the_tier_list_leads_the_fusion():
    """With the shipped weights the PubChem tier's list leads: its first guess is first, and even its tenth outranks
    the pool's second, so an answer the pool lacks is not held behind the pool's list"""
    tier = [(f"O{'C' * i}O", f"TIER{i:010d}") for i in range(TOP_K)]
    keys = [key for _, key in main._fused(DOCUMENTED, FINGERPRINTED, tier)]
    assert keys[0] == tier[0][1]
    assert keys.index(tier[9][1]) < keys.index(FINGERPRINTED[1][1]) if FINGERPRINTED[1][1] in keys else True
    assert keys[:TOP_K] == [key for _, key in tier]


def test_a_molecule_without_its_tier_list_keeps_the_pool_led_fusion():
    """A molecule whose tier window went unread (PUBCHEM_FPNET_UNTIL) or held nothing fuses its pool list at
    FPNET_WEIGHT_UNTIERED, as before the tier list led, not at the tier-led FPNET_WEIGHT"""
    assert main._pool_weight(None) == main.FPNET_WEIGHT_UNTIERED
    assert main._pool_weight([]) == main.FPNET_WEIGHT_UNTIERED
    assert main._pool_weight([("CCO", "TIER0000000000")]) == main.FPNET_WEIGHT
    keys = [key for _, key, _ in main._fused_scored(DOCUMENTED, FINGERPRINTED, None,
                                                     pool_weight=main._pool_weight(None))]
    assert keys[:3] == [key for _, key in FINGERPRINTED[:3]]


def test_fusion_alternates_equal_weights(monkeypatch):
    """At FPNET_WEIGHT 1, distinct lists interleave, the PubChem guess first on each tie"""
    monkeypatch.setattr(main, "FPNET_WEIGHT", 1.0)
    fused = main._fused(DOCUMENTED, FINGERPRINTED)
    assert fused[:4] == [DOCUMENTED[0], FINGERPRINTED[0], DOCUMENTED[1], FINGERPRINTED[1]]


MODELS = EXTERNAL / main.FPNET_MODELS[1]  # the fold-safe checkpoints, as Kaggle mounts them
FOLDS = EXTERNAL / main.FPNET_FOLDS[1] / main.FPNET_FOLDS[2]  # every train structure's identity fold


@pytest.fixture(scope="module")
def apigenin():
    """Apigenin's [M+H]+ spectrum as molecule m_0: the spectra and peaks main's FPNet ranking reads"""
    if not all((MODELS / name).is_file() for name in main.FPNET_CHECKPOINTS):
        pytest.skip(f"FPNet's checkpoints are not in {MODELS}")
    spectra = pd.DataFrame({"molecule_id": ["m_0"], "adduct": ["[M+H]+"], "precursor_mz": [APIGENIN[1] + PROTON]})
    peaks = spectra.assign(ionization_mode="positive", collision_energy_ev=[[30.0]],
                           ms2_mzs=[np.array([mz for mz, _ in APIGENIN_SPECTRUM])],
                           ms2_normalized_intensities=[np.array([level for _, level in APIGENIN_SPECTRUM])])
    return spectra, peaks


@pytest.fixture(scope="module")
def fingerprinted(apigenin):
    """main's FPNet guesses of apigenin's [M+H]+ spectrum, from the checkpoints and pool as Kaggle mounts them"""
    needed = [EXTERNAL / "casmi26-v2-pool" / "pool_fp.npy", EXTERNAL / "casmi26-pubchem-popularity-prior" / "pool_lsid.npy"]
    if not all(path.is_file() for path in needed):
        pytest.skip(f"FPNet's pool is not in {EXTERNAL}")
    return main._fingerprinted(*apigenin)["m_0"]


def test_standardized_scores_keep_fpnets_order_without_documentation(apigenin, monkeypatch):
    """Standardizing f.z over the window's best FPNET_STANDARDIZED is monotone: alone it reorders nothing"""
    monkeypatch.setattr(main, "FPNET_LEARNED", None)
    monkeypatch.setattr(main, "FPNET_RANKER", None)
    needed = [EXTERNAL / "casmi26-v2-pool" / "pool_fp.npy", EXTERNAL / "casmi26-pubchem-popularity-prior" / "pool_lsid.npy"]
    if not all(path.is_file() for path in needed):
        pytest.skip(f"FPNet's pool is not in {EXTERNAL}")
    monkeypatch.setattr(main, "FPNET_POP", 0.0)
    monkeypatch.setattr(main, "FPNET_STANDARDIZED", 0)
    raw = main._fingerprinted(*apigenin)["m_0"]
    monkeypatch.setattr(main, "FPNET_STANDARDIZED", 60)
    assert main._fingerprinted(*apigenin)["m_0"] == raw


def test_standardized_scores_let_documentation_lead(apigenin, monkeypatch):
    """With f.z standardized and a heavy FPNET_POP, the window's best-documented structure leads"""
    monkeypatch.setattr(main, "FPNET_LEARNED", None)
    monkeypatch.setattr(main, "FPNET_RANKER", None)
    needed = [EXTERNAL / "casmi26-v2-pool" / "pool_fp.npy", EXTERNAL / "casmi26-pubchem-popularity-prior" / "pool_lsid.npy"]
    if not all(path.is_file() for path in needed):
        pytest.skip(f"FPNet's pool is not in {EXTERNAL}")
    monkeypatch.setattr(main, "FPNET_STANDARDIZED", 60)
    monkeypatch.setattr(main, "FPNET_POP", 100.0)
    masses, keys, _, documentation, _ = main._pool()
    window = np.abs(masses - APIGENIN[1]) <= APIGENIN[1] * main.PUBCHEM_PPM * 1e-6
    assert main._fingerprinted(*apigenin)["m_0"][0][1] == str(keys[window][np.argmax(documentation[window])])


def test_dumped_pool_candidates_hold_the_guesses_and_their_scores(apigenin, monkeypatch):
    """With CANDIDATES collecting, _fingerprinted records the window's structures with their f.z, documentation and
    natural-product flag, its first guess the one of best score"""
    monkeypatch.setattr(main, "FPNET_LEARNED", None)
    monkeypatch.setattr(main, "FPNET_RANKER", None)
    needed = [EXTERNAL / "casmi26-v2-pool" / "pool_fp.npy", EXTERNAL / "casmi26-pubchem-popularity-prior" / "pool_np.npy"]
    if not all(path.is_file() for path in needed):
        pytest.skip(f"FPNet's pool is not in {EXTERNAL}")
    monkeypatch.setattr(main, "CANDIDATES", [])
    monkeypatch.setattr(main, "_CANDIDATE_SPLIT", "np")
    guesses = main._fingerprinted(*apigenin)["m_0"]
    rows = pd.DataFrame(main.CANDIDATES)
    assert set(rows["source"]) == {"pool"} and set(rows["split"]) == {"np"} and set(rows["molecule_id"]) == {"m_0"}
    assert {"key", "fz", "documentation", "natural"} <= set(rows.columns)
    assert rows["key"].is_unique and {key for _, key in guesses} <= set(rows["key"])
    best = rows["fz"] + main.FPNET_POP * rows["documentation"]
    assert rows["key"].iat[int(np.argmax(best))] == guesses[0][1]


def test_a_pool_structure_the_library_holds_loses_the_penalty_unless_matched(apigenin, fingerprinted, monkeypatch):
    """With FPNET_SEEN_PENALTY, FPNet's first guess yields its lead when the library holds it and it is not one of the
    molecule's matched library matches, and keeps it when it is"""
    monkeypatch.setattr(main, "FPNET_LEARNED", None)
    monkeypatch.setattr(main, "FPNET_RANKER", None)
    first = main._fingerprinted(*apigenin)["m_0"][0][1]
    monkeypatch.setattr(main, "FPNET_SEEN_PENALTY", 1e6)
    assert main._fingerprinted(*apigenin, library_keys={first}, matched={})["m_0"][0][1] != first
    assert main._fingerprinted(*apigenin, library_keys={first}, matched={"m_0": {first}})["m_0"][0][1] == first


def test_a_learned_score_of_fpnet_alone_keeps_its_order(apigenin, fingerprinted, monkeypatch):
    """FPNET_LEARNED weighing only standardized f.z ranks the pool as f.z does"""
    monkeypatch.setattr(main, "FPNET_POP", 0.0)
    monkeypatch.setattr(main, "FPNET_LEARNED", None)
    monkeypatch.setattr(main, "FPNET_RANKER", None)
    raw = main._fingerprinted(*apigenin)["m_0"]
    monkeypatch.setattr(main, "FPNET_LEARNED", (1.0, 0, 0, 0, 0, 0, 0, 0))
    monkeypatch.setattr(main, "FPNET_RANKER", None)
    assert main._fingerprinted(*apigenin)["m_0"] == raw


def test_a_learned_score_can_lift_a_confident_library_match(apigenin, fingerprinted, monkeypatch):
    """FPNET_LEARNED weighing a library match's cosine lifts the pool structure the library matches best"""
    last = fingerprinted[-1]
    scored = {"m_0": [(last[0], last[1], 0.95)]}
    monkeypatch.setattr(main, "FPNET_LEARNED", (0.1, 0, 0, 0, 10.0, 0, 0, 0))
    monkeypatch.setattr(main, "FPNET_RANKER", None)
    assert main._fingerprinted(*apigenin, library_keys={last[1]}, matched={"m_0": {last[1]}},
                               scored=scored)["m_0"][0] == last


@pytest.mark.parametrize("ranker", ["pool_ranker.txt", "pool_ranker_np.txt"])
def test_the_learned_ranker_guesses_pool_structures_and_finds_apigenin(apigenin, monkeypatch, ranker):
    """With FPNET_RANKER, the ranker's guesses are pool structures of the mass, apigenin among the first five"""
    monkeypatch.setattr(main, "FPNET_RANKER", f"turhantas/casmi26-pool-ranker/{ranker}")
    monkeypatch.setattr(main, "_RANKER", None)
    if not (EXTERNAL / "casmi26-pool-ranker" / ranker).is_file():
        pytest.skip("the pool ranker is not in data/external")
    masses, keys, _, _, _ = main._pool()
    near = {str(key) for key, mass in zip(keys, masses) if abs(mass - APIGENIN[1]) <= APIGENIN[1] * 1e-5}
    found = [key for _, key in main._fingerprinted(*apigenin)["m_0"]]
    assert 1 < len(found) <= TOP_K and set(found) <= near
    assert APIGENIN[0] in found[:5]


def test_the_pool_list_is_skipped_once_the_run_is_late(apigenin, monkeypatch):
    """Past FPNET_POOL_UNTIL seconds from the start no more pool windows are ranked: with the tier list leading, the
    pool list is what a slow machine gives up, so the run stays inside 15 minutes"""
    monkeypatch.setattr(main, "FPNET_POOL_UNTIL", 100.0)
    monkeypatch.setattr(main, "_STARTED", main.time.time() - 1000.0)
    assert main._fingerprinted(*apigenin) == {"m_0": []}


def test_natural_sources_are_unscored_fold_sources_with_natural_answers():
    """_natural_sources picks, per fold, sources past the scored ones whose answers are natural products"""
    sources = np.array([0, 0, 1, 2, 3, 4, 5, 6])
    keys = np.array(["N0", "N0", "X1", "N2", "N3", "X4", "N5", "N6"])
    folds = [np.array([0, 1, 2, 3]), np.array([4, 5, 6])]
    found = main._natural_sources(keys, sources, folds, {"N0", "N2", "N3", "N5", "N6"}, scored=1, count=2)
    assert [list(fold) for fold in found] == [[2, 3], [5, 6]]
    found = main._natural_sources(keys, sources, folds, {"N0", "N2", "N3", "N5", "N6"}, scored=1, count=2, skip=1)
    assert [list(fold) for fold in found] == [[3], [6]]


def test_the_tier_channel_is_skipped_where_the_tier_is_not_mounted(apigenin):
    """Without the tier's fingerprints (69 GB, mounted on Kaggle) the channel gives no list, so main runs locally"""
    directory = main._pubchem_dir()
    if (directory / f"{main.PUBCHEM_PARTS[0][0]}mass.npy").is_file() and (directory / "INDEX.json").is_file():
        pytest.skip("the PubChem tier is here")
    spectra, _ = apigenin
    assert main._pubchem_fingerprinted(spectra, {"m_0": np.zeros(10226, np.float32)}) == {}


def test_the_tier_channel_reads_nothing_once_out_of_time(apigenin, monkeypatch):
    """Past PUBCHEM_FPNET_UNTIL seconds the PubChem tier channel reads no more windows: those molecules get no list"""
    directory = main._pubchem_dir()
    if not (directory / f"{main.PUBCHEM_PARTS[0][0]}mass.npy").is_file() or not (directory / "INDEX.json").is_file():
        pytest.skip("the PubChem tier is not mounted here")
    spectra, _ = apigenin
    monkeypatch.setattr(main, "PUBCHEM_FPNET_UNTIL", 1e-9)
    logits = {"m_0": np.zeros(10226, np.float32)}
    assert main._pubchem_fingerprinted(spectra, logits) == {"m_0": []}


def test_single_views_average_the_merged_query_with_each_spectrum(apigenin, monkeypatch):
    """With FPNET_SINGLE_VIEWS, two spectra give half the merged query's logits and half the mean of each alone's;
    one spectrum gives its logits as before"""
    _, peaks = apigenin
    one = {"m_0": (0,)}
    plain = main._fpnet_computed(peaks, one)["m_0"]
    monkeypatch.setattr(main, "FPNET_SINGLE_VIEWS", True)
    assert main._fpnet_viewed(peaks, one)["m_0"] == pytest.approx(plain, abs=1e-5)
    second = peaks.assign(collision_energy_ev=[[60.0]], ms2_normalized_intensities=[np.array([0.2, 1.0, 0.1])])
    both = pd.concat([peaks, second], ignore_index=True)
    merged = main._fpnet_computed(both, one)["m_0"]
    alone = [main._fpnet_computed(both.iloc[[row]], one)["m_0"] for row in range(2)]
    assert main._fpnet_viewed(both, one)["m_0"] == pytest.approx((merged + np.mean(alone, axis=0)) / 2, abs=1e-4)


def test_cached_logits_cover_every_scored_molecule(apigenin, structures, tmp_path, monkeypatch):
    """_cache_logits leaves FPNet's logits of each split's molecules in FPNET_CACHE, as their runs will read them"""
    _, peaks = apigenin
    panel = set(pd.read_parquet(MODELS / "split.parquet").query("fold == 'np'")["inchikey14"])
    keys = structures.loc[~structures["inchikey14"].isin(panel), "inchikey14"].iloc[:2].to_list()
    train = pd.DataFrame({"inchikey14": keys})
    query = pd.concat([peaks.drop(columns="molecule_id")] * 2, ignore_index=True)
    monkeypatch.setattr(main, "_QUERY_PEAKS", query)
    monkeypatch.setattr(main, "FPNET_CACHE", tmp_path)
    main._cache_logits(train, np.array([0, 1]), np.array([0]), np.array([], int), [np.array([1])], [])
    stored = pickle.loads(next(tmp_path.glob("*.pickle")).read_bytes())
    assert len(stored) == 2


def test_the_ensemble_reads_the_mean_of_its_models_logits(apigenin):
    """Unless told otherwise, a molecule's logits are the mean of every model's"""
    _, peaks = apigenin
    alone = [main._fpnet_logits(peaks, {"m_0": (model,)})["m_0"] for model in range(len(main.FPNET_CHECKPOINTS))]
    assert main._fpnet_logits(peaks)["m_0"] == pytest.approx(np.mean(alone, axis=0), abs=1e-4)
    assert not np.allclose(alone[0], alone[1])


def test_cached_logits_are_the_logits_and_are_read_back(apigenin, tmp_path, monkeypatch):
    """With FPNET_CACHE, a molecule's logits for its models are computed once, kept by its train rows, and read
    back as they were computed, the models not running again"""
    _, peaks = apigenin
    peaks = peaks.set_axis([7])  # validation's peaks are indexed by train row
    fresh = main._fpnet_logits(peaks, {"m_0": (1,)})["m_0"]
    monkeypatch.setattr(main, "FPNET_CACHE", tmp_path)
    assert main._fpnet_logits(peaks, {"m_0": (1,)})["m_0"] == pytest.approx(fresh, abs=0)
    assert len(list(tmp_path.glob("*.pickle"))) == 1
    monkeypatch.setattr(main, "_fpnet", lambda: pytest.fail("the models ran again"))
    assert main._fpnet_logits(peaks, {"m_0": (1,)})["m_0"] == pytest.approx(fresh, abs=0)


@pytest.fixture(scope="module")
def structures():
    """Every train structure's InChIKey14 and identity fold"""
    if not FOLDS.is_file() or not (MODELS / "split.parquet").is_file():
        pytest.skip(f"the identity folds are not in {FOLDS}")
    return pd.read_parquet(FOLDS, columns=["inchikey14", "fold_identity"])


def test_a_train_molecule_is_ranked_by_the_model_that_never_saw_it(structures):
    """In validation, FPNet ranks a molecule with the model trained without its answer's identity fold"""
    panel = set(pd.read_parquet(MODELS / "split.parquet").query("fold == 'np'")["inchikey14"])
    rows = structures[~structures["inchikey14"].isin(panel)].groupby("fold_identity").head(2)
    spectra = pd.DataFrame({"molecule_id": [f"m_{row}" for row in rows.index], "inchikey14": rows["inchikey14"]})
    assert main._fpnet_folds(spectra) == {f"m_{row}": (int(fold),) for row, fold in rows["fold_identity"].items()}


def test_a_panel_molecule_is_ranked_by_every_model(structures):
    """No model saw the panel's natural products, so the ensemble ranks them, as it ranks test molecules"""
    key = pd.read_parquet(MODELS / "split.parquet").query("fold == 'np'")["inchikey14"].iat[0]
    spectra = pd.DataFrame({"molecule_id": ["m_0"], "inchikey14": [key]})
    assert main._fpnet_folds(spectra) == {"m_0": tuple(range(len(main.FPNET_CHECKPOINTS)))}


def test_a_molecule_without_a_fold_is_refused(structures):
    """A molecule whose answer has no identity fold could have been seen by every model"""
    with pytest.raises(KeyError):
        main._fpnet_folds(pd.DataFrame({"molecule_id": ["m_0"], "inchikey14": ["NOTATRAINKEY00"]}))


def test_fingerprinted_guesses_are_pool_structures_of_the_mass(fingerprinted):
    """FPNet ranks at most TOP_K pool structures of the molecule's mass, one per InChIKey14"""
    masses, keys, _, _, _ = main._pool()
    near = {str(key) for key, mass in zip(keys, masses) if abs(mass - APIGENIN[1]) <= APIGENIN[1] * 1e-5}
    found = [key for _, key in fingerprinted]
    assert 1 < len(found) <= TOP_K
    assert len(set(found)) == len(found)
    assert set(found) <= near


def test_fingerprinted_guesses_rank_apigenin_among_its_isomers(fingerprinted):
    """Apigenin's own fragments put it among FPNet's first five C15H10O5 guesses"""
    assert APIGENIN[0] in [key for _, key in fingerprinted][:5]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
