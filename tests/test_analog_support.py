#!/usr/bin/env python3
"""main's cross-mass analog support of pool structures: the library of cut spectra, the search and the support."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import main
from warm_kernels import main_kernels as warm_up  # noqa: F401 (conftest.py compiles these tests' kernels with it)

EXTERNAL = Path(parent_dir) / "data" / "external"  # the datasets as Kaggle mounts them
LIBRARY = EXTERNAL / main.ANALOG_LIBRARY[1]
PROTON = 1.007276452321
APIGENIN = ("KZNIFHPLKGYRTM", 270.0528)
APIGENIN_SPECTRUM = [(153.0182, 1.0), (119.0491, 0.45), (271.0601, 0.3)]


def test_topped_rows_keep_their_largest_bins_at_unit_length():
    """Each row keeps its `keep` largest entries, renormalized; a shorter row keeps all of its own"""
    matrix = sparse.csr_matrix(np.array([[0.1, 0.5, 0.0, 0.3, 0.2], [0.0, 0.0, 2.0, 0.0, 0.0]], np.float32))
    topped = main._topped(matrix, 2).toarray()
    assert np.flatnonzero(topped[0]).tolist() == [1, 3]
    assert topped[0, 1] / topped[0, 3] == pytest.approx(0.5 / 0.3)
    assert np.linalg.norm(topped, axis=1) == pytest.approx([1.0, 1.0])
    assert np.flatnonzero(topped[1]).tolist() == [2]


@pytest.fixture(scope="module")
def library():
    if not (LIBRARY / "analog_indptr.npy").is_file():
        pytest.skip(f"The analog library is not in {LIBRARY}")
    return main._analog_library()


def test_the_library_holds_every_train_spectrum_cut_to_its_peaks(library):
    """A row per train spectrum, none with more than ANALOG_PEAKS bins, each at unit length"""
    matrix, positive, masses, keys, pool_rows = library
    rows = len(pd.read_parquet(Path(parent_dir) / "data" / "raw" / "train.parquet", columns=["adduct"]))
    assert matrix.shape[0] == len(positive) == len(masses) == len(keys) == len(pool_rows) == rows
    assert np.diff(matrix.indptr).max() <= main.ANALOG_PEAKS
    norms = np.sqrt(np.asarray(matrix[:1000].multiply(matrix[:1000]).sum(axis=1)).ravel())
    assert norms[norms > 0] == pytest.approx(1.0, rel=1e-5)


@pytest.fixture(scope="module")
def apigenin_analogs(library):
    """Apigenin's [M+H]+ spectrum's analogs among all of train"""
    spectra = pd.DataFrame({"molecule_id": ["m_0"], "adduct": ["[M+H]+"], "precursor_mz": [APIGENIN[1] + PROTON],
                            "ionization_mode": ["positive"]})
    peaks = pa_peaks([mz for mz, _ in APIGENIN_SPECTRUM], [level for _, level in APIGENIN_SPECTRUM])
    queries = main._vectors(peaks)
    return main._spectral_analogs(spectra, queries, np.arange(library[0].shape[0]))


def pa_peaks(mzs, levels):
    import pyarrow as pa
    return pa.table({"ms2_mzs": [mzs], "ms2_normalized_intensities": [levels]})


def test_analogs_differ_in_mass_and_share_the_polarity(library, apigenin_analogs):
    """Every analog is a pool structure whose spectrum's molecule is 1-200 Da off apigenin's, at most
    ANALOG_STRUCTURES of them, best first, each at least ANALOG_COSINE"""
    _, _, _, _, pool_rows = library
    rows, cosines, packed = apigenin_analogs["m_0"]
    assert 0 < len(rows) <= main.ANALOG_STRUCTURES
    fingerprints = np.load(EXTERNAL / "casmi26-v2-pool" / "pool_fp.npy", mmap_mode="r")
    assert np.array_equal(packed, np.asarray(fingerprints[rows]))  # each analog's packed fingerprint, row for row
    assert (np.diff(cosines) <= 0).all() and cosines.min() >= main.ANALOG_COSINE
    meta = pd.read_parquet(EXTERNAL / "casmi26-v2-pool" / "pool_meta.parquet", columns=["mass"])
    shift = np.abs(meta["mass"].to_numpy()[rows] - APIGENIN[1])
    assert (shift >= main.ANALOG_SHIFT[0] - 0.01).all() and (shift <= main.ANALOG_SHIFT[1] + 0.01).all()


def test_the_search_reports_how_many_molecules_found_analogs(library, capsys):
    """_spectral_analogs reports its count itself, from the triples it returns"""
    spectra = pd.DataFrame({"molecule_id": ["m_0"], "adduct": ["[M+H]+"], "precursor_mz": [APIGENIN[1] + PROTON],
                            "ionization_mode": ["positive"]})
    queries = main._vectors(pa_peaks([mz for mz, _ in APIGENIN_SPECTRUM], [level for _, level in APIGENIN_SPECTRUM]))
    found = main._spectral_analogs(spectra, queries, np.arange(library[0].shape[0]))
    assert all(len(value) == 3 for value in found.values())
    assert "Found 1 molecules' spectral analogs" in capsys.readouterr().out.replace("\n", " ")


def test_a_held_out_library_gives_no_analogs(library):
    """Analogs come only from the library rows allowed"""
    spectra = pd.DataFrame({"molecule_id": ["m_0"], "adduct": ["[M+H]+"], "precursor_mz": [APIGENIN[1] + PROTON],
                            "ionization_mode": ["positive"]})
    queries = main._vectors(pa_peaks([mz for mz, _ in APIGENIN_SPECTRUM], [level for _, level in APIGENIN_SPECTRUM]))
    assert len(main._spectral_analogs(spectra, queries, np.zeros(0, np.int64))["m_0"][0]) == 0


def test_an_analog_supports_itself_by_its_cosine_cubed(library, apigenin_analogs):
    """A structure that is an analog has support of at least that analog's cosine cubed (Tanimoto 1)"""
    rows, cosines, packed = apigenin_analogs["m_0"]
    bits = np.unpackbits(packed[:3], axis=1).astype(np.float32)
    support = main._analog_support(bits, cosines, packed)
    assert support == pytest.approx(cosines[:3].astype(np.float64) ** 3)


def test_support_lifts_the_structure_most_like_the_analogs(library, monkeypatch):
    """With a heavy FPNET_SUPPORT, apigenin's spectrum's first pool guess is the window structure best supported"""
    models = EXTERNAL / "casmi26-fold-safe-fpnet"
    if not all((models / name).is_file() for name in main.FPNET_CHECKPOINTS):
        pytest.skip(f"FPNet's checkpoints are not in {models}")
    spectra = pd.DataFrame({"molecule_id": ["m_0"], "adduct": ["[M+H]+"], "precursor_mz": [APIGENIN[1] + PROTON]})
    peaks = spectra.assign(ionization_mode="positive", collision_energy_ev=[[30.0]],
                           ms2_mzs=[np.array([mz for mz, _ in APIGENIN_SPECTRUM])],
                           ms2_normalized_intensities=[np.array([level for _, level in APIGENIN_SPECTRUM])])
    queries = main._vectors(pa_peaks([mz for mz, _ in APIGENIN_SPECTRUM], [level for _, level in APIGENIN_SPECTRUM]))
    analogs = main._spectral_analogs(peaks, queries, np.arange(library[0].shape[0]))
    monkeypatch.setattr(main, "FPNET_SUPPORT", 0.0)
    plain = main._fingerprinted(spectra, peaks, analogs=analogs)["m_0"]
    monkeypatch.setattr(main, "FPNET_SUPPORT", 1000.0)
    lifted = main._fingerprinted(spectra, peaks, analogs=analogs)["m_0"]
    masses, keys, _, _, fingerprints = main._pool()
    window = np.flatnonzero(np.abs(masses - APIGENIN[1]) <= APIGENIN[1] * main.PUBCHEM_PPM * 1e-6)
    row_of = {}
    for row in window:
        row_of.setdefault(str(keys[row]), row)
    rows = np.array([row_of[key] for _, key in plain + lifted[:1]])
    bits = np.unpackbits(np.asarray(fingerprints[rows]), axis=1).astype(np.float32)
    support = main._analog_support(bits, *analogs["m_0"][1:])
    assert support[-1] >= support[:-1].max() > 0  # the lifted first guess is supported best, plain ones included
    assert lifted != plain


def _apigenin_inputs():
    spectra = pd.DataFrame({"molecule_id": ["m_0"], "adduct": ["[M+H]+"], "precursor_mz": [APIGENIN[1] + PROTON]})
    peaks = spectra.assign(ionization_mode="positive", collision_energy_ev=[[30.0]],
                           ms2_mzs=[np.array([mz for mz, _ in APIGENIN_SPECTRUM])],
                           ms2_normalized_intensities=[np.array([level for _, level in APIGENIN_SPECTRUM])])
    measured = {"m_0": [(peaks["ms2_mzs"].iat[0], peaks["ms2_normalized_intensities"].iat[0], "[M+H]+", "positive")]}
    return spectra, peaks, measured


def test_fragments_lift_the_structure_whose_fragments_explain_the_spectrum(monkeypatch):
    """With a heavy FPNET_FRAGMENT, apigenin's spectrum's first pool guess is a scored structure explaining it best"""
    models = EXTERNAL / "casmi26-fold-safe-fpnet"
    if not all((models / name).is_file() for name in main.FPNET_CHECKPOINTS):
        pytest.skip(f"FPNet's checkpoints are not in {models}")
    spectra, peaks, measured = _apigenin_inputs()
    monkeypatch.setattr(main, "FPNET_SUPPORT", 0.0)
    monkeypatch.setattr(main, "FPNET_FRAGMENT", 0.0)
    plain = main._fingerprinted(spectra, peaks, measured=measured)["m_0"]
    monkeypatch.setattr(main, "FPNET_FRAGMENT", 1000.0)
    lifted = main._fingerprinted(spectra, peaks, measured=measured)["m_0"]
    scores = main._fragment_scores(measured["m_0"], [smiles for smiles, _ in plain + lifted[:1]])
    assert scores[-1] >= max(score for score in scores[:-1] if score is not None) > 0
    assert lifted != plain


def test_fragments_are_left_out_once_the_run_is_late(monkeypatch):
    """Past FPNET_FRAGMENT_UNTIL seconds from the start, the pool list ranks as without fragments"""
    models = EXTERNAL / "casmi26-fold-safe-fpnet"
    if not all((models / name).is_file() for name in main.FPNET_CHECKPOINTS):
        pytest.skip(f"FPNet's checkpoints are not in {models}")
    spectra, peaks, measured = _apigenin_inputs()
    monkeypatch.setattr(main, "FPNET_SUPPORT", 0.0)
    monkeypatch.setattr(main, "FPNET_FRAGMENT", 0.0)
    plain = main._fingerprinted(spectra, peaks, measured=measured)["m_0"]
    monkeypatch.setattr(main, "FPNET_FRAGMENT", 1000.0)
    monkeypatch.setattr(main, "FPNET_FRAGMENT_UNTIL", -1.0)
    assert main._fingerprinted(spectra, peaks, measured=measured)["m_0"] == plain


def _unit(bins, levels):
    """One spectrum as main's _vectors makes it, from its bins and intensities: square roots at unit length"""
    data = np.sqrt(np.asarray(levels, np.float32))
    return sparse.csr_matrix((data / np.linalg.norm(data), np.asarray(bins), [0, len(bins)]), shape=(1, main.N_BINS))


def test_the_modified_similarity_credits_fragments_shifted_by_the_mass_difference(monkeypatch):
    """An analog 14.016 Da lighter whose heaviest fragment carries the difference: the modified similarity pairs it
    with the query's shifted fragment, the plain cosine cannot, and a shift the wrong way pairs nothing more"""
    analog = _unit([10000, 20000, 30000], [1.0, 0.5, 0.5])
    query = _unit([10000, 20000, 31402], [1.0, 0.5, 0.5])  # its third fragment 14.016 Da heavier
    matrix, queries = sparse.vstack([analog]).tocsr(), sparse.vstack([query]).tocsr()
    rows, columns = np.array([0]), np.array([0])
    plain = np.asarray((matrix @ queries.T).toarray()).ravel()
    monkeypatch.setattr(main, "ANALOG_SIMILARITY", "cosine")
    assert main._analog_similarities(matrix, queries, rows, columns, plain, np.array([14.016])) == pytest.approx(plain)
    monkeypatch.setattr(main, "ANALOG_SIMILARITY", "modified")
    modified = main._analog_similarities(matrix, queries, rows, columns, plain, np.array([14.016]))
    assert plain[0] == pytest.approx(0.75, rel=1e-4)  # the shared fragments' 1.5 of 2.0 intensity
    assert modified[0] == pytest.approx(1.0, rel=1e-5) and modified[0] > plain[0]
    wrong = main._analog_similarities(matrix, queries, rows, columns, plain, np.array([-14.016]))
    assert wrong[0] == pytest.approx(plain[0], rel=1e-5)


def test_modified_analogs_are_kept_by_their_modified_similarity(library, monkeypatch):
    """Under the modified similarity, apigenin's analogs come best first, each at least ANALOG_COSINE, at most
    ANALOG_STRUCTURES, 1-200 Da off, and none is lost that the plain cosine finds at 0.9 or more"""
    spectra = pd.DataFrame({"molecule_id": ["m_0"], "adduct": ["[M+H]+"], "precursor_mz": [APIGENIN[1] + PROTON],
                            "ionization_mode": ["positive"]})
    queries = main._vectors(pa_peaks([mz for mz, _ in APIGENIN_SPECTRUM], [level for _, level in APIGENIN_SPECTRUM]))
    monkeypatch.setattr(main, "ANALOG_SIMILARITY", "cosine")
    plain_rows, plain_cosines, _ = main._spectral_analogs(spectra, queries, np.arange(library[0].shape[0]))["m_0"]
    monkeypatch.setattr(main, "ANALOG_SIMILARITY", "modified")
    rows, similarities, packed = main._spectral_analogs(spectra, queries, np.arange(library[0].shape[0]))["m_0"]
    assert 0 < len(rows) <= main.ANALOG_STRUCTURES and len(packed) == len(rows)
    assert (np.diff(similarities) <= 0).all() and similarities.min() >= main.ANALOG_COSINE
    meta = pd.read_parquet(EXTERNAL / "casmi26-v2-pool" / "pool_meta.parquet", columns=["mass"])
    shift = np.abs(meta["mass"].to_numpy()[rows] - APIGENIN[1])
    assert (shift >= main.ANALOG_SHIFT[0] - 0.01).all() and (shift <= main.ANALOG_SHIFT[1] + 0.01).all()
    assert set(plain_rows[plain_cosines >= 0.9]) <= set(rows) or len(rows) == main.ANALOG_STRUCTURES


def test_a_late_search_keeps_the_plain_cosine_and_l6s_weights(library, monkeypatch):
    """Past ANALOG_MODIFIED_UNTIL, a modified search gives the plain cosine's analogs and the pool list L6's weights,
    which were learned with them; in time, its own analogs and FPNET_LEARNED's"""
    spectra = pd.DataFrame({"molecule_id": ["m_0"], "adduct": ["[M+H]+"], "precursor_mz": [APIGENIN[1] + PROTON],
                            "ionization_mode": ["positive"]})
    queries = main._vectors(pa_peaks([mz for mz, _ in APIGENIN_SPECTRUM], [level for _, level in APIGENIN_SPECTRUM]))
    allowed = np.arange(library[0].shape[0])
    monkeypatch.setattr(main, "ANALOG_SIMILARITY", "cosine")
    plain = main._spectral_analogs(spectra, queries, allowed)["m_0"]
    monkeypatch.setattr(main, "ANALOG_SIMILARITY", "modified")
    monkeypatch.setattr(main, "ANALOG_MODIFIED_UNTIL", -1.0)
    late = main._spectral_analogs(spectra, queries, allowed)["m_0"]
    assert all(np.array_equal(a, b) for a, b in zip(late, plain))
    assert main._pool_weights() == main.PLAIN_WEIGHTS
    monkeypatch.setattr(main, "ANALOG_MODIFIED_UNTIL", None)
    modified = main._spectral_analogs(spectra, queries, allowed)["m_0"]
    assert main._pool_weights() == (main.FPNET_LEARNED, main.FPNET_SUPPORT, main.FPNET_FRAGMENT)
    assert not all(len(a) == len(b) and np.array_equal(a, b) for a, b in zip(modified, plain))


def test_a_prefetched_pool_equals_a_memory_mapped_one(monkeypatch):
    """_prefetched_pool reads the pool in a thread, its fingerprints into memory; the next _pool waits for it and
    serves what a memory-mapped read gives"""
    if not (EXTERNAL / "casmi26-v2-pool" / "pool_fp.npy").is_file():
        pytest.skip("the pool is not in data/external")
    monkeypatch.setattr(main, "_POOL", None)
    mapped = main._pool()
    monkeypatch.setattr(main, "_POOL", None)
    thread = main._prefetched_pool()
    assert thread is not None
    loaded = main._pool()
    thread.join()
    assert not isinstance(loaded[4], np.memmap) and isinstance(mapped[4], np.memmap)
    assert all(np.array_equal(a, b) for a, b in zip(loaded[:4], mapped[:4]))
    rows = np.linspace(0, len(loaded[4]) - 1, 2000).astype(int)
    assert np.array_equal(loaded[4][rows], np.asarray(mapped[4][rows]))
    assert main._pool() is loaded
    monkeypatch.setattr(main, "POOL_PREFETCH", False)
    assert main._prefetched_pool() is None


def test_a_late_search_compares_no_more_library_rows(library, monkeypatch):
    """Past ANALOG_SEARCH_UNTIL seconds from the start the search compares no more library rows: no analogs at all once
    it is late from the first chunk, and every molecule still has its (empty) entry"""
    spectra = pd.DataFrame({"molecule_id": ["m_0"], "adduct": ["[M+H]+"], "precursor_mz": [APIGENIN[1] + PROTON],
                            "ionization_mode": ["positive"]})
    queries = main._vectors(pa_peaks([mz for mz, _ in APIGENIN_SPECTRUM], [level for _, level in APIGENIN_SPECTRUM]))
    monkeypatch.setattr(main, "ANALOG_SEARCH_UNTIL", None)
    assert len(main._spectral_analogs(spectra, queries, np.arange(library[0].shape[0]))["m_0"][0]) > 0
    monkeypatch.setattr(main, "ANALOG_SEARCH_UNTIL", -1.0)
    late = main._spectral_analogs(spectra, queries, np.arange(library[0].shape[0]))
    assert list(late) == ["m_0"] and len(late["m_0"][0]) == 0
