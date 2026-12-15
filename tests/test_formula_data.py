#!/usr/bin/env python3
"""formula_from_mass' train data: its instrument and mode groups, and test rows appended to it."""
import io
import lzma
import os
import sys

import numpy as np
import pandas as pd
import pytest

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from casmi26 import formula_from_mass as ffm
from casmi26 import pipeline as main


def _sources(tmp_path, monkeypatch, sources):
    """Packs `sources` where ffm._split reads them"""
    buffer = io.BytesIO()
    np.save(buffer, sources)
    (tmp_path / "train_sources.npy.xz").write_bytes(lzma.compress(buffer.getvalue()))
    monkeypatch.setattr(ffm, "SOURCES_PATH", tmp_path / "train_sources.npy.xz")


def test_numbers_every_instrument_and_mode_group_apart(tmp_path, monkeypatch):
    """Sixty instruments in two modes make 120 groups, each its own offset, past what int8 codes can number"""
    instruments = [f"instrument {i}" for i in range(60)]
    train = pd.DataFrame({
        "inchikey14": ["WQZGKKKJIJFFOK"] * 120, "molecular_formula": ["C6H12O6"] * 120, "adduct": ["[M+H]+"] * 120,
        "precursor_mz": 181.0707 * (1 + np.arange(120) * 2e-8), "instrument_type": instruments * 2,
        "collision_energy_ev": [[20.0]] * 120, "ingest_lib": ["a"] * 120,
        "ionization_mode": ["positive"] * 60 + ["negative"] * 60})
    train.to_parquet(tmp_path / "train.parquet")
    _sources(tmp_path, monkeypatch, np.zeros(120, np.int64))
    data = ffm._train_data(tmp_path)
    assert len(np.unique(data.offset_groups)) == 120
    assert (data.offset_groups >= 0).all() and (data.offset_groups < data.n_offset_groups).all()
    offsets = ffm._offsets(data.error, data.offset_groups, np.arange(120), data.n_offset_groups)
    np.testing.assert_allclose(offsets[data.offset_groups], data.error, atol=1e-9)


def _molecules_train(tmp_path, libraries):
    """One spectrum of each of len(libraries) molecules, from those libraries"""
    n = len(libraries)
    pd.DataFrame({
        "inchikey14": [f"K{i:013d}" for i in range(n)], "molecular_formula": ["C6H12O6"] * n,
        "adduct": ["[M+H]+"] * n, "precursor_mz": np.full(n, 181.0707), "instrument_type": ["timsTOF"] * n,
        "collision_energy_ev": [[20.0]] * n, "ingest_lib": libraries, "ionization_mode": ["positive"] * n,
    }).to_parquet(tmp_path / "train.parquet")


def test_validation_keeps_test_like_sources_apart_as_main_does(tmp_path):
    """Test-like sources get the holdout's fold and no place; every other source keeps its fold and place"""
    n = 3_000
    sources = np.arange(n)
    libraries = np.where(sources % 10 == 0, main.TEST_LIKE, "gnps")
    _molecules_train(tmp_path, ["gnps"] * n)
    without = ffm._train_data(tmp_path, sources)
    _molecules_train(tmp_path, libraries)
    data = ffm._train_data(tmp_path, sources)
    test_like = libraries == main.TEST_LIKE
    assert (data.folds[test_like] == -1).all() and (data.places[test_like] == -1).all()
    assert (data.folds[~test_like] == without.folds[~test_like]).all()
    assert (data.places[~test_like] == without.places[~test_like]).all()
    holdout, folds = main._splits(sources, np.random.default_rng(main.SEED), apart=sources[test_like])
    for fold, fold_sources in enumerate(folds):
        assert sorted(sources[data.folds == fold]) == sorted(fold_sources)


def test_validation_keeps_more_sources_apart_when_asked(tmp_path):
    """Sources asked apart, such as every source of a test-like molecule, join the holdout's fold; no other moves"""
    n = 3_000
    sources = np.arange(n)
    _molecules_train(tmp_path, ["gnps"] * n)
    without = ffm._train_data(tmp_path, sources)
    apart = sources[sources % 7 == 3]
    data = ffm._train_data(tmp_path, sources, apart=apart)
    kept = np.isin(sources, apart)
    assert (data.folds[kept] == -1).all() and (data.places[kept] == -1).all()
    assert (data.folds[~kept] == without.folds[~kept]).all() and (data.places[~kept] == without.places[~kept]).all()


def test_submissions_keep_every_train_source_in_its_fold(tmp_path):
    """With test rows appended, train's test-like sources stay in their folds: a submission learns from them all"""
    n = 3_000
    sources = np.arange(n)
    _molecules_train(tmp_path, ["gnps"] * n)
    without = ffm._train_data(tmp_path, sources)
    _molecules_train(tmp_path, np.where(sources % 10 == 0, main.TEST_LIKE, "gnps"))
    queries = pd.DataFrame({"molecule_id": ["m_1"], "adduct": ["[M+H]+"], "precursor_mz": [181.0707],
                            "instrument_type": ["timsTOF"], "collision_energy_ev": [[20.0]],
                            "ionization_mode": ["positive"]})
    data = ffm._train_data(tmp_path, sources, queries)
    assert (data.folds[:n] == without.folds).all() and (data.places[:n] == without.places).all()


def test_appends_query_rows_without_a_formula(tmp_path):
    """Test spectra join train's rows as sources of QUERY_FOLD, without a formula, train's codes unchanged"""
    train = pd.DataFrame({
        "inchikey14": ["WQZGKKKJIJFFOK", "WPYMKLBDIGXBTP"], "molecular_formula": ["C6H12O6", "C7H6O2"],
        "adduct": ["[M+H]+", "[M+Na]+"], "precursor_mz": [181.0707, 145.0260], "instrument_type": ["Orbitrap", "timsTOF"],
        "collision_energy_ev": [[20.0], [30.0]], "ingest_lib": ["a", "b"], "ionization_mode": ["positive", "positive"]})
    train.to_parquet(tmp_path / "train.parquet")
    queries = pd.DataFrame({
        "molecule_id": ["m_1", "m_1", "m_2"], "adduct": ["[M+H]+", "[M-H]-", "[M+K]+"],
        "precursor_mz": [181.0707, 179.0561, 219.0266], "instrument_type": ["timsTOF", "timsTOF", "QTOF"],
        "collision_energy_ev": [[20.0], [20.0], [40.0]], "ionization_mode": ["positive", "negative", "positive"]})
    alone = ffm._train_data(tmp_path, np.array([0, 1]))
    data = ffm._train_data(tmp_path, np.array([0, 1]), queries)
    assert (data.folds[2:] == ffm.QUERY_FOLD).all() and (data.formula_codes[2:] == -1).all()
    assert data.sources[2] == data.sources[3] != data.sources[4] and data.sources[2] > data.sources[:2].max()
    for column in ffm.CATEGORIES:
        assert (data.train[column].cat.codes.to_numpy()[:2] == alone.train[column].cat.codes.to_numpy()).all()
    np.testing.assert_allclose(data.mass[2:], [main._molecule_mass(a, mz) for a, mz in
                                               zip(queries["adduct"], queries["precursor_mz"])])
    assert data.offset_groups[2] == data.offset_groups[1]  # timsTOF positive, as train's second row


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
