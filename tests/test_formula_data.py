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

import formula_from_mass as ffm
import main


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
