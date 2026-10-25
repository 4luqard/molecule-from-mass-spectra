#!/usr/bin/env python3
"""formula_from_mass' train data: its instrument and mode groups."""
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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
