#!/usr/bin/env python3
import pytest
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from main import _train_vectors, _vectors

# [M+H]+ MS/MS spectra as {fragment m/z: intensity relative to the base peak}
APIGENIN_SPECTRUM = {119.0491: 0.45, 153.0182: 1.0, 271.0601: 0.3}
APIGENIN_LOW_ENERGY = {153.0182: 0.2, 271.0601: 1.0}
GENISTEIN_SPECTRUM = {153.0182: 0.35, 215.0703: 1.0, 271.0601: 0.6}
BAICALEIN_SPECTRUM = {123.0077: 1.0, 253.0495: 0.4, 271.0601: 0.2}
CREATININE_SPECTRUM = {44.0495: 0.6, 86.0713: 1.0, 114.0662: 0.4}
APIGENIN_WITH_ISOTOPES = {  # with each fragment's peak of one 13C atom, and the precursor's of two
    119.0491: 0.45, 120.0525: 0.039, 153.0182: 1.0, 154.0216: 0.076, 271.0601: 0.3, 272.0635: 0.049, 273.0668: 0.006,
}


def _peaks(spectra):
    """Peaks table, typed as main reads it, of spectra given as {fragment m/z: intensity}"""
    return pa.table({
        "ms2_mzs": [list(spectrum) for spectrum in spectra],
        "ms2_normalized_intensities": [list(spectrum.values()) for spectrum in spectra],
    })


def _write_train(data_dir, spectra):
    """Writes the spectra as data_dir's train.parquet, in row groups of 2 as Kaggle's comes in row groups"""
    data_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(_peaks(spectra), data_dir / "train.parquet", row_group_size=2)
    return data_dir


def test_reads_back_the_embedded_spectra(tmp_path):
    """Rows picked from the store embed as their spectra do on their own"""
    spectra = [APIGENIN_SPECTRUM, GENISTEIN_SPECTRUM, BAICALEIN_SPECTRUM, CREATININE_SPECTRUM, APIGENIN_LOW_ENERGY]
    row_vectors = _train_vectors(_write_train(tmp_path / "data" / "raw", spectra))
    expected = _vectors(_peaks([GENISTEIN_SPECTRUM, CREATININE_SPECTRUM, APIGENIN_LOW_ENERGY]))
    assert np.array_equal(row_vectors(np.array([1, 3, 4])).toarray(), expected.toarray())


def test_rebuilds_for_new_train_data(tmp_path):
    """Once train.parquet is downloaded anew, rows come from the new spectra, not the stored old ones"""
    data_dir = _write_train(tmp_path / "data" / "raw", [APIGENIN_SPECTRUM, GENISTEIN_SPECTRUM])
    _train_vectors(data_dir)
    new_spectra = [BAICALEIN_SPECTRUM, CREATININE_SPECTRUM, APIGENIN_LOW_ENERGY]
    row_vectors = _train_vectors(_write_train(data_dir, new_spectra))
    assert np.array_equal(row_vectors(np.array([0, 1, 2])).toarray(), _vectors(_peaks(new_spectra)).toarray())


def test_stores_spectra_deisotoped(tmp_path):
    """Rows picked from the store embed as their spectra do without their 13C isotope peaks"""
    spectra = [GENISTEIN_SPECTRUM, APIGENIN_WITH_ISOTOPES, CREATININE_SPECTRUM]
    row_vectors = _train_vectors(_write_train(tmp_path / "data" / "raw", spectra))
    expected = _vectors(_peaks([APIGENIN_SPECTRUM, CREATININE_SPECTRUM]))
    assert np.array_equal(row_vectors(np.array([1, 2])).toarray(), expected.toarray())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
