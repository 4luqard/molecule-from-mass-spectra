#!/usr/bin/env python3
import pytest
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from main import _streamed_vectors, _vectors

# [M+H]+ MS/MS spectra as {fragment m/z: intensity relative to the base peak}
APIGENIN_SPECTRUM = {119.0491: 0.45, 153.0182: 1.0, 271.0601: 0.3}
APIGENIN_WITH_ISOTOPES = {  # with each fragment's peak of one 13C atom, and the precursor's of two
    119.0491: 0.45, 120.0525: 0.039, 153.0182: 1.0, 154.0216: 0.076, 271.0601: 0.3, 272.0635: 0.049, 273.0668: 0.006,
}
GENISTEIN_SPECTRUM = {153.0182: 0.35, 215.0703: 1.0, 271.0601: 0.6}
CREATININE_SPECTRUM = {44.0495: 0.6, 86.0713: 1.0, 114.0662: 0.4}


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


def test_streams_spectra_deisotoped(tmp_path):
    """Rows streamed from train.parquet, as on Kaggle, embed as their spectra do without their 13C isotope peaks"""
    data_dir = _write_train(tmp_path, [GENISTEIN_SPECTRUM, APIGENIN_WITH_ISOTOPES, CREATININE_SPECTRUM])
    expected = _vectors(_peaks([APIGENIN_SPECTRUM, CREATININE_SPECTRUM]))
    assert np.array_equal(_streamed_vectors(data_dir, np.array([1, 2])).toarray(), expected.toarray())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
