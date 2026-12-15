#!/usr/bin/env python3
import pytest
import numpy as np
import pyarrow as pa
import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from casmi26.pipeline import _row_vectors, _vectors

# [M+H]+ MS/MS spectra as {fragment m/z: intensity relative to the base peak}
APIGENIN_SPECTRUM = {119.0491: 0.45, 153.0182: 1.0, 271.0601: 0.3}
APIGENIN_LOW_ENERGY = {153.0182: 0.2, 271.0601: 1.0}
GENISTEIN_SPECTRUM = {153.0182: 0.35, 215.0703: 1.0, 271.0601: 0.6}
BAICALEIN_SPECTRUM = {123.0077: 1.0, 253.0495: 0.4, 271.0601: 0.2}
CREATININE_SPECTRUM = {44.0495: 0.6, 86.0713: 1.0, 114.0662: 0.4}


def _peaks(spectra):
    """Peaks table, typed as main reads it, of spectra given as {fragment m/z: intensity}"""
    return pa.table({
        "ms2_mzs": [list(spectrum) for spectrum in spectra],
        "ms2_normalized_intensities": [list(spectrum.values()) for spectrum in spectra],
    })


def test_embeds_rows_across_row_groups():
    """Rows picked from two row groups embed as their spectra do on their own"""
    spectra = [APIGENIN_SPECTRUM, GENISTEIN_SPECTRUM, BAICALEIN_SPECTRUM, CREATININE_SPECTRUM, APIGENIN_LOW_ENERGY]
    embedded = _row_vectors([_peaks(spectra[:3]), _peaks(spectra[3:])], np.array([1, 3, 4]))
    expected = _vectors(_peaks([GENISTEIN_SPECTRUM, CREATININE_SPECTRUM, APIGENIN_LOW_ENERGY]))
    assert np.array_equal(embedded.toarray(), expected.toarray())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
