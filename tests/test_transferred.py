#!/usr/bin/env python3
import pytest
import numpy as np
import pyarrow as pa
import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from main import BIN_WIDTH, _mass_shift, _transferred, _vectors
from warm_kernels import main_kernels as warm_up  # noqa: F401 (conftest.py compiles these tests' kernels with it)

# [M+H]+ MS/MS spectra as {fragment m/z: intensity relative to the base peak}
APIGENIN_SPECTRUM = {119.0491: 0.45, 153.0182: 1.0, 271.0601: 0.3}
ACACETIN_SPECTRUM = {133.0648: 0.4, 153.0182: 1.0, 285.0757: 0.3}  # apigenin's A ring, and its B ring with a methyl


def _peaks(spectra):
    """Peaks table, typed as main reads it, of spectra given as {fragment m/z: intensity}"""
    return pa.table({
        "ms2_mzs": [list(spectrum) for spectrum in spectra],
        "ms2_normalized_intensities": [list(spectrum.values()) for spectrum in spectra],
    })


@pytest.mark.parametrize("sign", [1, -1])
def test_moves_half_of_each_peak_by_the_modification(sign):
    """Methyl analogs, gaining or losing one, keep half of each of apigenin's peaks in place and move half by a
    methyl's mass, shared by the two bins the moved bin overlaps as much as it overlaps each"""
    shift = _mass_shift(("methyl", sign))
    offset, fraction = divmod(shift / BIN_WIDTH, 1)
    expected = {}
    for mz, intensity in APIGENIN_SPECTRUM.items():
        moved = (mz // BIN_WIDTH + offset + 0.5) * BIN_WIDTH  # the middle of the lower bin the moved bin overlaps
        expected[mz] = intensity / 2
        expected[moved] = intensity / 2 * (1 - fraction)
        expected[moved + BIN_WIDTH] = intensity / 2 * fraction
    transferred = _transferred(_vectors(_peaks([APIGENIN_SPECTRUM])), shift)
    assert abs(transferred - _vectors(_peaks([expected]))).max() < 1e-6


def test_moves_a_spectrum_toward_its_analogs():
    """Apigenin's spectrum moved a methyl up is more like that of acacetin, its 4'-methyl ether, than as it is"""
    apigenin, acacetin = _vectors(_peaks([APIGENIN_SPECTRUM])), _vectors(_peaks([ACACETIN_SPECTRUM]))
    transferred = _transferred(apigenin, _mass_shift(("methyl", 1)))
    assert (transferred @ acacetin.T)[0, 0] > (apigenin @ acacetin.T)[0, 0]


def test_keeps_spectra_with_no_shift():
    """Molecules guessed as they are keep their own spectra, exactly"""
    vectors = _vectors(_peaks([APIGENIN_SPECTRUM, ACACETIN_SPECTRUM]))
    assert np.array_equal(_transferred(vectors, _mass_shift(None)).toarray(), vectors.toarray())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
