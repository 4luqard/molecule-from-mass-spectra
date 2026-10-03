#!/usr/bin/env python3
import pytest
import pyarrow as pa
import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from main import _deisotoped

# [M+H]+ MS/MS spectra as {fragment m/z: intensity relative to the base peak}
APIGENIN_SPECTRUM = {119.0491: 0.45, 153.0182: 1.0, 271.0601: 0.3}
APIGENIN_HIGH_ENERGY = {119.0491: 0.45, 153.0182: 1.0}  # its precursor all fragmented
APIGENIN_WITH_ISOTOPES = {  # with each fragment's peak of one 13C atom, and the precursor's of two
    119.0491: 0.45, 120.0525: 0.039, 153.0182: 1.0, 154.0216: 0.076, 271.0601: 0.3, 272.0635: 0.049, 273.0668: 0.006,
}
GENISTEIN_SPECTRUM = {153.0182: 0.35, 215.0703: 1.0, 271.0601: 0.6}
GENISTEIN_WITH_COINCIDENCE = {  # with a fragment 1.0034 Da over its base peak, too intense for a 13C peak
    153.0182: 0.35, 215.0703: 1.0, 216.0737: 0.4, 271.0601: 0.6,
}
TRIAZOLE_FRAGMENTS = {102.0464: 0.1745, 103.0542: 0.0092}  # train's C10H8ClN3O2 [M+H]+ fragments an H atom apart
UNPAIRED_SPECTRUM = {154.0216: 0.076, 215.0703: 1.0}  # whose lightest peak is a 13C atom over apigenin's base peak


def _peaks(spectra):
    """Peaks table, typed as main reads it, of spectra given as {fragment m/z: intensity}"""
    return pa.table({
        "ms2_mzs": [list(spectrum) for spectrum in spectra],
        "ms2_normalized_intensities": [list(spectrum.values()) for spectrum in spectra],
    })


def _spectra(peaks):
    """Spectra as {fragment m/z: intensity} of a peaks table"""
    return [
        dict(zip(mzs, intensities))
        for mzs, intensities in zip(peaks["ms2_mzs"].to_pylist(), peaks["ms2_normalized_intensities"].to_pylist())
    ]


def test_drops_isotope_peaks():
    """Apigenin keeps one peak per fragment once their 13C peaks, the precursor's second one included, are dropped"""
    assert _spectra(_deisotoped(_peaks([APIGENIN_WITH_ISOTOPES]))) == [APIGENIN_SPECTRUM]


def test_keeps_fragments_a_hydrogen_apart():
    """Fragments 1.0078 Da apart, an H atom rather than a 13C atom's 1.0034 Da, both stay"""
    assert _spectra(_deisotoped(_peaks([TRIAZOLE_FRAGMENTS]))) == [TRIAZOLE_FRAGMENTS]


def test_keeps_peaks_too_intense_for_isotopes():
    """A fragment 1.0034 Da over another stays when no carbons its mass can hold would make a 13C peak that intense"""
    assert _spectra(_deisotoped(_peaks([GENISTEIN_WITH_COINCIDENCE]))) == [GENISTEIN_WITH_COINCIDENCE]


def test_deisotopes_each_spectrum_on_its_own():
    """A peak stays though the spectrum before ends a 13C atom under it, as only a spectrum's own peaks have isotopes"""
    spectra = [APIGENIN_HIGH_ENERGY, UNPAIRED_SPECTRUM]
    assert _spectra(_deisotoped(_peaks(spectra))) == spectra


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
