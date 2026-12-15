#!/usr/bin/env python3
import pytest
import pandas as pd
from functools import partial
import pyarrow as pa
import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from casmi26.pipeline import _row_vectors, _sources

APIGENIN = "KZNIFHPLKGYRTM"
GENISTEIN = "TZBJGXHYKVUXJN"

# [M+H]+ MS/MS spectra as {fragment m/z: intensity relative to the base peak}
APIGENIN_SPECTRUM = {119.0491: 0.45, 153.0182: 1.0, 271.0601: 0.3}
APIGENIN_LOW_ENERGY = {153.0182: 0.2, 271.0601: 1.0}
APIGENIN_HIGH_ENERGY = {65.0386: 0.5, 91.0542: 1.0, 119.0491: 0.3}
GENISTEIN_SPECTRUM = {153.0182: 0.35, 215.0703: 1.0, 271.0601: 0.6}


def _peaks(spectra):
    """Peaks table, typed as main reads it, of spectra given as {fragment m/z: intensity}"""
    return pa.table({
        "ms2_mzs": [list(spectrum) for spectrum in spectra],
        "ms2_normalized_intensities": [list(spectrum.values()) for spectrum in spectra],
    })


def _sourced(*rows):
    """Sources, exactly as main finds them, of train spectra given as (inchikey14, ingest_lib, spectrum) rows"""
    molecules = pd.Series([molecule for molecule, _, _ in rows], dtype="category")
    libraries = pd.Series([library for _, library, _ in rows], dtype="category")
    row_vectors = partial(_row_vectors, [_peaks([spectrum for _, _, spectrum in rows])])
    return _sources(molecules, libraries, row_vectors).tolist()


def test_one_library_one_source():
    """Apigenin's spectra from one library share a source"""
    sources = _sourced((APIGENIN, "gnps", APIGENIN_SPECTRUM), (APIGENIN, "gnps", APIGENIN_HIGH_ENERGY))
    assert sources[0] == sources[1]


def test_independent_measurements_stay_apart():
    """Apigenin measured differently by two libraries is two sources"""
    sources = _sourced((APIGENIN, "gnps", APIGENIN_SPECTRUM), (APIGENIN, "pluskal_ms2", APIGENIN_LOW_ENERGY))
    assert sources[0] != sources[1]


def test_copies_merge_libraries():
    """MoNA's copy of a MassBank apigenin spectrum puts both libraries' apigenin spectra in one source"""
    sources = _sourced(
        (APIGENIN, "massbank", APIGENIN_SPECTRUM),
        (APIGENIN, "massbank", APIGENIN_HIGH_ENERGY),
        (APIGENIN, "mona", APIGENIN_SPECTRUM),
    )
    assert sources[0] == sources[1] == sources[2]


def test_other_molecules_never_merge():
    """Genistein stays apart from apigenin even where one of its spectra matches apigenin's exactly"""
    sources = _sourced(
        (APIGENIN, "massbank", APIGENIN_SPECTRUM),
        (APIGENIN, "gnps", APIGENIN_HIGH_ENERGY),
        (GENISTEIN, "mona", APIGENIN_SPECTRUM),
        (GENISTEIN, "gnps", GENISTEIN_SPECTRUM),
    )
    assert sources[0] != sources[2]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
