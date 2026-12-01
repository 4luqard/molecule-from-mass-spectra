"""The warm_up of the test modules that reach main's and spectral_features' numba kernels (tests/conftest.py runs it once,
before the first test): it calls each kernel as the pipeline does, on two spectra, so that it is compiled, or read from
numba's cache, before any test is timed. The kernels cache their compiled code on disk, so this takes some 10 s once
after main.py or spectral_features.py changes, which the first test to call each kernel would otherwise take."""
import numpy as np
import pyarrow as pa

import main
from spectral_features import modified_cosines

SPECTRA = ({119.0491: 0.45, 153.0182: 1.0, 271.0601: 0.3}, {133.0648: 0.4, 153.0182: 1.0, 285.0757: 0.3})


def main_kernels():
    """main's spectral kernels (transfer, dot products, top bins, modified cosines) and its fragmenting ones"""
    vectors = main._vectors(pa.table({"ms2_mzs": [list(spectrum) for spectrum in SPECTRA],
                                      "ms2_normalized_intensities": [list(spectrum.values()) for spectrum in SPECTRA]}))
    shift = main._mass_shift(("methyl", 1))
    moved = main._transferred(vectors, shift)
    main._dots(moved, vectors, np.array([0], np.int64), np.array([1], np.int64))
    main._topped(vectors, 2)
    modified_cosines(vectors, vectors, [0], [1], [shift])
    main._fragment_masses("CCO")
