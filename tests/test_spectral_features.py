#!/usr/bin/env python3
import os
import sys

import numpy as np
import pytest
from scipy import sparse

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from spectral_features import modified_cosines
from warm_kernels import main_kernels as warm_up  # noqa: F401 (conftest.py compiles these tests' kernels with it)


def _vectors(spectra):
    """The stored square-root, unit-norm vectors for {m/z: intensity} spectra."""
    data, indices, indptr = [], [], [0]
    for spectrum in spectra:
        for mz, intensity in sorted(spectrum.items()):
            indices.append(int(mz / 0.01))
            data.append(np.sqrt(intensity))
        indptr.append(len(data))
    vectors = sparse.csr_matrix(
        (np.asarray(data, dtype=np.float32), indices, indptr), shape=(len(spectra), 50_000),
    )
    vectors.sum_duplicates()
    norms = sparse.linalg.norm(vectors, axis=1)
    vectors.data /= np.repeat(norms, np.diff(vectors.indptr))
    return vectors


def _score(reference, query, shift):
    return modified_cosines(_vectors([reference]), _vectors([query]), [0], [0], [shift])[0]


def test_combines_unchanged_and_shifted_fragments():
    """An added oxygen shifts one fragment while another stays unchanged."""
    reference = {119.0491: 0.45, 153.0182: 1.0}
    query = {119.0491: 0.45, 169.0131: 1.0}
    assert _score(reference, query, 15.994915) == pytest.approx(1.0)
    assert _score(reference, query, 0) == pytest.approx(0.45 / 1.45)


def test_does_not_count_one_reference_peak_twice():
    """A reference peak matching both alignments supplies only its better match."""
    reference = {100.0: 1.0}
    query = {100.0: 0.25, 116.0: 1.0}
    assert _score(reference, query, 16.0) == pytest.approx(1 / np.sqrt(1.25))


def test_does_not_count_one_query_peak_twice():
    """Direct and shifted reference peaks compete for a single query peak."""
    reference = {100.0: 1.0, 116.0: 0.25}
    query = {116.0: 1.0}
    assert _score(reference, query, 16.0) == pytest.approx(1 / np.sqrt(1.25))


def test_zero_shift_matches_exact_bin_cosine():
    """Zero shift uses exact isolated bins once, as ordinary cosine does."""
    reference = _vectors([{119.0491: 0.45, 153.0182: 1.0, 271.0601: 0.3}])
    query = _vectors([{153.0182: 0.35, 215.0703: 1.0, 271.0601: 0.6}])
    score = modified_cosines(reference, query, [0], [0], [0.0])
    assert score.dtype == np.float32
    assert score[0] == pytest.approx(reference.multiply(query).sum())


def test_accepts_adjacent_bins_but_not_more_distant_peaks():
    """A one-bin boundary error is tolerated in both fragment alignments."""
    assert _score({100.005: 1.0}, {100.015: 1.0}, 0.0) == pytest.approx(1.0)
    assert _score({100.005: 1.0}, {100.025: 1.0}, 0.0) == 0.0
    assert _score({100.005: 1.0}, {116.015: 1.0}, 16.0) == pytest.approx(1.0)
    assert _score({100.005: 1.0}, {116.025: 1.0}, 16.0) == 0.0


def test_handles_negative_fractional_precursor_shifts():
    """Loss of oxygen aligns heavier reference fragments with lighter queries."""
    assert _score({169.0131: 1.0}, {153.0182: 1.0}, -15.994915) == pytest.approx(1.0)


def test_scores_requested_local_rows_and_empty_spectra():
    """Pairs preserve caller order and can select local rows more than once."""
    references = _vectors([{100.0: 1.0}, {200.0: 1.0}, {}])
    queries = _vectors([{216.0: 1.0}, {100.0: 1.0}, {}])
    scores = modified_cosines(references, queries, [1, 0, 2, 0], [0, 1, 0, 2], [16, 0, 0, 0])
    np.testing.assert_array_equal(scores, [1, 1, 0, 0])
    assert modified_cosines(references, queries, [], [], []).shape == (0,)


def test_tied_peak_assignment_is_deterministic_across_batches():
    """Equal edge weights keep the same score in a batch and individually."""
    reference = _vectors([{100.0: 1.0, 116.0: 1.0}])
    query = _vectors([{116.0: 1.0, 132.0: 1.0}])
    batched = modified_cosines(reference, query, [0, 0, 0], [0, 0, 0], [16, 16, 16])
    single = modified_cosines(reference, query, [0], [0], [16])
    np.testing.assert_array_equal(batched, np.repeat(single, 3))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
