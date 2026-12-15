"""Binned modified cosine for a bounded shortlist of analog parent spectra.

The vector store retains bins, not raw fragment m/z. This is therefore a
binned approximation of modified cosine: direct and precursor-shifted
matches share a one-bin tolerance and compete in one greedy assignment.
"""

import numba
import numpy as np
from scipy import sparse


@numba.njit(cache=True, nogil=True)
def _modified_cosine(reference_bins, reference_data, query_bins, query_data, shift):
    """Greedily assign peaks once, preferring the largest intensity products."""
    # Canonical CSR has at most three matches per bin per alignment. Bounding
    # allocation by the shorter spectrum keeps high-peak-count pairs cheap.
    capacity = 6 * min(len(reference_bins), len(query_bins))
    reference_matches = np.empty(capacity, dtype=np.int64)
    query_matches = np.empty(capacity, dtype=np.int64)
    products = np.empty(capacity, dtype=np.float64)
    direct_lo = shifted_lo = count = 0

    for reference in range(len(reference_bins)):
        center = reference_bins[reference]
        while direct_lo < len(query_bins) and query_bins[direct_lo] < center - 1:
            direct_lo += 1
        query = direct_lo
        while query < len(query_bins) and query_bins[query] <= center + 1:
            reference_matches[count] = reference
            query_matches[count] = query
            products[count] = reference_data[reference] * query_data[query]
            count += 1
            query += 1

        if shift == 0:
            continue
        shifted_center = center + shift
        while shifted_lo < len(query_bins) and query_bins[shifted_lo] < shifted_center - 1:
            shifted_lo += 1
        query = shifted_lo
        while query < len(query_bins) and query_bins[query] <= shifted_center + 1:
            # A small shift can rediscover a direct edge. Its weight and peak
            # identities are identical, so only one copy enters the ordering.
            if abs(query_bins[query] - center) > 1:
                reference_matches[count] = reference
                query_matches[count] = query
                products[count] = reference_data[reference] * query_data[query]
                count += 1
            query += 1

    if count == 0:
        return 0.0
    used_references = np.zeros(len(reference_bins), dtype=np.bool_)
    used_queries = np.zeros(len(query_bins), dtype=np.bool_)
    # Stable sorting resolves equal products by reference-bin order, then
    # direct before shifted edges, making assignment independent of threading.
    order = np.argsort(-products[:count], kind="mergesort")
    score = 0.0
    for edge in order:
        reference, query = reference_matches[edge], query_matches[edge]
        if not used_references[reference] and not used_queries[query]:
            score += products[edge]
            used_references[reference] = True
            used_queries[query] = True
    return min(score, 1.0)  # L2-normalized inputs can exceed one only by rounding.


@numba.njit(cache=True, nogil=True, parallel=True)
def _modified_cosines(
    reference_indptr, reference_indices, reference_data,
    query_indptr, query_indices, query_data,
    reference_rows, query_rows, shifts,
):
    scores = np.empty(len(reference_rows), dtype=np.float32)
    for pair in numba.prange(len(reference_rows)):
        reference, query = reference_rows[pair], query_rows[pair]
        ref_lo, ref_hi = reference_indptr[reference], reference_indptr[reference + 1]
        query_lo, query_hi = query_indptr[query], query_indptr[query + 1]
        scores[pair] = _modified_cosine(
            reference_indices[ref_lo:ref_hi], reference_data[ref_lo:ref_hi],
            query_indices[query_lo:query_hi], query_data[query_lo:query_hi], shifts[pair],
        )
    return scores


def modified_cosines(
    references: sparse.csr_matrix,
    queries: sparse.csr_matrix,
    reference_rows: np.ndarray,
    query_rows: np.ndarray,
    precursor_shifts: np.ndarray,
    bin_width: float = 0.01,
) -> np.ndarray:
    """Return a float32 score for each selected reference/query spectrum pair.

    Inputs are sorted canonical CSR rows containing nonnegative, square-root
    intensity vectors normalized to unit L2 norm, as in ``main._vectors``.
    Row indices are local to the supplied matrices; all three pair arrays
    have the same length. ``precursor_shifts`` is query minus reference m/z,
    so adding a shift to reference fragments aligns them with query fragments.
    Fractional bin shifts are retained instead of rounded to a whole bin.

    Adduct/charge compatibility belongs to the caller. Invoke this on a
    bounded parent shortlist, not every library/query combination. Numba uses
    its existing thread configuration; this function does not change it.

    This is a BINNED APPROXIMATION of modified cosine, with a tolerance of one
    bin for both direct and shifted edges. Each peak can be used only once
    across both alignments. Even at zero shift, adjacent bins may match; the
    score equals ordinary cosine when matching peaks share exact, isolated
    bins. Empty spectra score zero.
    """
    reference_rows = np.asarray(reference_rows, dtype=np.int64)
    query_rows = np.asarray(query_rows, dtype=np.int64)
    precursor_shifts = np.asarray(precursor_shifts, dtype=np.float64)
    if any(array.ndim != 1 for array in (reference_rows, query_rows, precursor_shifts)):
        raise ValueError("Spectrum pair arrays must be one-dimensional")
    if len(reference_rows) != len(query_rows) or len(reference_rows) != len(precursor_shifts):
        raise ValueError("Spectrum pair arrays must have the same length")
    if not np.isfinite(bin_width) or bin_width <= 0 or not np.all(np.isfinite(precursor_shifts)):
        raise ValueError("Bin width must be positive and precursor shifts finite")
    if not references.has_canonical_format or not queries.has_canonical_format:
        raise ValueError("Spectra must be sorted canonical CSR matrices")
    if (np.any(reference_rows < 0) or np.any(reference_rows >= references.shape[0])
            or np.any(query_rows < 0) or np.any(query_rows >= queries.shape[0])):
        raise IndexError("Spectrum pair row is outside the supplied matrices")
    return _modified_cosines(
        references.indptr, references.indices, references.data,
        queries.indptr, queries.indices, queries.data,
        reference_rows, query_rows, precursor_shifts / bin_width,
    )
