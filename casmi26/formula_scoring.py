"""Scores the formula candidates of every molecule outside the holdout with its spectra, within minutes.

formula_from_spectrum.py lists each molecule's candidate formulas and checks
every one against the molecule's spectra: a candidate explains a fragment
peak, or the gap between two, when some part of its ion weighs the item's
mass within the fragment tolerance, and is scored by the log likelihood
ratio of what it explains and misses, an item counting by how seldom the
candidate explains decoy masses beside it. It searches each candidate's
parts on their own: on the 15 ppm lists, a median 435 formulas, its Kaggle
run died after 9.8 h, short of the 6,000 CV molecules.

Here the same scores come from one search per item, for every molecule of
the CV folds:
- an item's parts are searched once, within the bounds of all candidates'
  ions, among the heteroatom counts some candidate holds; which candidates
  hold a part is the AND of bitsets, one bit per candidate, of "holds at
  least k of this element";
- a fragment heavier than FRAGMENT_SIDE_MASS is searched from what its ion
  loses instead, when that is lighter than LOSS_SIDE_MASS: each candidate's
  own ion mass then sets the error, so the candidates, sorted by mass, fall
  into runs of one decoy window;
- listing, reading and scoring run in numba over blocks of molecules, so no
  Python runs per molecule.

It differs from formula_from_spectrum.py, for time, where:
- a dimer [2M+X] is read as its monomer ion [M+X], which a dimer falls
  apart into before it fragments; there a dimer's fragment could be a part
  of both molecules, a search far larger;
- a spectrum's PEAKS_READ most intense peaks are read, as fs.VARIANTS'
  both_top5 reads them: on every CV molecule it keeps the right formula as
  often as reading ten, among fewer candidates, from a third of the items;
- a fragment heavier than FRAGMENT_SIDE_MASS that loses more than
  LOSS_SIDE_MASS is not read;
- a molecule listing more than MAX_READ_CANDIDATES formulas is not read and
  keeps them all;
- fragment tolerances are read from single-molecule ions only, as a
  dimer's peaks, read from its monomer ion, match less cleanly than its
  instrument measures;
- a list is not listed past MAX_READ_CANDIDATES: the true formula's
  verdict and rank by mass are found around its own mass instead;
- every part of an item counts, where a search there held fs.BUFFER_ROWS.
The CALIBRATION_SOURCES after each CV fold's first EVALUATION_SOURCES set
the fragment tolerances, how often items are genuine and the keep margins,
as there; every other source of the CV folds is scored. The holdout is not
read, nor is test.parquet.
"""
import hashlib
import inspect
import json
import math
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numba.cpython.unsafe.numbers import trailing_zeros

from casmi26 import formula_from_mass as ffm
from casmi26 import formula_from_spectrum as fs
from casmi26 import formula_lists as fl
from casmi26 import pipeline as main

DECOYS = fs.DECOYS_PER_SIDE
EXPLAINED = 2 * DECOYS  # class of a part within tolerance; classes below it are decoy windows, positive errors first
CLASSES = EXPLAINED + 1
N_ION = len(fs.ION_ELEMENTS)  # C H N O P S F Cl Br I Na K
ION_MASSES = fs.ION_MASSES
ELEMENT_MASSES = ffm.ELEMENT_MASSES
RATIO_LOW, RATIO_HIGH = ffm.RATIO_LOW, ffm.RATIO_HIGH
KEY_WEIGHTS = ffm.KEY_WEIGHTS
MISREADS = fs.MISREADS
ISOTOPE_SHIFTS = fs.ISOTOPE_SHIFTS
LOSS_LOW, LOSS_HIGH = fs.LOSS_RANGE
RDBE_FLOORS = fs.RDBE_FLOORS
GENUINE_FLOOR = fs.GENUINE_BOUNDS[0]  # genuineness of an item no calibration item matches
CANDIDATE_PPM = fs.CANDIDATE_PPM
ODD_MAX_MASS = fl.ODD_MAX_MASS
FRAGMENT_SIDE_MASS = 250.0  # Da; heavier fragments are searched from what their ion loses
LOSS_SIDE_MASS = 120.0  # Da; a fragment heavier than FRAGMENT_SIDE_MASS that loses more is not read
TABLE_MASS = FRAGMENT_SIDE_MASS + 30.0  # Da of heteroatoms searched: past both sides' windows and candidates' spread
CLUSTER_GAP = 0.3  # Da between consecutive candidate ions that splits a loss-side search
MAX_READ_CANDIDATES = 5_000  # a molecule listing more is not read
LOOKUP_ROOM = 1 << 17  # library and neighbour formulas a molecule's lookups hold; more and its list is too long
PROBE_WIDTH = 4.0  # windows this many times CANDIDATE_PPM wide first probe whether their list fits
PROBE_GROWTH = 4.0  # how much wider each probe counts around the pooled mass
STANDARD, HEAVY, HALOGEN = 0, 1, 2  # kinds of the listing table's rows: _fold_lists merges the three tables
INDEX_STEP = 0.01  # Da per bin of the listing table's coarse mass index
HELD_STEP = 0.05  # Da per bin of a held-counts table's coarse mass index
EDGE = 1e-7  # Da from a window's edge within which ffm._table_pass's own float tests decide, far past their rounding
BOUNDARY = 1e-6  # share of twice a tolerance from a class boundary within which a part's mass is summed exactly
PEAKS_READ = 5  # most intense fragment peaks of a spectrum read, as fs.VARIANTS' both_top5
VARIANTS = ("both", "fragments", "losses", "both_top3")  # kinds read and top peaks, as fs.VARIANTS
KEEP_SHARES = (0.90, 0.95, 0.97, 0.98, 0.99, 0.995)  # calibration molecules' own formulas each margin keeps
KEEP_SHARE = 0.97  # the list's margin; the lists themselves hold 99% of formulas
MAIN_SHARE = KEEP_SHARES.index(KEEP_SHARE)
FIRST_FORMULAS = 5  # a molecule's first formulas reported, in the order its cut ranks them
BLOCK = 256  # molecules per kernel call
ONE = np.uint64(1)
ALL = ~np.uint64(0)
RAREST_FIRST = np.array([9, 8, 7, 6, 5, 4, 3, 2])  # ION columns I Br Cl F S P O N
OUTPUT_DIR = ffm.OUTPUT_DIR


# ---- Sorting ----
# Plain loops, as numba compiles np.argsort, np.searchsorted, np.median and np.unique slowly

@numba.njit(nogil=True)
def _stable_order(values):
    """np.argsort(values, kind="stable"), by a bottom-up merge sort."""
    n = len(values)
    order = np.arange(n)
    spare = np.empty(n, np.int64)
    width = 1
    while width < n:
        for start in range(0, n, 2 * width):
            middle, end = min(start + width, n), min(start + 2 * width, n)
            i, j, k = start, middle, start
            while i < middle and j < end:
                if values[order[j]] < values[order[i]]:
                    spare[k] = order[j]
                    j += 1
                else:
                    spare[k] = order[i]
                    i += 1
                k += 1
            while i < middle:
                spare[k] = order[i]
                i += 1
                k += 1
            while j < end:
                spare[k] = order[j]
                j += 1
                k += 1
        order, spare = spare, order
        width *= 2
    return order


@numba.njit(nogil=True)
def _lower_bound(values, value, low, high):
    """The first place in [low, high) whose value is at least `value`: np.searchsorted's left side."""
    while low < high:
        middle = (low + high) >> 1
        if values[middle] < value:
            low = middle + 1
        else:
            high = middle
    return low


@numba.njit(nogil=True)
def _upper_bound(values, value, low, high):
    """The first place in [low, high) whose value exceeds `value`: np.searchsorted's right side."""
    while low < high:
        middle = (low + high) >> 1
        if values[middle] <= value:
            low = middle + 1
        else:
            high = middle
    return low


@numba.njit(nogil=True)
def _sorted(values):
    """A sorted copy of a short array, by insertion."""
    out = values.copy()
    for i in range(1, len(out)):
        value, j = out[i], i - 1
        while j >= 0 and out[j] > value:
            out[j + 1] = out[j]
            j -= 1
        out[j + 1] = value
    return out


@numba.njit(nogil=True)
def _median(values):
    """np.median of a short array."""
    ordered = _sorted(values)
    n = len(ordered)
    return ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2


# ---- Listing ----

def _listing_table(bounds: np.ndarray) -> tuple[np.ndarray, ...]:
    """ffm._heteroatom_table's counts, masses and parity starts within `bounds`, a coarse index, per parity, of
    the first row at each INDEX_STEP of mass, and _golden_bounds up to bounds' carbons."""
    counts, masses, _, starts = ffm._heteroatom_table(bounds)
    return (counts, masses, starts, _mass_index_of(masses, starts),
            *_golden_bounds(int(bounds[0]), int(max(bounds.max(), bounds[1]))))


def _mass_index_of(masses: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Per parity segment of a table sorted by parity then mass, the first row at each INDEX_STEP of mass."""
    grid = np.arange(int(masses.max() / INDEX_STEP) + 2 if len(masses) else 2) * INDEX_STEP
    return np.stack([starts[parity] + np.searchsorted(masses[starts[parity]:starts[parity + 1]], grid)
                     for parity in range(2)])


_GOLDEN_BOUNDS = {}


def _golden_bounds(carbons: int, most: int, ratio_low: np.ndarray = RATIO_LOW, ratio_high: np.ndarray = RATIO_HIGH
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Per element and carbon count, the fewest and most atoms ffm._is_golden's element/C ratios allow.

    Found by its own float division for each count up to `most`, so that
    comparing counts with them decides exactly as it does.
    """
    key = (carbons, most, tuple(ratio_low), tuple(ratio_high))
    if key not in _GOLDEN_BOUNDS:
        low = np.zeros((10, carbons + 1), np.int64)
        high = np.zeros((10, carbons + 1), np.int64)
        n = np.arange(most + 1)
        for c in range(1, carbons + 1):
            for e in range(1, 10):
                allowed = n[~((n / c < ratio_low[e]) | (n / c > ratio_high[e]))]
                low[e, c], high[e, c] = (allowed[0], allowed[-1]) if len(allowed) else (1, 0)
        _GOLDEN_BOUNDS[key] = (low, high)
    return _GOLDEN_BOUNDS[key]


def _merged_table(parts: list) -> tuple[np.ndarray, ...]:
    """One table of the heteroatom rows of several tables, each row marked with its part's kind (`kinds` holds
    them in order), sorted by the parity of their share of twice the RDBE, then by mass, as
    ffm._heteroatom_table sorts its own.

    Returns:
        The rows' counts, masses and kinds, the row each parity starts at
        (then the end), and _mass_index_of them.
    """
    counts = np.concatenate([part[0] for part in parts]).astype(np.int8).reshape(-1, 8)
    masses = np.concatenate([part[1] for part in parts])
    kinds = np.concatenate([np.full(len(part[1]), part[2], np.int8) for part in parts])
    parity = (counts[:, 0].astype(np.int64) + counts[:, 2] - counts[:, 4:].sum(axis=1)) % 2
    order = np.lexsort((masses, parity))
    counts, masses, kinds = np.ascontiguousarray(counts[order]), masses[order], kinds[order]
    starts = np.array([0, np.count_nonzero(parity == 0), len(order)])
    return counts, masses, kinds, starts, _mass_index_of(masses, starts)


def _fold_lists(policy: fl.Policy, bounds: np.ndarray) -> tuple:
    """What _list_molecule reads of a fold besides a molecule's spectra.

    Returns:
        The standard table (ffm._heteroatom_table's rows within bounds) and
        the extra one (the heavy and halogen tables' rows, merged by
        _merged_table), each as counts, masses, kinds, starts and index; the
        golden bounds of the golden ratios, the extended ones and the
        halogen ones; the heavy and halogen tables' bounds and lightest
        masses; and the library and neighbour sets.
    """
    most = int(max(bounds.max(), bounds[1]))
    counts, masses, _, starts = ffm._heteroatom_table(bounds)
    standard = (counts, masses, np.zeros(0, np.int8), starts, _mass_index_of(masses, starts))
    heavy = fl.heavy_table(bounds, policy.heavy_bounds)
    halogen = fl.halogen_table(bounds, policy.halogen_bounds, policy.halogen_combos)
    extra = _merged_table([(heavy[0], heavy[1], HEAVY), (halogen[0], halogen[1], HALOGEN)])
    golden = (*_golden_bounds(int(bounds[0]), most, RATIO_LOW, RATIO_HIGH),
              *_golden_bounds(int(bounds[0]), most, fl.EXTENDED_LOW, fl.EXTENDED_HIGH),
              *_golden_bounds(int(bounds[0]), most, fl.HALOGEN_LOW, fl.EXTENDED_HIGH))
    reach = (policy.heavy_bounds.astype(np.int64), float(policy.heavy_min_mass),
             policy.halogen_bounds.astype(np.int64), float(policy.halogen_min_mass))
    return ((standard, extra), golden, reach, (policy.library.counts, policy.library.masses, policy.library.keys),
            (policy.neighbours.counts, policy.neighbours.masses, policy.neighbours.keys))


@numba.njit(nogil=True)
def _golden(formula, low, high):
    """ffm._is_golden of a formula holding carbon, its ratios read from _golden_bounds."""
    c = formula[0]
    for e in range(1, 10):
        if formula[e] < low[e, c] or formula[e] > high[e, c]:
            return False
    n, o, p, s = formula[2], formula[3], formula[4], formula[5]
    if n > 1 and o > 1 and p > 1 and s > 1 and (n >= 10 or o >= 20 or p >= 4 or s >= 3):
        return False
    if n > 3 and o > 3 and p > 3 and (n >= 11 or o >= 22 or p >= 6):
        return False
    if o > 1 and p > 1 and s > 1 and (o >= 14 or p >= 3 or s >= 3):
        return False
    if p > 1 and s > 1 and n > 1 and (p >= 3 or s >= 3 or n >= 4):
        return False
    if n > 6 and o > 6 and s > 6 and (n >= 19 or o >= 14 or s >= 8):
        return False
    return True


@numba.njit(nogil=True)
def _accepted(formula, low, high, odd_low, odd_high, odd):
    """Whether a listing takes a formula: within the ratios of low and high (golden, or the halogen ones), or, in
    an odd window, holding no carbon or within the ratios of odd_low and odd_high (the extended ones)."""
    if formula[0] > 0 and _golden(formula, low, high):
        return True
    return odd and (formula[0] == 0 or _golden(formula, odd_low, odd_high))


@numba.njit(nogil=True)
def _first_at(masses, end, index, parity, value):
    """The first row of a parity segment ending at `end` with a mass of at least `value`."""
    b = int(value / INDEX_STEP) if value > 0 else 0
    if b >= index.shape[1]:
        return end
    row = index[parity, b]
    while row < end and masses[row] < value:
        row += 1
    return row


@numba.njit(nogil=True)
def _list_window(low, high, scan_low, scan_high, bounds, raising, table_counts, table_masses, starts, index, kinds,
                 golden_low, golden_high, odd_low, odd_high, halogen_low, halogen_high, odd, heavy_on, halogen_on,
                 near, widths, pooled, true_counts, true_error, out_counts, out_mass, tally, rank_only):
    """formula_lists.listing's formulas of one table in one merged window [low, high] that lie within widths[j] of
    some near[j], weighing within [scan_low, scan_high], found as ffm._table_pass finds them.

    With `kinds` None, the table is the standard one, whose rows give golden
    formulas, or, with `odd`, ones holding no carbon or within the extended
    ratios; otherwise its rows are of `kinds`: heavy ones (with heavy_on)
    give golden formulas, halogen ones (with halogen_on) ones within the
    halogen ratios. A formula clearly inside the window is taken without
    ffm._table_pass's own float tests, which only decide within EDGE of its
    edges.

    Args:
        raising: The most N and P a row may hold, which raise twice the RDBE.
        tally: Accumulates how many are listed, how many written to
            out_counts and out_mass, the true formula's place among those
            written, how many lie closer to `pooled` than it (with
            `rank_only`, all that is counted, up to MAX_READ_CANDIDATES
            past which counting stops), and whether it is listed.

    Returns:
        False once more are listed than out_mass holds (never with
        `rank_only`), and the window was left unfinished.
    """
    carbon, hydrogen = ELEMENT_MASSES[0], ELEMENT_MASSES[1]
    heaviest, lightest = 0.0, np.inf
    for parity in range(2):
        if starts[parity + 1] > starts[parity]:
            heaviest = max(heaviest, table_masses[starts[parity + 1] - 1])
            lightest = min(lightest, table_masses[starts[parity]])
    formula = np.zeros(10, np.int64)
    slack = ffm.SEARCH_SLACK
    standard = kinds is None
    top = scan_high + slack - lightest  # heaviest carbon and hydrogen any row completes
    for c in range(0 if odd and standard else 1, bounds[0] + 1):  # a golden formula holds carbon
        mass_c = c * carbon
        if mass_c > top:
            break
        if c == 0:
            h_low, h_high = 0, bounds[1]
        elif standard:
            h_low, h_high = golden_low[1, c], golden_high[1, c]
            if odd:
                h_low, h_high = min(h_low, odd_low[1, c]), max(h_high, odd_high[1, c])
        else:
            h_low, h_high = golden_low[1, c], golden_high[1, c]
            if halogen_on:
                h_low, h_high = min(h_low, halogen_low[1, c]), max(h_high, halogen_high[1, c])
        first = max(0, math.ceil((scan_low - slack - heaviest - mass_c) / hydrogen), h_low)
        for h in range(first, min(bounds[1], h_high) + 1):
            base = mass_c + h * hydrogen
            if base > top or 2 * c + 2 + raising - h < 0:
                break
            parity = h % 2  # rows whose share of twice the RDBE leaves it even
            end = starts[parity + 1]
            row = _first_at(table_masses, end, index, parity, scan_low - base - slack)
            stop = scan_high - base + slack
            formula[0], formula[1] = c, h
            while row < end and table_masses[row] <= stop:
                kind = STANDARD
                if kinds is not None:
                    kind = kinds[row]
                    if (kind == HEAVY and not heavy_on) or (kind == HALOGEN and not halogen_on):
                        row += 1
                        continue
                halogens = (np.int64(table_counts[row, 4]) + table_counts[row, 5] + table_counts[row, 6]
                            + table_counts[row, 7])
                if 2 * c + 2 + np.int64(table_counts[row, 0]) + table_counts[row, 2] - h - halogens < 0:
                    row += 1
                    continue
                mass_n = table_masses[row]
                approximate = mass_n + base
                inside = low + EDGE < approximate < high - EDGE
                if not inside and low - EDGE <= approximate <= high + EDGE:  # ffm._table_pass's own tests
                    first_c = max(0, math.ceil((low - mass_n - bounds[1] * hydrogen) / carbon))
                    last_c = min(bounds[0], math.floor((high - mass_n) / carbon))
                    rest = mass_n + c * carbon
                    first_h = max(0, math.ceil((low - rest) / hydrogen))
                    last_h = min(bounds[1], math.floor((high - rest) / hydrogen))
                    inside = first_c <= c <= last_c and first_h <= h <= last_h
                if inside:
                    for j in range(8):
                        formula[2 + j] = table_counts[row, j]
                    if kind == HALOGEN:
                        accepted = c > 0 and _golden(formula, halogen_low, halogen_high)
                    elif c > 0 and _golden(formula, golden_low, golden_high):
                        accepted = True
                    else:
                        accepted = standard and odd and (c == 0 or _golden(formula, odd_low, odd_high))
                    if accepted:
                        mass = 0.0
                        for e in range(10):
                            mass += formula[e] * ELEMENT_MASSES[e]
                        is_near = False
                        for j in range(len(near)):
                            if abs(mass - near[j]) <= widths[j]:
                                is_near = True
                                break
                        if is_near:
                            same = True
                            for e in range(10):
                                if formula[e] != true_counts[e]:
                                    same = False
                                    break
                            if same:
                                tally[4] = 1
                                if not rank_only and tally[1] < len(out_mass):
                                    tally[2] = tally[1]
                            elif abs(mass - pooled) / pooled * 1e6 < true_error:
                                tally[3] += 1
                                if rank_only and tally[3] > MAX_READ_CANDIDATES:
                                    return True
                            if not rank_only:
                                if tally[1] < len(out_mass):
                                    for e in range(10):
                                        out_counts[tally[1], e] = formula[e]
                                    out_mass[tally[1]] = mass
                                    tally[1] += 1
                                tally[0] += 1
                                if tally[0] > len(out_mass):
                                    return False
                row += 1
    return True


@numba.njit(nogil=True)
def _list_tables(lows, highs, scan_lows, scan_highs, bounds, tables, golden, reach, near, widths, pooled, true_counts,
                 true_error, out_counts, out_mass, tally, rank_only):
    """_list_window over each merged window, the standard table with odd rules below ODD_MAX_MASS, then the extra
    one's heavy and halogen rows in windows reaching their lightest library formula. False once out_mass is full."""
    standard_counts, standard_masses, _, standard_starts, standard_index = tables[0]
    extra_counts, extra_masses, extra_kinds, extra_starts, extra_index = tables[1]
    golden_low, golden_high, odd_low, odd_high, halogen_low, halogen_high = golden
    heavy_bounds, heavy_min, halogen_bounds, halogen_min = reach
    for w in range(len(lows)):
        if scan_lows[w] > scan_highs[w]:
            continue
        if not _list_window(lows[w], highs[w], scan_lows[w], scan_highs[w], bounds, bounds[2] + bounds[4],
                            standard_counts, standard_masses, standard_starts, standard_index, None, golden_low,
                            golden_high, odd_low, odd_high, halogen_low, halogen_high, lows[w] < ODD_MAX_MASS, False,
                            False, near, widths, pooled, true_counts, true_error, out_counts, out_mass, tally,
                            rank_only):
            return False
        heavy_on, halogen_on = highs[w] >= heavy_min, highs[w] >= halogen_min
        if (heavy_on or halogen_on) and len(extra_masses):
            raising = bounds[2] + bounds[4]
            if heavy_on:
                raising = max(raising, heavy_bounds[2] + heavy_bounds[4])
            if halogen_on:
                raising = max(raising, halogen_bounds[2] + halogen_bounds[4])
            if not _list_window(lows[w], highs[w], scan_lows[w], scan_highs[w], bounds, raising, extra_counts,
                                extra_masses, extra_starts, extra_index, extra_kinds, golden_low, golden_high,
                                odd_low, odd_high, halogen_low, halogen_high, False, heavy_on, halogen_on, near,
                                widths, pooled, true_counts, true_error, out_counts, out_mass, tally, rank_only):
                return False
    return True


@numba.njit(nogil=True)
def _formula_key(counts):
    """ffm.KEY_WEIGHTS' integer key of a formula's counts."""
    key = 0
    for e in range(10):
        key += np.int64(counts[e]) * KEY_WEIGHTS[e]
    return key


@numba.njit(nogil=True)
def _within(formula, bounds):
    """Whether a formula holds no more of any element than `bounds`."""
    for e in range(10):
        if formula[e] > bounds[e]:
            return False
    return True


@numba.njit(nogil=True)
def _table_kind(formula, table):
    """The kind of the extra table's row holding the formula's heteroatom counts, searched among the rows of
    their mass within their parity; -1 for none."""
    table_counts, table_masses, kinds, starts, _ = table
    mass = 0.0
    for column in ffm.HETEROATOM_LOOPS:
        mass = mass + formula[column] * ELEMENT_MASSES[column]
    parity = (formula[2] + formula[4] - formula[6] - formula[7] - formula[8] - formula[9]) % 2
    row = _lower_bound(table_masses, mass - 1e-6, starts[parity], starts[parity + 1])
    while row < starts[parity + 1] and table_masses[row] <= mass + 1e-6:
        same = True
        for j in range(8):
            if table_counts[row, j] != formula[2 + j]:
                same = False
                break
        if same:
            return kinds[row]
        row += 1
    return -1


@numba.njit(nogil=True)
def _enumerable(formula, mass, bounds, tables, golden, reach, lows, highs, near, widths):
    """Whether _list_tables lists a formula of this mass: _list_window's chemistry and nearness, its window's edge
    tests aside, which decide only within EDGE of a window's edge."""
    is_near = False
    for j in range(len(near)):
        if abs(mass - near[j]) <= widths[j]:
            is_near = True
            break
    window = -1
    for w in range(len(lows)):
        if lows[w] <= mass <= highs[w]:
            window = w
            break
    if not is_near or window < 0 or formula[0] > bounds[0] or formula[1] > bounds[1]:
        return False
    halogens = formula[6] + formula[7] + formula[8] + formula[9]
    twice = 2 * formula[0] + 2 + formula[2] + formula[4] - formula[1] - halogens
    if twice < 0 or twice % 2:
        return False
    heavy_bounds, heavy_min, halogen_bounds, halogen_min = reach
    if _within(formula, bounds):
        return _accepted(formula, golden[0], golden[1], golden[2], golden[3], lows[window] < ODD_MAX_MASS)
    kind = _table_kind(formula, tables[1])
    if kind == HEAVY and highs[window] >= heavy_min and _within(formula, heavy_bounds):
        return _accepted(formula, golden[0], golden[1], golden[2], golden[3], False)
    if kind == HALOGEN and highs[window] >= halogen_min and _within(formula, halogen_bounds):
        return _accepted(formula, golden[4], golden[5], golden[2], golden[3], False)
    return False


@numba.njit(nogil=True)
def _window_of(j, set_kind, near, look_widths, widths, hyp_center, hyp_window, hyp_neighbours):
    """The center and width of the j-th lookup window of a set (0 library, 1 neighbours); a width of -1 for none."""
    if j < len(near):
        return near[j], look_widths[j] if set_kind == 0 or fl.NEIGHBOURS_WITHIN_LOOKUP else widths[j]
    h = j - len(near)
    if set_kind == 1 and not hyp_neighbours[h]:
        return 0.0, -1.0
    c = hyp_center[h]
    return c, hyp_window[h] if set_kind == 0 else c * CANDIDATE_PPM * 1e-6


@numba.njit(nogil=True)
def _lookups(near, look_widths, widths, hyp_center, hyp_window, hyp_neighbours, lib_masses, n1_masses, hits, kinds):
    """Library formulas within each center's lookup window and each hypothesis' window, and neighbours within each
    center's enumeration window and CANDIDATE_PPM of each hypothesis marked for them, written to hits (rows of
    their set, `kinds` 0 library and 1 neighbours), a window repeating the one before it skipped; returns how
    many, or -1 past the room hits has."""
    found = 0
    for set_kind in range(2):
        masses = lib_masses if set_kind == 0 else n1_masses
        last_c, last_width = -1.0, -1.0
        for j in range(len(near) + len(hyp_center)):
            c, width = _window_of(j, set_kind, near, look_widths, widths, hyp_center, hyp_window, hyp_neighbours)
            if width < 0 or (c == last_c and width == last_width):
                continue
            last_c, last_width = c, width
            row = _lower_bound(masses, c - width, 0, len(masses))
            while row < len(masses) and masses[row] <= c + width:
                if abs(masses[row] - c) <= width:
                    if found == len(hits):
                        return -1
                    hits[found], kinds[found] = row, set_kind
                    found += 1
                row += 1
    return found


@numba.njit(nogil=True)
def _set_row(counts, masses, formula):
    """The row of a set sorted by mass holding `formula`, found among the rows of its mass; -1 if none."""
    mass = 0.0
    for e in range(10):
        mass += formula[e] * ELEMENT_MASSES[e]
    row = _lower_bound(masses, mass - 1e-6, 0, len(masses))
    while row < len(masses) and masses[row] <= mass + 1e-6:
        same = True
        for e in range(10):
            if counts[row, e] != formula[e]:
                same = False
                break
        if same:
            return row
        row += 1
    return -1


@numba.njit(nogil=True)
def _looked_up(true_counts, near, look_widths, widths, hyp_center, hyp_window, hyp_neighbours, library, neighbours):
    """Whether _lookups finds the true formula."""
    for set_kind in range(2):
        counts, masses, _ = library if set_kind == 0 else neighbours
        row = _set_row(counts, masses, true_counts)
        if row < 0:
            continue
        for j in range(len(near) + len(hyp_center)):
            c, width = _window_of(j, set_kind, near, look_widths, widths, hyp_center, hyp_window, hyp_neighbours)
            if width >= 0 and abs(masses[row] - c) <= width:
                return True
    return False


@numba.njit(nogil=True)
def _looked_up_ahead(true_key, true_error, pooled, near, look_widths, widths, hyp_center, hyp_window, hyp_neighbours,
                     library, neighbours, bounds, tables, golden, reach, lows, highs):
    """How many formulas _lookups finds closer to the pooled mass than the true one that _list_tables does not list,
    each once."""
    reach_da = true_error * pooled * 1e-6 + EDGE
    keys = np.empty(64, np.int64)
    found = 0
    for set_kind in range(2):
        counts, masses, set_keys = library if set_kind == 0 else neighbours
        for j in range(len(near) + len(hyp_center)):
            c, width = _window_of(j, set_kind, near, look_widths, widths, hyp_center, hyp_window, hyp_neighbours)
            if width < 0:
                continue
            low, high = max(c - width, pooled - reach_da), min(c + width, pooled + reach_da)
            if low > high:
                continue
            row = _lower_bound(masses, low, 0, len(masses))
            while row < len(masses) and masses[row] <= high:
                if (abs(masses[row] - c) <= width and set_keys[row] != true_key
                        and abs(masses[row] - pooled) / pooled * 1e6 < true_error):
                    mass = 0.0
                    for e in range(10):
                        mass += counts[row, e] * ELEMENT_MASSES[e]
                    if not _enumerable(counts[row], mass, bounds, tables, golden, reach, lows, highs, near, widths):
                        if found == len(keys):
                            grown = np.empty(2 * len(keys), np.int64)
                            grown[:found] = keys
                            keys = grown
                        keys[found] = set_keys[row]
                        found += 1
                row += 1
    keys = keys[:found]
    keys = keys[_stable_order(keys)]
    distinct = 0
    for i in range(found):
        distinct += i == 0 or keys[i] != keys[i - 1]
    return distinct


@numba.njit(nogil=True)
def _count_around(center, half, lows, highs, bounds, tables, golden, reach, near, widths, pooled, true_counts,
                  true_error, out_counts, out_mass):
    """_list_tables' count, without listing, of the formulas within `half` Da of `center` lying closer to the
    pooled mass than true_error (all of them with an infinite one), the true formula aside; and whether that is."""
    scan_lows, scan_highs = np.empty(len(lows)), np.empty(len(lows))
    for w in range(len(lows)):
        scan_lows[w], scan_highs[w] = max(lows[w], center - half), min(highs[w], center + half)
    tally = np.zeros(5, np.int64)
    _list_tables(lows, highs, scan_lows, scan_highs, bounds, tables, golden, reach, near, widths, pooled, true_counts,
                 true_error, out_counts, out_mass, tally, True)
    return tally[3], tally[4] == 1


@numba.njit(nogil=True)
def _distinct_windows(centers, widths, look_widths):
    """The centers with their enumeration and lookup windows, each such triple once, by center."""
    order = _stable_order(centers)
    distinct = np.empty(len(centers))
    distinct_widths, distinct_looks = np.empty(len(centers)), np.empty(len(centers))
    kept = 0
    for i in order:
        repeated = False
        for j in range(kept - 1, -1, -1):
            if distinct[j] != centers[i]:
                break
            if distinct_widths[j] == widths[i] and distinct_looks[j] == look_widths[i]:
                repeated = True
                break
        if not repeated:
            distinct[kept], distinct_widths[kept], distinct_looks[kept] = centers[i], widths[i], look_widths[i]
            kept += 1
    return distinct[:kept], distinct_widths[:kept], distinct_looks[:kept]


@numba.njit(nogil=True)
def _list_molecule(masses, offsets, look, enumeration, hyp_center, hyp_window, hyp_neighbours, bounds, tables,
                   golden, reach, library, neighbours, true_counts, out_counts, out_mass, hits, hit_kinds):
    """formula_lists.listing's formulas of a molecule's calibrated masses, written to out_counts and out_mass.

    The formulas of the merged windows are listed first, by _list_tables;
    then the library formulas and neighbours its lookups find, into hits
    and hit_kinds, that _list_tables did not list. Listing stops once more
    are listed than out_mass holds, which windows wider than PROBE_WIDTH
    times CANDIDATE_PPM first probe for, counting around the pooled mass in
    ever wider ranges; the true formula's verdict is then found by listing
    only around its own mass and by the lookups, and its rank by mass error
    by counting around the pooled mass, ever further up to where the true
    formula lies, until MAX_READ_CANDIDATES lie closer, and adding the
    lookups' formulas _enumerable says _list_tables does not list.

    Returns:
        How many are listed (len(out_mass) + 1 when listing stopped), the
        true formula's place among those written (-1 if not listed or not
        written), whether it is listed, how many listed formulas lie closer
        to the calibrated pooled mass than it, and that pooled mass.
    """
    k = len(masses)
    calibrated = np.empty(k)
    for j in range(k):
        calibrated[j] = masses[j] * (1 - offsets[j] * 1e-6)
    pooled = _median(masses)
    pooled_calibrated = _median(calibrated)
    per_setup = 1 + k + len(MISREADS)
    near = np.empty(per_setup)
    near[0] = pooled_calibrated
    for j in range(k):
        near[1 + j] = calibrated[j]
    for j in range(len(MISREADS)):
        near[1 + k + j] = pooled_calibrated + MISREADS[j]
    look_mid, enumeration_mid = _median(look), _median(enumeration)
    widths, look_widths = np.empty(per_setup), np.empty(per_setup)
    widest = 0.0
    for j in range(per_setup):
        own_enumeration = enumeration[j - 1] if 1 <= j <= k else enumeration_mid
        own_look = look[j - 1] if 1 <= j <= k else look_mid
        ppm = near[j] * CANDIDATE_PPM * 1e-6
        widths[j], look_widths[j] = max(ppm, own_enumeration), max(ppm, own_look)
        widest = max(widest, widths[j] / ppm)
    lows, highs = np.empty(2 * per_setup), np.empty(2 * per_setup)
    for j in range(per_setup):  # the as-given masses' CANDIDATE_PPM windows, as fs._candidates merges them in
        center = pooled if j == 0 else (masses[j - 1] if j <= k else pooled + MISREADS[j - 1 - k])
        lows[j], highs[j] = center * (1 - CANDIDATE_PPM * 1e-6), center * (1 + CANDIDATE_PPM * 1e-6)
        lows[per_setup + j], highs[per_setup + j] = near[j] - widths[j], near[j] + widths[j]
    order = _stable_order(lows)
    merged_lows, merged_highs = np.empty(2 * per_setup), np.empty(2 * per_setup)
    windows = 0
    for i in order:
        if windows and lows[i] <= merged_highs[windows - 1]:
            merged_highs[windows - 1] = max(merged_highs[windows - 1], highs[i])
        else:
            merged_lows[windows], merged_highs[windows] = lows[i], highs[i]
            windows += 1
    merged_lows, merged_highs = merged_lows[:windows], merged_highs[:windows]
    near, widths, look_widths = _distinct_windows(near, widths, look_widths)  # a repeated one lists nothing new
    true_mass = 0.0
    for e in range(10):
        true_mass += true_counts[e] * ELEMENT_MASSES[e]
    true_error = abs(true_mass - pooled_calibrated) / pooled_calibrated * 1e6
    true_key = _formula_key(true_counts)
    lib_counts, lib_masses, lib_keys = library
    n1_counts, n1_masses, n1_keys = neighbours
    fits = True
    if widest > PROBE_WIDTH:  # wide windows: first probe whether the list fits at all
        half = pooled_calibrated * CANDIDATE_PPM * 1e-6
        span = max(pooled_calibrated - merged_lows[0], merged_highs[windows - 1] - pooled_calibrated)
        while True:
            closer, is_true = _count_around(pooled_calibrated, half, merged_lows, merged_highs, bounds, tables, golden,
                                            reach, near, widths, pooled_calibrated, true_counts, np.inf, out_counts,
                                            out_mass)
            if closer + is_true > len(out_mass):
                fits = False
                break
            if half >= span:
                break
            half = min(span, PROBE_GROWTH * half)
    found = _lookups(near, look_widths, widths, hyp_center, hyp_window, hyp_neighbours, lib_masses, n1_masses, hits,
                     hit_kinds) if fits else -1
    tally = np.zeros(5, np.int64)
    tally[2] = -1
    fits = found >= 0 and _list_tables(merged_lows, merged_highs, merged_lows, merged_highs, bounds, tables, golden,
                                       reach, near, widths, pooled_calibrated, true_counts, true_error, out_counts,
                                       out_mass, tally, False)
    if fits and found == 0:
        ahead = 0
        if tally[4]:
            for i in range(tally[1]):
                if i != tally[2] and abs(out_mass[i] - pooled_calibrated) / pooled_calibrated * 1e6 < true_error:
                    ahead += 1
        return tally[0], tally[2], tally[4] == 1, ahead, pooled_calibrated
    if fits:  # the lookups' formulas the tables did not list, each once
        written = tally[1]
        listed_keys = np.empty(written, np.int64)
        for i in range(written):
            listed_keys[i] = _formula_key(out_counts[i])
        listed_keys = listed_keys[_stable_order(listed_keys)]
        hit_keys = np.empty(found, np.int64)
        for i in range(found):
            hit_keys[i] = lib_keys[hits[i]] if hit_kinds[i] == 0 else n1_keys[hits[i]]
        by_key = _stable_order(hit_keys)
        previous = np.int64(-1)
        for i in by_key:
            key = hit_keys[i]
            if key == previous:
                continue
            previous = key
            place = _lower_bound(listed_keys, key, 0, written)
            if place < written and listed_keys[place] == key:
                continue
            if tally[1] == len(out_mass):
                fits = False
                break
            counts = lib_counts[hits[i]] if hit_kinds[i] == 0 else n1_counts[hits[i]]
            mass = lib_masses[hits[i]] if hit_kinds[i] == 0 else n1_masses[hits[i]]
            for e in range(10):
                out_counts[tally[1], e] = counts[e]
            out_mass[tally[1]] = mass
            if key == true_key:
                tally[2], tally[4] = tally[1], 1
            tally[1] += 1
            tally[0] += 1
        if fits:
            ahead = 0
            if tally[4]:
                for i in range(tally[1]):
                    if i != tally[2] and abs(out_mass[i] - pooled_calibrated) / pooled_calibrated * 1e6 < true_error:
                        ahead += 1
            return tally[0], tally[2], tally[4] == 1, ahead, pooled_calibrated
    # Too many to list: the verdict around the true formula's own mass and among the lookups' formulas
    _, listed_true = _count_around(true_mass, EDGE, merged_lows, merged_highs, bounds, tables, golden, reach, near,
                                   widths, pooled_calibrated, true_counts, true_error, out_counts, out_mass)
    if not listed_true:
        listed_true = _looked_up(true_counts, near, look_widths, widths, hyp_center, hyp_window, hyp_neighbours,
                                 library, neighbours)
    ahead = 0
    if listed_true:  # around the pooled mass, ever further up to where the true formula lies
        full = true_error * pooled_calibrated * 1e-6 + EDGE
        half = min(full, pooled_calibrated * CANDIDATE_PPM * 1e-6)
        while True:
            ahead, _ = _count_around(pooled_calibrated, half, merged_lows, merged_highs, bounds, tables, golden, reach,
                                     near, widths, pooled_calibrated, true_counts, true_error, out_counts, out_mass)
            if ahead > MAX_READ_CANDIDATES or half >= full:
                break
            half = min(full, PROBE_GROWTH * half)
        if ahead <= MAX_READ_CANDIDATES:
            ahead += _looked_up_ahead(true_key, true_error, pooled_calibrated, near, look_widths, widths, hyp_center,
                                      hyp_window, hyp_neighbours, library, neighbours, bounds, tables, golden, reach,
                                      merged_lows, merged_highs)
    return len(out_mass) + 1, -1, listed_true, min(ahead, MAX_READ_CANDIDATES), pooled_calibrated


# ---- Peaks and items ----

@numba.njit(nogil=True)
def _fragment_peaks(mzs, intensities, ppm, floor, out):
    """fs._fragment_peaks' choice, as m/z written to `out`, most intense first; returns how many."""
    n = len(mzs)
    order = _stable_order(mzs)
    sorted_mz, sorted_intensity = np.empty(n), np.empty(n)
    for i in range(n):
        sorted_mz[i], sorted_intensity[i] = mzs[order[i]], intensities[order[i]]
    keep = np.ones(n, np.bool_)
    for shift in ISOTOPE_SHIFTS:
        for peak in range(n):
            if not keep[peak]:
                continue
            tolerance = max(sorted_mz[peak] * ppm * 1e-6, floor)
            lighter = _lower_bound(sorted_mz, sorted_mz[peak] - shift - tolerance, 0, n)
            last = _upper_bound(sorted_mz, sorted_mz[peak] - shift + tolerance, 0, n)
            if last > lighter:
                top = sorted_intensity[lighter]
                for i in range(lighter + 1, last):
                    top = max(top, sorted_intensity[i])
                if top >= fs.ISOTOPE_SHARE * sorted_intensity[peak]:
                    keep[peak] = False
    kept = np.empty(n, np.int64)
    count = 0
    for peak in range(n):
        if keep[peak]:
            kept[count] = peak
            count += 1
    weight = np.empty(count)
    for i in range(count):
        weight[i] = -sorted_intensity[kept[i]]
    chosen = _stable_order(weight)
    count = min(count, len(out))
    for i in range(count):
        out[i] = sorted_mz[kept[chosen[i]]]
    return count


@numba.njit(nogil=True)
def _select_rows(rows, peak_mzs, peak_intensities, first_peak, end_peak, ppm, floor, out_mz, out_count):
    """_fragment_peaks of each of `rows`, whose peaks are peak_mzs[first_peak[row]:end_peak[row]]."""
    for row in rows:
        span = slice(first_peak[row], end_peak[row])
        out_count[row] = _fragment_peaks(peak_mzs[span], peak_intensities[span], ppm[row], floor[row], out_mz[row])


@numba.njit(nogil=True)
def _items(read_rows, ion, selected_mz, selected_count, charge, ppm, floor, adduct, family, genuine_table):
    """fs._items' fragments and gaps of a molecule's read spectra and fs._representatives' choice, by ion.

    Args:
        read_rows: The molecule's read spectra, in their order.
        ion: Each read spectrum's ion: its row of the molecule's distinct gained atoms.

    Clusters span the items of all fs.PEAKS_PER_SPECTRUM peaks; each is read
    by its best-ranked item among the top PEAKS_READ, if it holds one.

    Returns:
        Per representative, grouped by ion: kind, intensity rank, target,
        tolerance, ion, family and genuineness.
    """
    total = 0
    for row in read_rows:
        k = selected_count[row]
        total += k + k * (k - 1) // 2
    kind = np.empty(total, np.int64)
    rank = np.empty(total, np.int64)
    target = np.empty(total)
    tolerance = np.empty(total)
    key = np.empty(total, np.int64)
    origin = np.empty(total, np.int64)
    m = 0
    for spectrum in range(len(read_rows)):  # fs._evidence
        row = read_rows[spectrum]
        k = selected_count[row]
        mzs = selected_mz[row, :k]
        tolerances = np.maximum(mzs * ppm[row] * 1e-6, floor[row])
        for i in range(k):
            kind[m], rank[m], target[m], tolerance[m] = 0, i, mzs[i] + charge[row] * main.ELECTRON_MASS, tolerances[i]
            key[m], origin[m] = adduct[row] * 2, spectrum
            m += 1
        for i in range(k):
            for j in range(i + 1, k):
                gap = abs(mzs[i] - mzs[j])
                if LOSS_LOW <= gap <= LOSS_HIGH:
                    kind[m], rank[m], target[m] = 1, j, gap
                    tolerance[m] = math.hypot(tolerances[i], tolerances[j])
                    key[m], origin[m] = adduct[row] * 2 + 1, spectrum
                    m += 1
    order = _stable_order(target[:m])  # fs._clusters: by key, then target
    by_key = np.empty(m)
    for i in range(m):
        by_key[i] = key[order[i]]
    order = order[_stable_order(by_key)]
    cluster = np.empty(m, np.int64)
    clusters = -1
    for i in range(m):
        item = order[i]
        if i == 0 or key[item] != key[order[i - 1]] or target[item] - target[order[i - 1]] > tolerance[item]:
            clusters += 1
        cluster[item] = clusters
    best = np.full(clusters + 1, -1)
    for item in range(m):  # fs._representatives: the best-ranked, the first on a tie
        if rank[item] < PEAKS_READ and (best[cluster[item]] < 0 or rank[item] < rank[best[cluster[item]]]):
            best[cluster[item]] = item
    best = best[best >= 0]
    by_ion = np.empty(len(best))
    for i in range(len(best)):
        by_ion[i] = ion[origin[best[i]]]
    chosen = best[_stable_order(by_ion)]
    item_family = np.empty(len(chosen), np.int64)
    genuine = np.empty(len(chosen))
    for i in range(len(chosen)):
        item = chosen[i]
        item_family[i] = family[read_rows[origin[item]]]
        genuine[i] = genuine_table[item_family[i], kind[item], rank[item]]
    return (kind[chosen], rank[chosen], target[chosen], tolerance[chosen], ion[origin[chosen]], item_family,
            genuine)


@numba.njit(nogil=True)
def _ions_of(read_rows, row_gained):
    """Each read spectrum's row among the distinct gained atoms of the molecule's read spectra, and those atoms."""
    gained = np.zeros((len(read_rows), N_ION), np.int64)
    ion = np.empty(len(read_rows), np.int64)
    distinct = 0
    for spectrum in range(len(read_rows)):
        row = read_rows[spectrum]
        found = -1
        for d in range(distinct):
            same = True
            for e in range(N_ION):
                if gained[d, e] != row_gained[row, e]:
                    same = False
                    break
            if same:
                found = d
                break
        if found < 0:
            gained[distinct] = row_gained[row]
            found = distinct
            distinct += 1
        ion[spectrum] = found
    return ion, gained[:distinct].copy()


# ---- Parts ----

@numba.njit(nogil=True)
def _bitsets(ions, formable, tops, words):
    """Rows offsets[e] + k: candidates whose ion holds at least k of element e (row offsets[e]: every formable one)."""
    offsets = np.zeros(N_ION + 1, np.int64)
    for e in range(N_ION):
        offsets[e + 1] = offsets[e] + tops[e] + 1
    bits = np.zeros((offsets[N_ION], words), np.uint64)
    for c in range(ions.shape[0]):
        if formable[c]:
            bit = ONE << np.uint64(c & 63)
            for e in range(N_ION):
                bits[offsets[e] + ions[c, e], c >> 6] |= bit
    for e in range(N_ION):
        for k in range(tops[e] - 1, -1, -1):
            for w in range(words):
                bits[offsets[e] + k, w] |= bits[offsets[e] + k + 1, w]
    return bits, offsets


@numba.njit(nogil=True)
def _held_counts(bits, offsets, tops, words, top_mass):
    """Heteroatom counts some candidate's ion holds, lighter than top_mass, and who holds them, sorted by mass.

    A depth-first walk over N O P S F Cl Br I, rarest first, stops at a
    count no candidate holds, as no candidate holds more.

    Returns:
        Per row its counts (N O P S F Cl Br I), mass, share of twice the
        RDBE (N + P - halogens) and holders' bitset.
    """
    capacity = 256
    counts = np.zeros((capacity, 8), np.int64)
    masses = np.zeros(capacity)
    holders = np.zeros((capacity, words), np.uint64)
    stack = np.zeros((9, words), np.uint64)
    stack[0] = bits[0]
    current = np.zeros(8, np.int64)
    level_mass = np.zeros(9)
    m, level = 0, 0
    current[0] = -1
    while level >= 0:
        current[level] += 1
        e = RAREST_FIRST[level]
        v = current[level]
        mass = level_mass[level] + v * ION_MASSES[e]
        if v > tops[e] or mass > top_mass:
            level -= 1
            continue
        nonzero = v == 0
        if v == 0:
            stack[level + 1] = stack[level]
        else:
            row = offsets[e] + v
            for w in range(words):
                x = stack[level, w] & bits[row, w]
                stack[level + 1, w] = x
                nonzero |= x != 0
        if not nonzero:
            level -= 1
            continue
        if level < 7:
            level_mass[level + 1] = mass
            level += 1
            current[level] = -1
            continue
        if m == capacity:
            capacity *= 2
            grown_counts, grown_masses = np.zeros((capacity, 8), np.int64), np.zeros(capacity)
            grown_holders = np.zeros((capacity, words), np.uint64)
            grown_counts[:m], grown_masses[:m], grown_holders[:m] = counts[:m], masses[:m], holders[:m]
            counts, masses, holders = grown_counts, grown_masses, grown_holders
        for j in range(8):
            counts[m, 7 - j] = current[j]
        masses[m] = mass
        holders[m] = stack[8]
        m += 1
    order = _stable_order(masses[:m])
    sorted_counts, sorted_masses = np.empty((m, 8), np.int64), np.empty(m)
    raising, sorted_holders = np.empty(m, np.int64), np.empty((m, words), np.uint64)
    for i in range(m):
        o = order[i]
        sorted_counts[i], sorted_masses[i], sorted_holders[i] = counts[o], masses[o], holders[o]
        raising[i] = counts[o, 0] + counts[o, 2] - counts[o, 4] - counts[o, 5] - counts[o, 6] - counts[o, 7]
    return sorted_counts, sorted_masses, raising, sorted_holders


@numba.njit(nogil=True)
def _mass_index(masses, top):
    """The first row of sorted `masses` at each HELD_STEP of mass up to `top`."""
    index = np.empty(int(top / HELD_STEP) + 2, np.int64)
    row = 0
    for b in range(len(index)):
        while row < len(masses) and masses[row] < b * HELD_STEP:
            row += 1
        index[b] = row
    return index


@numba.njit(nogil=True)
def _first_held(masses, index, value):
    """The first row of sorted `masses` with a mass of at least `value`, from its _mass_index."""
    if value <= 0:
        return 0
    b = int(value / HELD_STEP)
    if b >= len(index):
        return len(masses)
    row = index[b]
    while row < len(masses) and masses[row] < value:
        row += 1
    return row


@numba.njit(nogil=True)
def _class(error, tolerance):
    """EXPLAINED within tolerance, as fs._scores reads a float32 error; a decoy window's class; -1 for neither."""
    if abs(np.float32(error)) <= tolerance:
        return EXPLAINED
    decoy = int(abs(error) // (2 * tolerance))
    if 1 <= decoy <= DECOYS:
        return decoy - 1 + (DECOYS if error < 0 else 0)
    return -1


@numba.njit(nogil=True)
def _near_boundary(error, tolerance):
    """Whether an error found from a part's table mass lies too near a _class boundary to decide its class.

    The table sums a part's heteroatoms in another order than
    fs._nearest_part, which differs by far less than this margin.
    """
    ratio = abs(error) / (2 * tolerance)
    return abs(ratio - 0.5) < BOUNDARY or abs(ratio - math.floor(ratio + 0.5)) < BOUNDARY


@numba.njit(nogil=True)
def _ordinal(error, tolerance):
    """A number that rises as error falls, equal within one _class and within each gap between classes."""
    if abs(np.float32(error)) <= tolerance:
        return 2 * DECOYS + 2
    decoy = min(int(abs(error) // (2 * tolerance)), DECOYS + 1)
    return DECOYS + 1 - decoy if error > 0 else 2 * DECOYS + 3 + decoy


@numba.njit(nogil=True)
def _fragment_side(target, tolerance, floor, tops, bits, offsets, counts, masses, raising, holders, held_index,
                   classes, ch):
    """Fills `classes` with the candidates holding a part in each class, every candidate's error being the same."""
    words = classes.shape[1]
    window = (2 * DECOYS + 2) * tolerance
    m = len(masses)
    most_raising = 0
    for i in range(m):
        most_raising = max(most_raising, raising[i]) if i else raising[i]
    for na in range(tops[10] + 1):
        for k in range(tops[11] + 1):
            metal = na * ION_MASSES[10] + k * ION_MASSES[11]
            low, high = target - window - metal, target + window - metal
            need = floor + na + k  # a metal counts as a hydrogen does
            for c in range(tops[0] + 1):
                mass_c = c * ION_MASSES[0]
                if mass_c > high:
                    break
                for h in range(tops[1] + 1):
                    base = mass_c + h * ION_MASSES[1]
                    if base > high or 2 * c + 2 + most_raising - h < need:
                        break
                    row = _first_held(masses, held_index, low - base)
                    stop = high - base
                    if row >= m or masses[row] > stop:
                        continue
                    rc, rh, rna, rk = offsets[0] + c, offsets[1] + h, offsets[10] + na, offsets[11] + k
                    held_any = False
                    for w in range(words):
                        ch[w] = bits[rc, w] & bits[rh, w] & bits[rna, w] & bits[rk, w]
                        held_any |= ch[w] != 0
                    if not held_any:  # no candidate holds this many carbons and hydrogens
                        continue
                    head = metal + c * ION_MASSES[0] + h * ION_MASSES[1]
                    while row < m and masses[row] <= stop:
                        if 2 * c + 2 + raising[row] - h >= need:
                            error = target - (head + masses[row])
                            if _near_boundary(error, tolerance):  # the sum fs._nearest_part makes decides
                                mass = head
                                for j in range(8):
                                    mass += counts[row, j] * ION_MASSES[2 + j]
                                error = target - mass
                            cls = _class(error, tolerance)
                            if cls >= 0:
                                for w in range(words):
                                    classes[cls, w] |= holders[row, w] & ch[w]
                        row += 1


@numba.njit(nogil=True)
def _or_range(classes, cls, held, a, b):
    """classes[cls] |= held over candidates a..b, inclusive."""
    wa, wb = a >> 6, b >> 6
    for w in range(wa, wb + 1):
        mask = ALL
        if w == wa:
            mask &= ALL << np.uint64(a & 63)
        if w == wb and (b & 63) != 63:
            mask &= (ONE << np.uint64((b & 63) + 1)) - ONE
        classes[cls, w] |= held[w] & mask


@numba.njit(nogil=True)
def _loss_side(target, tolerance, tops, bits, offsets, counts, masses, raising, holders, held_index, rdbe_bits,
               rdbe_low, rdbe_high, ion_mass, clusters, classes, ch, held):
    """Fills `classes` with the candidates whose ion loses a light formula to leave a part in each class.

    A candidate's error is the target less its ion's mass and plus the
    loss's, so for each loss the candidates of a class, sorted by mass,
    form a run, found by binary search.
    """
    window = (2 * DECOYS + 2) * tolerance
    m = len(masses)
    for cluster in range(len(clusters) - 1):
        c0, c1 = clusters[cluster], clusters[cluster + 1]
        w0, w1 = c0 >> 6, ((c1 - 1) >> 6) + 1
        low_all, high_all = ion_mass[c0] - target - window, ion_mass[c1 - 1] - target + window
        if high_all < 0:
            continue
        for na in range(tops[10] + 1):
            for k in range(tops[11] + 1):
                metal = na * ION_MASSES[10] + k * ION_MASSES[11]
                low, high = low_all - metal, high_all - metal
                for c in range(tops[0] + 1):
                    mass_c = c * ION_MASSES[0]
                    if mass_c > high:
                        break
                    for h in range(tops[1] + 1):
                        base = mass_c + h * ION_MASSES[1]
                        if base > high:
                            break
                        row = _first_held(masses, held_index, low - base)
                        stop = high - base
                        if row >= m or masses[row] > stop:
                            continue
                        rc, rh, rna, rk = offsets[0] + c, offsets[1] + h, offsets[10] + na, offsets[11] + k
                        held_any = False
                        for w in range(w0, w1):
                            ch[w] = bits[rc, w] & bits[rh, w] & bits[rna, w] & bits[rk, w]
                            held_any |= ch[w] != 0
                        if not held_any:
                            continue
                        head = metal + c * ION_MASSES[0] + h * ION_MASSES[1]
                        while row < m and masses[row] <= stop:
                            r = 2 * c + raising[row] - h - na - k  # what the loss takes from twice the RDBE
                            if r <= rdbe_high:
                                rr = r - rdbe_low if r > rdbe_low else 0
                                nonzero = False
                                for w in range(w0, w1):
                                    v = holders[row, w] & ch[w] & rdbe_bits[rr, w]
                                    held[w] = v
                                    nonzero |= v != 0
                                if nonzero:
                                    lost = head
                                    for j in range(8):
                                        lost += counts[row, j] * ION_MASSES[2 + j]
                                    x = target + lost  # the ion mass whose part has no error
                                    i = _lower_bound(ion_mass, x - window, c0, c1)
                                    end = _upper_bound(ion_mass, x + window, c0, c1)
                                    while i < end:
                                        o = _ordinal(target - (ion_mass[i] - lost), tolerance)
                                        lo, hi = i, end - 1
                                        if _ordinal(target - (ion_mass[hi] - lost), tolerance) == o:
                                            lo = hi
                                        while lo < hi:
                                            mid = (lo + hi + 1) >> 1
                                            if _ordinal(target - (ion_mass[mid] - lost), tolerance) == o:
                                                lo = mid
                                            else:
                                                hi = mid - 1
                                        cls = _class(target - (ion_mass[i] - lost), tolerance)
                                        if cls >= 0:
                                            _or_range(classes, cls, held, i, lo)
                                        i = lo + 1
                            row += 1


@numba.njit(nogil=True)
def _rdbe_bitsets(ions, formable, words):
    """Rows j: candidates whose ion, less a loss taking low + j from twice the RDBE, keeps a part's floor."""
    n = ions.shape[0]
    room = np.zeros(n, np.int64)
    low, high = 1 << 40, -(1 << 40)
    for c in range(n):
        room[c] = (2 * ions[c, 0] + 2 + ions[c, 2] + ions[c, 4] - ions[c, 1] - ions[c, 6] - ions[c, 7] - ions[c, 8]
                   - ions[c, 9] - ions[c, 10] - ions[c, 11]) - RDBE_FLOORS[0]
        if formable[c]:
            low, high = min(low, room[c]), max(high, room[c])
    if high < low:
        return np.zeros((1, words), np.uint64), 0, -1
    rdbe_bits = np.zeros((high - low + 1, words), np.uint64)
    for c in range(n):
        if formable[c]:
            rdbe_bits[room[c] - low, c >> 6] |= ONE << np.uint64(c & 63)
    for j in range(high - low - 1, -1, -1):
        for w in range(words):
            rdbe_bits[j, w] |= rdbe_bits[j + 1, w]
    return rdbe_bits, low, high


@numba.njit(nogil=True)
def _side(target, kind, lightest, heaviest):
    """0 to search an item's part, 1 its ion's loss, -1 to leave it unread."""
    if target <= FRAGMENT_SIDE_MASS:
        return 0
    if kind == 0 and lightest - target <= LOSS_SIDE_MASS and heaviest - target <= TABLE_MASS - 1:
        return 1
    return -1


@numba.njit(nogil=True)
def _gains_heteroatoms(gained):
    """Whether an adduct adds or takes any of N O P S F Cl Br I."""
    for e in range(2, 10):
        if gained[e] != 0:
            return True
    return False


@numba.njit(nogil=True)
def _score(counts, item_ion, ion_gained, kind, rank, target, tolerance, genuine, explained_out, hits_out):
    """Every candidate's summed fs._scores per VARIANTS, and how many items it explains.

    Candidates must be sorted by mass, and items grouped by item_ion, their
    ion's row of ion_gained. When explained_out has rows, each candidate's
    explained flag and decoy hits per item are written there, -1 hits for
    an item not read.

    Returns:
        The scores, one row per VARIANTS, the explained counts, and how
        many items were read.
    """
    n, items = counts.shape[0], len(target)
    words = (n + 63) >> 6
    scores = np.zeros((len(VARIANTS), n))
    explained_count = np.zeros(n, np.int64)
    base = np.zeros(len(VARIANTS))
    classes = np.zeros((CLASSES, words), np.uint64)
    ch = np.zeros(words, np.uint64)
    held = np.zeros(words, np.uint64)
    ions = np.zeros((n, N_ION), np.int64)
    formable = np.zeros(n, np.bool_)
    ion_mass = np.zeros(n)
    tops = np.zeros(N_ION, np.int64)
    table = np.empty(CLASSES)
    member = np.zeros(len(VARIANTS), np.bool_)
    debug = explained_out.shape[0] > 0
    # How heavy a heteroatom count each ion's items search, and one table of the counts candidates hold, for the
    # ions gaining no heteroatom: its holders are the candidates themselves, formable or not, and C, H, Na and K
    # bitsets of each ion then keep its formable ones
    groups = 0
    for item in range(items):
        groups += item == 0 or item_ion[item] != item_ion[item - 1]
    group_top = np.zeros(groups)
    shared_top, group = 0.0, -1
    for item in range(items):
        ion = item_ion[item]
        if item == 0 or ion != item_ion[item - 1]:
            group += 1
            lightest, heaviest = 0.0, 0.0
            for e in range(N_ION):
                lightest += ((np.int64(counts[0, e]) if e < 10 else 0) + ion_gained[ion, e]) * ION_MASSES[e]
                heaviest += ((np.int64(counts[n - 1, e]) if e < 10 else 0) + ion_gained[ion, e]) * ION_MASSES[e]
        side = _side(target[item], kind[item], lightest, heaviest)
        window = (2 * DECOYS + 2) * tolerance[item]
        if side == 0:
            group_top[group] = max(group_top[group], min(target[item] + window, TABLE_MASS))
        elif side == 1:
            group_top[group] = max(group_top[group], min(heaviest - target[item] + window, TABLE_MASS))
        if not _gains_heteroatoms(ion_gained[ion]):
            shared_top = max(shared_top, group_top[group])
    for c in range(n):
        for e in range(N_ION):
            ions[c, e] = np.int64(counts[c, e]) if e < 10 else 0
            tops[e] = max(tops[e], ions[c, e])
    formable[:] = True
    shared_bits, shared_offsets = _bitsets(ions, formable, tops, words)
    shared = _held_counts(shared_bits, shared_offsets, tops, words, shared_top)
    shared_index = _mass_index(shared[1], shared_top)
    item, read, group = 0, 0, -1
    while item < items:
        ion, end = item_ion[item], item
        while end < items and item_ion[end] == ion:
            end += 1
        group += 1
        tops[:] = 0
        for c in range(n):
            ok, mass = True, 0.0
            for e in range(N_ION):
                v = (np.int64(counts[c, e]) if e < 10 else 0) + ion_gained[ion, e]
                ions[c, e] = v
                ok &= v >= 0
                mass += v * ION_MASSES[e]
            formable[c], ion_mass[c] = ok, mass
            if ok:
                for e in range(N_ION):
                    tops[e] = max(tops[e], ions[c, e])
        bits, offsets = _bitsets(ions, formable, tops, words)
        if _gains_heteroatoms(ion_gained[ion]):
            het_counts, het_masses, raising, holders = _held_counts(bits, offsets, tops, words, group_top[group])
            held_index = _mass_index(het_masses, group_top[group])
        else:
            het_counts, het_masses, raising, holders = shared
            held_index = shared_index
        rdbe_bits, rdbe_low, rdbe_high = _rdbe_bitsets(ions, formable, words)
        breaks = np.zeros(n + 1, np.int64)
        count = 1
        for c in range(1, n):
            if ion_mass[c] - ion_mass[c - 1] > CLUSTER_GAP:
                breaks[count] = c
                count += 1
        breaks[count] = n
        clusters = breaks[:count + 1]
        for i in range(item, end):
            side = _side(target[i], kind[i], ion_mass[0], ion_mass[n - 1])
            if side < 0:
                if debug:
                    hits_out[:, i] = -1
                continue
            read += 1
            classes[:] = 0
            if side == 1:
                _loss_side(target[i], tolerance[i], tops, bits, offsets, het_counts, het_masses, raising, holders,
                           held_index, rdbe_bits, rdbe_low, rdbe_high, ion_mass, clusters, classes, ch, held)
            else:
                _fragment_side(target[i], tolerance[i], RDBE_FLOORS[kind[i]], tops, bits, offsets, het_counts,
                               het_masses, raising, holders, held_index, classes, ch)
            g = genuine[i]
            missed = np.log(1 - g)
            for hits in range(CLASSES):  # fs._scores, less what a miss scores
                table[hits] = np.log(g / ((hits + 0.5) / (2 * DECOYS + 1)) + 1 - g) - missed
            member[0], member[1], member[2], member[3] = True, kind[i] == 0, kind[i] == 1, rank[i] < 3
            for v in range(len(VARIANTS)):
                if member[v]:
                    base[v] += missed
            for w in range(words):
                ex = classes[EXPLAINED, w]
                if debug:
                    for b in range(min(64, n - w * 64)):
                        bit = ONE << np.uint64(b)
                        explained_out[w * 64 + b, i] = (ex & bit) != 0
                        hits = 0
                        for cls in range(EXPLAINED):
                            hits += (classes[cls, w] & bit) != 0
                        hits_out[w * 64 + b, i] = hits
                if ex == 0:
                    continue
                p0, p1, p2, p3, p4 = np.uint64(0), np.uint64(0), np.uint64(0), np.uint64(0), np.uint64(0)
                for cls in range(EXPLAINED):  # bit-sliced count of the decoy windows holding a part
                    x = classes[cls, w]
                    t0 = p0 & x
                    p0 ^= x
                    t1 = p1 & t0
                    p1 ^= t0
                    t2 = p2 & t1
                    p2 ^= t1
                    t3 = p3 & t2
                    p3 ^= t2
                    p4 ^= t3
                while ex:
                    b = np.uint64(trailing_zeros(ex))
                    hits = ((p0 >> b) & ONE) | (((p1 >> b) & ONE) << ONE) | (((p2 >> b) & ONE) << np.uint64(2)) \
                        | (((p3 >> b) & ONE) << np.uint64(3)) | (((p4 >> b) & ONE) << np.uint64(4))
                    c = w * 64 + np.int64(b)
                    delta = table[np.int64(hits)]
                    for v in range(len(VARIANTS)):
                        if member[v]:
                            scores[v, c] += delta
                    explained_count[c] += 1
                    ex &= ex - ONE
        item = end
    for v in range(len(VARIANTS)):
        for c in range(n):
            scores[v, c] += base[v]
    return scores, explained_count, read


# ---- Calibration ----

@numba.njit(nogil=True)
def _nearest_error(ion, target, window, rdbe_floor):
    """fs._nearest_part's error without decoys: the target less the closest part's mass within `window`, else inf.

    A part holds no more of each element than `ion`, a metal counting as a
    hydrogen, and twice an RDBE of at least `rdbe_floor`; its heteroatoms
    are summed rarest first and its mass in ION_ELEMENTS order, as
    ffm._enumerate and fs._nearest_part sum them.
    """
    best = np.inf
    current = np.zeros(8, np.int64)  # I Br Cl F S P O N, as RAREST_FIRST
    level_mass = np.zeros(9)
    for na in range(ion[10] + 1):
        for k in range(ion[11] + 1):
            metal = na * ION_MASSES[10] + k * ION_MASSES[11]
            low, high = target - window - metal, target + window - metal
            need = rdbe_floor + na + k
            level = 0
            current[0] = -1
            while level >= 0:
                current[level] += 1
                e = RAREST_FIRST[level]
                mass = level_mass[level] + current[level] * ION_MASSES[e]
                if current[level] > ion[e] or mass > high:
                    level -= 1
                    continue
                if level < 7:
                    level_mass[level + 1] = mass
                    level += 1
                    current[level] = -1
                    continue
                halogens = current[0] + current[1] + current[2] + current[3]
                for c in range(ion[0] + 1):
                    rest = mass + c * ION_MASSES[0]
                    if rest > high:
                        break
                    first_h = max(0, math.ceil((low - rest) / ION_MASSES[1]))
                    last_h = min(ion[1], math.floor((high - rest) / ION_MASSES[1]))
                    for h in range(first_h, last_h + 1):
                        if 2 * c + 2 + current[7] + current[5] - h - halogens < need:
                            continue
                        part = (metal + c * ION_MASSES[0] + h * ION_MASSES[1] + current[7] * ION_MASSES[2]
                                + current[6] * ION_MASSES[3] + current[5] * ION_MASSES[4] + current[4] * ION_MASSES[5]
                                + current[3] * ION_MASSES[6] + current[2] * ION_MASSES[7] + current[1] * ION_MASSES[8]
                                + current[0] * ION_MASSES[9])
                        if abs(target - part) < abs(best):
                            best = target - part
    return best


@numba.njit(nogil=True)
def _calibration_kernel(rows, selected_mz, selected_count, charge, ions, out):
    """_nearest_error of each selected fragment of `rows` within fs.CALIBRATION_SEARCH, as float32, as fs._errors."""
    ppm, floor = fs.CALIBRATION_SEARCH
    for row in rows:
        for j in range(selected_count[row]):
            mz = selected_mz[row, j]
            out[row, j] = np.float32(_nearest_error(ions[row], mz + charge[row] * main.ELECTRON_MASS,
                                                    max(mz * ppm * 1e-6, floor), RDBE_FLOORS[0]))


def _calibration_errors(peaks: fs.Peaks, rows: np.ndarray, adducts: np.ndarray, counts: np.ndarray,
                        families: np.ndarray, modes: np.ndarray, ions: dict) -> pd.DataFrame:
    """fs._calibration_errors of train's `rows`: each fragment peak's error from the nearest part of its own ion.

    Peaks are chosen as for scoring, with fs.CALIBRATION_SEARCH as the
    tolerance, and their parts searched as far.

    Args:
        peaks: Holds the rows' peaks.
        rows: Train rows, sorted.
        adducts, counts, families, modes: Each row's adduct, its formula's
            counts of ffm.ELEMENTS, instrument family and ion mode.
        ions: _reading_ions.
    """
    reading = [ions[adduct] for adduct in adducts]
    charge = np.array([ion[2] for ion in reading], np.int64)
    ion_counts = np.zeros((len(rows), N_ION), np.int64)
    ion_counts[:, :10] = counts
    ion_counts += np.array([ion[1] for ion in reading], np.int64).reshape(len(rows), N_ION)
    place = np.searchsorted(peaks.rows, rows)
    local = np.arange(len(rows))
    selected_mz = np.zeros((len(rows), fs.PEAKS_PER_SPECTRUM))
    selected_count = np.zeros(len(rows), np.int64)
    _select_rows(local, peaks.mzs, peaks.intensities, peaks.offsets[place], peaks.offsets[place + 1],
                 np.full(len(rows), fs.CALIBRATION_SEARCH[0]), np.full(len(rows), fs.CALIBRATION_SEARCH[1]),
                 selected_mz, selected_count)
    errors = np.full((len(rows), fs.PEAKS_PER_SPECTRUM), np.inf, np.float32)
    chunks = np.array_split(local, main.N_JOBS * 4)
    with ThreadPoolExecutor(main.N_JOBS) as pool:
        list(pool.map(lambda chunk: _calibration_kernel(chunk, selected_mz, selected_count, charge, ion_counts,
                                                        errors), chunks))
    taken = np.arange(fs.PEAKS_PER_SPECTRUM)[None, :] < selected_count[:, None]
    frame = pd.DataFrame({"family": np.repeat(families, selected_count), "mode": np.repeat(modes, selected_count),
                          "target": (selected_mz + charge[:, None] * main.ELECTRON_MASS)[taken],
                          "error_da": errors[taken]})
    frame["error_ppm"] = frame["error_da"] / frame["target"] * 1e6
    return frame


# ---- Ranking ----

@numba.njit(nogil=True)
def _rank(tiers, errors, true):
    """The true formula's rank by tier, then mass error, as fs._ranking counts it."""
    ahead = 0
    for c in range(len(tiers)):
        if tiers[c] < tiers[true] or (tiers[c] == tiers[true] and errors[c] < errors[true]):
            ahead += 1
    return ahead + 1


@numba.njit(nogil=True)
def _summarize(scores, explained_count, read, errors, true, margins, out_gap, out_kept, out_kept_true, out_rank,
               out_misses):
    """fs._tiers and fs._ranking of each variant and margin, and of the fewest misses ("count_both")."""
    n = scores.shape[1]
    tiers = np.empty(n)
    for v in range(len(VARIANTS)):
        best = scores[v].max()
        if true >= 0:
            out_gap[v] = best - scores[v, true]
        for j in range(margins.shape[1]):
            kept = 0
            for c in range(n):
                keep = scores[v, c] >= best - margins[v, j]
                kept += keep
                tiers[c] = 0.0 if keep else best - scores[v, c]
            out_kept[v, j] = kept
            if true >= 0:
                out_kept_true[v, j] = scores[v, true] >= best - margins[v, j]
                out_rank[v, j] = _rank(tiers, errors, true)
    fewest = read - explained_count.max()
    kept = 0
    for c in range(n):
        tiers[c] = read - explained_count[c]
        kept += tiers[c] == fewest
    out_misses[0] = kept
    if true >= 0:
        out_misses[1] = tiers[true] == fewest
        out_misses[2] = _rank(tiers, errors, true)


@numba.njit(nogil=True)
def _first_formulas(tiers, errors, counts, out_top, out_top_found):
    """Writes the len(out_top) formulas of `counts` first by tier, then by error, earlier ones first on a tie."""
    taken = np.zeros(len(tiers), np.bool_)
    for k in range(min(len(out_top), len(tiers))):
        first = -1
        for i in range(len(tiers)):
            if not taken[i] and (first < 0 or tiers[i] < tiers[first]
                                 or (tiers[i] == tiers[first] and errors[i] < errors[first])):
                first = i
        taken[first] = True
        out_top[k], out_top_found[k] = counts[first], True


@numba.njit(nogil=True)
def _score_block(molecules, mol_start, mol_end, mol_bounds, mol_usable, true_counts, row_mass, row_offset, row_read,
                 row_charge, row_ppm, row_floor, row_adduct, row_family, row_gained, row_look, row_enumeration,
                 row_hypotheses, hyp_center, hyp_window, hyp_neighbours, selected_mz, selected_count, lists,
                 genuine_table, margins, out_n, out_listed, out_ahead, out_pooled, out_read, out_spectra, out_reps,
                 out_reps_read, out_gap, out_kept, out_kept_true, out_rank, out_misses, out_top, out_top_found):
    """Lists, reads and scores each of `molecules`, of one fold whose _fold_lists are `lists`, writing their fields
    of the out_ arrays.

    out_top holds a molecule's FIRST_FORMULAS first formulas, as its cut
    ranks them: those both's main margin keeps by their mass error to its
    pooled calibrated mass, then the dropped ones by how far below the best
    they score; by mass error alone when it is not read. None
    (out_top_found false) past what it lists, or when it lists none or
    more than MAX_READ_CANDIDATES."""
    listed_counts = np.zeros((MAX_READ_CANDIDATES, 10), np.int16)
    listed_mass = np.zeros(MAX_READ_CANDIDATES)
    hits, hit_kinds = np.empty(LOOKUP_ROOM, np.int64), np.empty(LOOKUP_ROOM, np.int64)
    no_flags = np.zeros((0, 0), np.bool_)
    no_hits = np.zeros((0, 0), np.int8)
    for m in molecules:
        first, last = mol_start[m], mol_end[m]
        hypotheses = slice(row_hypotheses[first], row_hypotheses[last])
        n, true, listed_true, ahead, pooled = _list_molecule(
            row_mass[first:last], row_offset[first:last], row_look[first:last], row_enumeration[first:last],
            hyp_center[hypotheses], hyp_window[hypotheses], hyp_neighbours[hypotheses], mol_bounds[m], lists[0],
            lists[1], lists[2], lists[3], lists[4], true_counts[m], listed_counts, listed_mass, hits, hit_kinds)
        out_n[m], out_listed[m], out_ahead[m], out_pooled[m] = n, listed_true, ahead, pooled
        read_rows = np.empty(last - first, np.int64)
        spectra = 0
        for row in range(first, last):
            if row_read[row]:
                read_rows[spectra] = row
                spectra += 1
        read_rows = read_rows[:spectra]
        out_spectra[m] = spectra
        if n == 0 or n > MAX_READ_CANDIDATES:
            continue
        if not mol_usable[m] or len(read_rows) == 0:
            errors = np.empty(n)
            for i in range(n):
                errors[i] = abs(listed_mass[i] - pooled)
            _first_formulas(np.zeros(n), errors, listed_counts, out_top[m], out_top_found[m])
            continue
        ion, gained = _ions_of(read_rows, row_gained)
        kind, rank, target, tolerance, item_ion, _, genuine = _items(
            read_rows, ion, selected_mz, selected_count, row_charge, row_ppm, row_floor, row_adduct, row_family,
            genuine_table)
        out_reps[m] = len(kind)
        order = _stable_order(listed_mass[:n])
        counts, masses = np.empty((n, 10), np.int16), np.empty(n)
        true_sorted = -1
        for i in range(n):
            counts[i], masses[i] = listed_counts[order[i]], listed_mass[order[i]]
            if order[i] == true:
                true_sorted = i
        scores, explained_count, read = _score(counts, item_ion, gained, kind, rank, target, tolerance, genuine,
                                               no_flags, no_hits)
        out_read[m], out_reps_read[m] = True, read
        errors = np.empty(n)
        for i in range(n):
            errors[i] = abs(masses[i] - pooled) / pooled * 1e6
        _summarize(scores, explained_count, read, errors, true_sorted, margins, out_gap[m], out_kept[m],
                   out_kept_true[m], out_rank[m], out_misses[m])
        best = scores[0].max()
        tiers = np.empty(n)
        for i in range(n):
            tiers[i] = 0.0 if scores[0, i] >= best - margins[0, MAIN_SHARE] else best - scores[0, i]
        _first_formulas(tiers, errors, counts, out_top[m], out_top_found[m])


def _block_outputs(molecules: int) -> dict[str, np.ndarray]:
    """_score_block's out_ arrays for `molecules`, in its order: what an unread molecule keeps until filled."""
    shape = (molecules, len(VARIANTS), len(KEEP_SHARES))
    return {"n": np.zeros(molecules, np.int64), "listed": np.zeros(molecules, np.bool_),
            "ahead": np.zeros(molecules, np.int64), "pooled": np.full(molecules, np.nan),
            "read": np.zeros(molecules, np.bool_), "spectra": np.zeros(molecules, np.int64),
            "reps": np.zeros(molecules, np.int64), "reps_read": np.zeros(molecules, np.int64),
            "gap": np.full((molecules, len(VARIANTS)), np.nan), "kept": np.zeros(shape, np.int64),
            "kept_true": np.zeros(shape, np.bool_), "rank": np.zeros(shape, np.int64),
            "misses": np.zeros((molecules, 3), np.int64),
            "top": np.zeros((molecules, FIRST_FORMULAS, 10), np.int16),
            "top_found": np.zeros((molecules, FIRST_FORMULAS), np.bool_)}


# ---- Data ----

def _reading_ions(adducts: pd.Index) -> dict:
    """fs._ion of each adduct, a dimer read as its monomer ion: molecules, gained atoms and charge, or None."""
    ions = {adduct: fs._ion(adduct) for adduct in adducts}
    return {adduct: None if ion is None else (1, ion[1], ion[2]) for adduct, ion in ions.items()}


@numba.njit(nogil=True)
def _keep_peaks(mzs, intensities, offsets, precursor_mz, out_mzs, out_intensities, out_counts):
    """fs._peaks' cut of spectra whose peaks are mzs[offsets[i]:offsets[i + 1]]: below the precursor less
    fs.PRECURSOR_GAP, and at least fs.MIN_INTENSITY of the base peak. Returns how many peaks it kept."""
    written = 0
    for row in range(len(offsets) - 1):
        base = 0.0
        for i in range(offsets[row], offsets[row + 1]):
            base = max(base, intensities[i])
        start = written
        for i in range(offsets[row], offsets[row + 1]):
            if mzs[i] < precursor_mz[row] - fs.PRECURSOR_GAP and intensities[i] >= fs.MIN_INTENSITY * base:
                out_mzs[written], out_intensities[written] = mzs[i], intensities[i]
                written += 1
        out_counts[row] = written - start
    return written


def _peaks_key(path: Path, metadata, rows: np.ndarray, precursor_mz: np.ndarray) -> str:
    """What _read_peaks of the rows depends on: them and their precursor m/z, the file's name, size and row
    groups, and the code that reads and keeps their peaks."""
    code = "".join(inspect.getsource(getattr(part, "py_func", part)) for part in (_read_peaks, _keep_peaks, fs.Peaks))
    groups = [(metadata.row_group(g).num_rows, metadata.row_group(g).total_byte_size)
              for g in range(metadata.num_row_groups)]
    layout = f"{path.name} {path.stat().st_size} {metadata.num_rows} {groups} {main.PEAK_COLUMNS}"
    digest = hashlib.sha256()
    for part in (code.encode(), layout.encode(), np.asarray(rows, np.int64).tobytes(),
                 np.asarray(precursor_mz, np.float64)[rows].tobytes()):
        digest.update(part)
    return digest.hexdigest()


def _read_peaks(data_dir: Path, rows: np.ndarray, precursor_mz: np.ndarray, name: str = "train.parquet",
                cache: Path | None = None) -> fs.Peaks:
    """fs._peaks of the sorted `rows` of data_dir's `name`, decoding its row groups on main.N_JOBS threads.

    Every row group is decoded, near a minute for train's, so with `cache`
    the peaks are kept there by _peaks_key and read back from it.
    """
    path = data_dir / name
    metadata = pq.ParquetFile(path).metadata
    kept = cache / f"{_peaks_key(path, metadata, rows, precursor_mz)}.pickle" if cache is not None else None
    if kept is not None and kept.is_file():
        return pickle.loads(kept.read_bytes())
    firsts = np.concatenate([[0], np.cumsum([metadata.row_group(g).num_rows for g in range(metadata.num_row_groups)])])

    def read(group: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        local = rows[(rows >= firsts[group]) & (rows < firsts[group + 1])] - firsts[group]
        if not len(local):
            return np.zeros(0), np.zeros(0), np.zeros(0, np.int64)
        table = pq.ParquetFile(path).read_row_group(group, columns=main.PEAK_COLUMNS).take(local)
        lists = table.column("ms2_mzs").combine_chunks()
        values = table.column("ms2_normalized_intensities").combine_chunks()
        offsets = lists.offsets.to_numpy().astype(np.int64)
        if lists.null_count or values.null_count or not (values.offsets.to_numpy() == offsets).all():
            raise ValueError("A spectrum's peaks are missing, or its m/z values and intensities differ in number")
        mzs = lists.values.to_numpy(zero_copy_only=False)
        intensities = values.values.to_numpy(zero_copy_only=False)
        kept_mzs, kept_intensities = np.empty(offsets[-1] - offsets[0]), np.empty(offsets[-1] - offsets[0])
        counts = np.zeros(len(local), np.int64)
        kept = _keep_peaks(mzs, intensities, offsets, precursor_mz[firsts[group] + local], kept_mzs,
                           kept_intensities, counts)
        return kept_mzs[:kept].copy(), kept_intensities[:kept].copy(), counts

    with ThreadPoolExecutor(main.N_JOBS) as pool:
        parts = list(pool.map(read, range(metadata.num_row_groups)))
    counts = np.concatenate([part[2] for part in parts])
    peaks = fs.Peaks(rows, np.concatenate([part[0] for part in parts]), np.concatenate([part[1] for part in parts]),
                     np.concatenate([[0], np.cumsum(counts)]))
    if kept is not None:
        cache.mkdir(parents=True, exist_ok=True)
        temporary = kept.with_suffix(".tmp")
        temporary.write_bytes(pickle.dumps(peaks, protocol=pickle.HIGHEST_PROTOCOL))
        temporary.replace(kept)
    return peaks


@dataclass(frozen=True)
class Molecules:
    """The arrays _score_block reads of some molecules' spectra, the molecules in source order, and what describes them."""

    start: np.ndarray  # each molecule's first spectrum
    end: np.ndarray
    bounds: np.ndarray  # most atoms of each ELEMENTS its candidates may hold
    usable: np.ndarray  # whether its formula is one candidates can be
    true_counts: np.ndarray
    rows: np.ndarray  # train row of each spectrum
    mass: np.ndarray
    offset: np.ndarray  # ppm the spectrum's instrument reads high, as its fold's library has it
    read: np.ndarray  # whether the spectrum is read: a fragment tolerance of its family and mode, and an ion
    charge: np.ndarray
    ppm: np.ndarray
    floor: np.ndarray
    adduct: np.ndarray
    family: np.ndarray  # place in fs.HIGH_RESOLUTION, -1 for other families
    gained: np.ndarray  # ION_ELEMENTS its adduct adds, a dimer read as its monomer
    look: np.ndarray  # Da, the spectrum's lookup window (formula_lists.row_windows)
    enumeration: np.ndarray  # Da, its enumeration window
    hypotheses: np.ndarray  # each spectrum's first hypothesis, then the end (formula_lists.row_hypotheses)
    hyp_center: np.ndarray  # Da, a hypothesis' calibrated mass
    hyp_window: np.ndarray  # Da, its window
    hyp_neighbours: np.ndarray  # whether neighbours are looked up at it
    fold: np.ndarray  # each molecule's CV fold
    frame: pd.DataFrame  # per molecule: source, fold, place, formula, true mass, library and main family


def _molecules(data: ffm.TrainData, libraries: dict, policies: dict, ions: dict, tolerances: dict, rows: np.ndarray
               ) -> Molecules:
    """Molecules' spectra among train's `rows`, grouped by source, as _score_block reads them, each fold's spectra
    windowed and read at the hypotheses of its policy.

    A molecule without a formula, as a test molecule, is read and ranked
    with no true formula to find."""
    rows = rows[np.argsort(data.sources[rows], kind="stable")]
    sources = data.sources[rows]
    start = np.flatnonzero(np.concatenate([[True], sources[1:] != sources[:-1]]))
    end = np.concatenate([start[1:], [len(rows)]])
    first = rows[start]
    codes = data.formula_codes[first]
    folds = data.folds[rows]
    offset = np.zeros(len(rows))
    for fold in np.unique(folds):
        here = folds == fold
        offset[here] = libraries[fold]["offsets"][data.offset_groups[rows[here]]]
    adducts = data.train["adduct"].cat.codes.to_numpy()[rows]
    reading = [ions[adduct] for adduct in data.train["adduct"].cat.categories]
    has_ion = np.array([ion is not None for ion in reading] + [False])  # code -1, a missing adduct, reads last
    gained = np.array([np.zeros(N_ION, np.int64) if ion is None else ion[1] for ion in reading]
                      + [np.zeros(N_ION, np.int64)])
    charge = np.array([0 if ion is None else ion[2] for ion in reading] + [0])
    families = data.family[rows]
    modes = data.train["ionization_mode"].to_numpy()[rows].astype(str)
    ppm, floor = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    for (family, mode), (family_ppm, family_floor) in tolerances.items():
        here = (families == family) & (modes == mode)
        ppm[here], floor[here] = family_ppm, family_floor
    family_index = np.full(len(rows), -1, np.int64)
    for column, family in enumerate(fs.HIGH_RESOLUTION):
        family_index[families == family] = column
    owner = np.repeat(np.arange(len(start)), end - start)
    commonest = (pd.DataFrame({"molecule": owner, "family": families}).value_counts().rename("spectra").reset_index()
                 .sort_values(["molecule", "spectra", "family"], ascending=[True, False, True])
                 .drop_duplicates("molecule"))  # Series.mode's choice: the most spectra, the first name on a tie
    frame = pd.DataFrame({
        "source": sources[start], "fold": data.folds[first], "place": data.places[first],
        "formula": np.where(codes >= 0, np.asarray(data.formulas, dtype=object)[codes], None),
        "true_mass": np.where(codes >= 0, data.formula_masses[codes], np.nan),
        "spectra": end - start, "library_name": data.train["ingest_lib"].to_numpy()[first].astype(str),
        "family": commonest["family"].to_numpy()})
    adducts = adducts.astype(np.int64)
    look, enumeration = np.zeros(len(rows)), np.zeros(len(rows))
    per_row, centers, windows, neighboured = np.zeros(len(rows), np.int64), [], [], []
    spectra = fl._spectra(data, rows)
    for fold in np.unique(folds):  # rows of a molecule share its fold, so each fold's hypotheses stay in row order
        here = np.flatnonzero(folds == fold)
        look[here], enumeration[here] = fl.row_windows(policies[fold], spectra.iloc[here])
        starts, c, w, n = fl.row_hypotheses(policies[fold], spectra.iloc[here], offset[here], look[here],
                                            enumeration[here])
        per_row[here] = np.diff(starts)
        centers.append((here, starts, c, w, n))
    hypotheses = np.concatenate([[0], np.cumsum(per_row)])
    hyp_center, hyp_window = np.zeros(hypotheses[-1]), np.zeros(hypotheses[-1])
    hyp_neighbours = np.zeros(hypotheses[-1], np.bool_)
    for here, starts, c, w, n in centers:
        place = np.repeat(hypotheses[here], np.diff(starts)) + (np.arange(starts[-1]) - np.repeat(starts[:-1],
                                                                                                 np.diff(starts)))
        hyp_center[place], hyp_window[place], hyp_neighbours[place] = c, w, n
    return Molecules(
        start=start, end=end,
        bounds=np.stack([np.maximum(libraries[fold]["bounds"], fs.BOUND_FLOORS) for fold in data.folds[first]]),
        usable=np.where(codes >= 0, data.formula_usable[codes], True),
        true_counts=np.where(codes[:, None] >= 0, data.formula_counts[codes], 0).astype(np.int64), rows=rows,
        mass=data.mass[rows], offset=offset, read=has_ion[adducts] & np.isfinite(ppm),
        charge=charge[adducts].astype(np.int64), ppm=np.nan_to_num(ppm), floor=np.nan_to_num(floor),
        adduct=np.where(adducts >= 0, adducts, len(reading)).astype(np.int64), family=family_index,
        gained=gained[adducts].astype(np.int64), look=look, enumeration=enumeration, hypotheses=hypotheses,
        hyp_center=hyp_center, hyp_window=hyp_window, hyp_neighbours=hyp_neighbours, fold=data.folds[first],
        frame=frame)


def _selected(molecules: Molecules, peaks: fs.Peaks) -> tuple[np.ndarray, np.ndarray]:
    """Each read spectrum's fs._fragment_peaks, as m/z most intense first, and how many."""
    place = np.searchsorted(peaks.rows, molecules.rows)
    read = np.flatnonzero(molecules.read)
    if len(read) and not (peaks.rows[place[read]] == molecules.rows[read]).all():
        raise ValueError("A read spectrum's peaks were not read")
    first = np.zeros(len(molecules.rows), np.int64)
    end = np.zeros(len(molecules.rows), np.int64)
    first[read], end[read] = peaks.offsets[place[read]], peaks.offsets[place[read] + 1]
    selected_mz = np.zeros((len(molecules.rows), fs.PEAKS_PER_SPECTRUM))
    selected_count = np.zeros(len(molecules.rows), np.int64)
    chunks = np.array_split(read, main.N_JOBS * 8)
    with ThreadPoolExecutor(main.N_JOBS) as pool:
        list(pool.map(lambda chunk: _select_rows(chunk, peaks.mzs, peaks.intensities, first, end, molecules.ppm,
                                                 molecules.floor, selected_mz, selected_count), chunks))
    return selected_mz, selected_count


def _score_all(molecules: Molecules, selected: tuple, lists: dict, genuine_table: np.ndarray, margins: np.ndarray
               ) -> dict[str, np.ndarray]:
    """_score_block's out_ arrays of every molecule, blocks of BLOCK molecules of one fold on main.N_JOBS threads.

    `lists` holds each fold's _fold_lists. A molecule left unread keeps
    every candidate, ranked by mass error.
    """
    out = _block_outputs(len(molecules.start))
    order = np.argsort(-(molecules.end - molecules.start), kind="stable")  # many spectra first, for balance
    blocks = []
    for fold in np.unique(molecules.fold):
        mine = order[molecules.fold[order] == fold]
        blocks += [(fold, mine[i:i + BLOCK]) for i in range(0, len(mine), BLOCK)]
    spectra = molecules.end - molecules.start
    blocks.sort(key=lambda block: -spectra[block[1][0]])

    def score(block: tuple) -> None:
        fold, members = block
        _score_block(members, molecules.start, molecules.end, molecules.bounds, molecules.usable,
                     molecules.true_counts, molecules.mass, molecules.offset, molecules.read, molecules.charge,
                     molecules.ppm, molecules.floor, molecules.adduct, molecules.family, molecules.gained,
                     molecules.look, molecules.enumeration, molecules.hypotheses, molecules.hyp_center,
                     molecules.hyp_window, molecules.hyp_neighbours, *selected, lists[fold], genuine_table, margins,
                     *out.values())

    with ThreadPoolExecutor(main.N_JOBS) as pool:
        for done, _ in enumerate(pool.map(score, blocks), start=1):
            if done % max(len(blocks) // 10, 1) == 0:
                ffm._log(f"Scored {min(done * BLOCK, len(order)):,} of {len(order):,} molecules")
    unread = ~out["read"]
    rank = np.where(out["listed"], out["ahead"] + 1, 0)
    out["kept"][unread] = out["n"][unread, None, None]
    out["kept_true"][unread] = out["listed"][unread, None, None]
    out["rank"][unread] = rank[unread, None, None]
    out["misses"][unread] = np.column_stack([out["n"], out["listed"], rank])[unread]
    return out


def _genuineness(molecules: Molecules, selected: tuple) -> pd.DataFrame:
    """fs._genuineness of the molecules' items, read as _score_block reads them, against their own formulas."""
    records = []
    no_genuine = np.zeros((len(fs.HIGH_RESOLUTION), 2, fs.PEAKS_PER_SPECTRUM))
    for m in range(len(molecules.start)):
        rows = np.arange(molecules.start[m], molecules.end[m])
        read_rows = rows[molecules.read[rows]]
        if not len(read_rows) or not molecules.usable[m]:
            continue
        ion, gained = _ions_of(read_rows, molecules.gained)
        kind, rank, target, tolerance, item_ion, family, _ = _items(
            read_rows, ion, *selected, molecules.charge, molecules.ppm, molecules.floor, molecules.adduct,
            molecules.family, no_genuine)
        explained = np.zeros((1, len(kind)), np.bool_)
        hits = np.zeros((1, len(kind)), np.int8)
        _score(molecules.true_counts[m:m + 1].astype(np.int16), item_ion, gained, kind, rank, target, tolerance,
               np.full(len(kind), 0.5), explained, hits)
        read = hits[0] >= 0
        records.append(pd.DataFrame({"family": np.array(fs.HIGH_RESOLUTION)[family[read]], "kind": kind[read],
                                     "rank": rank[read], "explained": explained[0, read],
                                     "chance": fs._chance(hits[0, read].astype(np.int64))}))
    columns = {"family": np.zeros(0, object), "kind": np.zeros(0, np.int64), "rank": np.zeros(0, np.int64),
               "explained": np.zeros(0, bool), "chance": np.zeros(0)}
    table = pd.concat([pd.DataFrame(columns), *records], ignore_index=True).groupby(["family", "kind", "rank"]).agg(
        items=("explained", "size"), explained=("explained", "mean"), chance=("chance", "mean")).reset_index()
    table["genuine"] = ((table["explained"] - table["chance"]) / (1 - table["chance"])).clip(*fs.GENUINE_BOUNDS)
    return table


def _genuine_table(genuineness: pd.DataFrame) -> np.ndarray:
    """fs._genuine_lookup as an array: family (fs.HIGH_RESOLUTION), kind and intensity rank."""
    lookup = fs._genuine_lookup(genuineness)
    table = np.full((len(fs.HIGH_RESOLUTION), 2, fs.PEAKS_PER_SPECTRUM), GENUINE_FLOOR)
    for (family, kind, rank), genuine in lookup.items():
        table[fs.HIGH_RESOLUTION.index(family), kind, rank] = genuine
    return table


def _margins(gaps: np.ndarray) -> np.ndarray:
    """Per variant, the margin keeping each of KEEP_SHARES of the calibration molecules' own formulas (fs._rules)."""
    return np.array([[float(pd.Series(gaps[:, v]).quantile(share)) for share in KEEP_SHARES]
                     for v in range(len(VARIANTS))])


def _rankings(frame: pd.DataFrame, out: dict) -> list[str]:
    """Adds fs._summary's count_, kept_, kept_true_ and rank_ columns of each ranking to frame; returns their names."""
    names = {"mass": (out["n"], out["listed"], np.where(out["listed"], out["ahead"] + 1, 0))}
    main_share = KEEP_SHARES.index(KEEP_SHARE)
    for v, variant in enumerate(VARIANTS):
        names[variant] = (out["kept"][:, v, main_share], out["kept_true"][:, v, main_share],
                          out["rank"][:, v, main_share])
    for j, share in enumerate(KEEP_SHARES):
        names[f"both_keep{share * 100:g}"] = (out["kept"][:, 0, j], out["kept_true"][:, 0, j], out["rank"][:, 0, j])
    names["count_both"] = tuple(out["misses"][:, i] for i in range(3))
    for name, (kept, kept_true, rank) in names.items():
        frame[f"count_{name}"] = out["n"]
        frame[f"kept_{name}"] = kept
        frame[f"kept_true_{name}"] = kept_true.astype(bool)
        frame[f"rank_{name}"] = rank
    return list(names)


def _compile() -> None:
    """Compiles the kernels on a tiny molecule, so that compiling overlaps reading the data."""
    bounds = np.maximum(np.array([20, 40, 3, 3, 0, 0, 0, 0, 0, 0]), np.zeros(10, np.int64))
    library, _ = ffm._parse(pd.Index(["C6H12O6", "C6H8N4O2", "C6H5Cl", "C7H7NO2"]))  # heavy and halogen rows too
    lists = {0: _fold_lists(fl.policy_of({}, {}, library, bounds), bounds)}
    mass = main._formula_mass("C6H12O6")
    molecules = Molecules(
        start=np.array([0]), end=np.array([1]), bounds=bounds[None, :].astype(np.int64), usable=np.array([True]),
        true_counts=np.array([[6, 12, 0, 6, 0, 0, 0, 0, 0, 0]], np.int64), rows=np.array([0]),
        mass=np.array([mass]), offset=np.zeros(1), read=np.array([True]), charge=np.array([1]),
        ppm=np.array([8.0]), floor=np.array([1e-3]), adduct=np.array([0]), family=np.array([1]),
        gained=np.array([[0, 1] + [0] * (N_ION - 2)], np.int64), look=np.array([0.01]), enumeration=np.zeros(1),
        hypotheses=np.array([0, 1]), hyp_center=np.array([mass + 0.5]), hyp_window=np.array([0.01]),
        hyp_neighbours=np.array([True]), fold=np.array([0]), frame=pd.DataFrame())
    peaks = fs.Peaks(np.array([0]), np.array([163.0601, 145.0495, 85.0284, 60.0211]), np.array([1.0, 0.5, 0.3, 0.2]),
                     np.array([0, 4]))
    selected = _selected(molecules, peaks)
    genuine_table = np.full((len(fs.HIGH_RESOLUTION), 2, fs.PEAKS_PER_SPECTRUM), 0.5)
    _score_all(molecules, selected, lists, genuine_table, np.ones((len(VARIANTS), len(KEEP_SHARES))))
    out_counts, out_mass = np.zeros((2, 10), np.int16), np.zeros(2)  # a list past its room
    _list_molecule(molecules.mass, molecules.offset, molecules.look, molecules.enumeration, molecules.hyp_center,
                   molecules.hyp_window, molecules.hyp_neighbours, bounds, *lists[0], molecules.true_counts[0],
                   out_counts, out_mass, np.empty(8, np.int64), np.empty(8, np.int64))
    _genuineness(molecules, selected)
    errors = np.full((1, fs.PEAKS_PER_SPECTRUM), np.inf, np.float32)
    ions = np.zeros((1, N_ION), np.int64)
    ions[0, :10], ions[0, 1] = molecules.true_counts[0], molecules.true_counts[0, 1] + 1
    _calibration_kernel(np.arange(1), *selected, molecules.charge, ions, errors)


def _scored_rows(data: ffm.TrainData, ions: dict) -> tuple[np.ndarray, np.ndarray]:
    """Train rows of the calibration molecules that calibrate, and of every other CV molecule, with a mass.

    The calibration molecules are fs.CALIBRATION_SOURCES of each fold after
    its first ffm.EVALUATION_SOURCES, as formula_from_spectrum's, and only
    their spectra fs._rows deems usable calibrate.
    """
    with_mass = np.isfinite(data.mass) & (data.formula_codes >= 0)
    calibration_place = ((data.places >= ffm.EVALUATION_SOURCES)
                         & (data.places < ffm.EVALUATION_SOURCES + fs.CALIBRATION_SOURCES))
    return (np.flatnonzero(fs._rows(data, ions)["calibration"]),
            np.flatnonzero((data.folds >= 0) & with_mass & ~calibration_place))


# ---- Report ----

def _rules_summary(policy: fl.Policy) -> dict:
    """What a fold's formula_lists.Policy learned: its hypotheses, sets and tables, in numbers."""
    kinds = np.concatenate([kinds for kinds, _, _, _ in policy.hypotheses.values()] + [np.zeros(0, np.int64)])
    neighboured = np.concatenate([n for _, _, n, _ in policy.hypotheses.values()] + [np.zeros(0, bool)])
    wide = np.concatenate([w for _, _, _, w in policy.hypotheses.values()] + [np.zeros(0, bool)])
    return {"labels": len(policy.hypotheses), "adduct_hypotheses": int((kinds == fl.ADDUCT).sum()),
            "shift_hypotheses": int((kinds == fl.SHIFT).sum()), "with_neighbours": int(neighboured.sum()),
            "wide": int(wide.sum()),
            "shifts_da": np.round(policy.shifts, 4).tolist(), "library": int(len(policy.library.keys)),
            "neighbours": int(len(policy.neighbours.keys)),
            "heavy_bounds": dict(zip(ffm.ELEMENTS, policy.heavy_bounds.tolist())),
            "heavy_min_mass": policy.heavy_min_mass,
            "halogen_bounds": dict(zip(ffm.ELEMENTS, policy.halogen_bounds.tolist())),
            "halogen_combos": int(len(policy.halogen_combos)), "halogen_min_mass": policy.halogen_min_mass,
            "window_keys": {"/".join(level): len(table) for level, table in policy.windows.items()}}


def _timed(seconds: dict, name: str, started: float) -> float:
    """Records the seconds since `started` as stage `name`, logs them and returns the time now."""
    now = time.time()
    seconds[name] = round(now - started, 1)
    ffm._log(f"{name}: {seconds[name]:.1f} s")
    return now


def run() -> dict:
    """Scores every CV molecule's candidate formulas with its spectra; writes formula_scoring_report.json and a table.

    The holdout's spectra are never read; each fold's molecules are listed
    from the library of the other folds, as formula_from_spectrum does.
    """
    started = time.time()
    seconds = {}
    compiling = threading.Thread(target=_compile, daemon=True)
    compiling.start()
    data_dir = main._data_dir()
    data = ffm._train_data(data_dir)
    libraries = ffm._libraries(data)
    ions = _reading_ions(data.train["adduct"].cat.categories)
    calibration_rows, evaluation_rows = _scored_rows(data, ions)
    readable = np.array([ions[adduct] is not None for adduct in data.train["adduct"].cat.categories] + [False])
    peak_rows = np.union1d(calibration_rows, evaluation_rows[
        readable[data.train["adduct"].cat.codes.to_numpy()[evaluation_rows]]
        & np.isin(data.family[evaluation_rows], fs.HIGH_RESOLUTION)])
    now = _timed(seconds, "read metadata and libraries", started)
    with_formula = (data.folds >= 0) & np.isfinite(data.mass) & (data.formula_codes >= 0)
    with_formula[with_formula] = data.formula_usable[data.formula_codes[with_formula]]
    rule_spectra = fl._spectra(data, np.flatnonzero(with_formula))
    policies = {fold: fl.fit(data, rule_spectra, library, fold) for fold, library in libraries.items()}
    del rule_spectra
    now = _timed(seconds, "list rules", now)
    lists = {fold: _fold_lists(policies[fold], np.maximum(library["bounds"], fs.BOUND_FLOORS))
             for fold, library in libraries.items()}
    now = _timed(seconds, "listing tables", now)

    peaks = _read_peaks(data_dir, peak_rows, data.mz)
    ffm._log(f"Kept {len(peaks.mzs):,} peaks of {len(peak_rows):,} spectra that may be fragments")
    now = _timed(seconds, "read peaks", now)

    compiling.join()
    now = _timed(seconds, "waited for compiling", now)
    single = np.array([fs._ion(adduct) is not None and fs._ion(adduct)[0] == 1
                       for adduct in data.train["adduct"].cat.categories] + [False])
    tolerance_rows = calibration_rows[single[data.train["adduct"].cat.codes.to_numpy()[calibration_rows]]]
    calibration = _calibration_errors(
        peaks, tolerance_rows, data.train["adduct"].to_numpy()[tolerance_rows].astype(str),
        data.formula_counts[data.formula_codes[tolerance_rows]], data.family[tolerance_rows],
        data.train["ionization_mode"].to_numpy()[tolerance_rows].astype(str), ions)
    tolerances = fs._tolerances(calibration, data.train["ionization_mode"].cat.categories)
    ffm._log("Fragment tolerances: " + ", ".join(f"{family} {mode} {ppm:.1f} ppm, {floor * 1e3:.2f} mDa"
                                                 for (family, mode), (ppm, floor) in tolerances.items()))
    now = _timed(seconds, "fragment tolerances", now)

    calibrators = _molecules(data, libraries, policies, ions, tolerances, calibration_rows)
    evaluated = _molecules(data, libraries, policies, ions, tolerances, evaluation_rows)
    calibrator_peaks = _selected(calibrators, peaks)
    evaluated_peaks = _selected(evaluated, peaks)
    del peaks
    now = _timed(seconds, "molecules and fragment peaks", now)

    genuineness = _genuineness(calibrators, calibrator_peaks)
    genuine_table = _genuine_table(genuineness)
    now = _timed(seconds, "genuineness", now)

    calibrated = _score_all(calibrators, calibrator_peaks, lists, genuine_table,
                            np.zeros((len(VARIANTS), len(KEEP_SHARES))))
    margins = _margins(calibrated["gap"])
    ffm._log(f"Margins from {int(np.isfinite(calibrated['gap'][:, 0]).sum()):,} calibration molecules: "
             + ", ".join(f"{variant} {margins[v, KEEP_SHARES.index(KEEP_SHARE)]:.2f}"
                         for v, variant in enumerate(VARIANTS)))
    now = _timed(seconds, "margins", now)

    out = _score_all(evaluated, evaluated_peaks, lists, genuine_table, margins)
    now = _timed(seconds, "scoring", now)

    frame = evaluated.frame
    frame["usable"] = evaluated.usable
    frame["pooled_calibrated_mass"] = out["pooled"]
    frame["read"], frame["spectra_read"] = out["read"], out["spectra"]
    frame["reps"], frame["reps_read"] = out["reps"], out["reps_read"]
    for v, variant in enumerate(VARIANTS):
        frame[f"gap_{variant}"] = out["gap"][:, v]
    names = _rankings(frame, out)
    frame["mass_bin"] = pd.cut(frame["true_mass"], ffm.MASS_EDGES, right=False)
    frame["previous"] = frame["place"] < ffm.EVALUATION_SOURCES  # the molecules formula_from_spectrum scored
    scored = frame[frame["usable"]]
    main_names = ("mass", "both", "both_keep95", "both_keep99", "count_both")
    report = {
        "run": {"finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seconds": seconds,
                "threads": main.N_JOBS, "fragment_side_mass": FRAGMENT_SIDE_MASS, "loss_side_mass": LOSS_SIDE_MASS,
                "max_read_candidates": MAX_READ_CANDIDATES, "keep_share": KEEP_SHARE, "keep_shares": KEEP_SHARES,
                "candidate_ppm": CANDIDATE_PPM, "decoys_per_side": DECOYS,
                "margins": {variant: dict(zip(map(str, KEEP_SHARES), margins[v].tolist()))
                            for v, variant in enumerate(VARIANTS)},
                "tolerances": {f"{family} {mode}": {"ppm": ppm, "floor_mda": floor * 1e3}
                               for (family, mode), (ppm, floor) in tolerances.items()}},
        "data": {"molecules": int(len(frame)), "scored": int(len(scored)), "spectra": int(len(evaluated.rows)),
                 "spectra_read": int(scored["spectra_read"].sum()), "read": int(scored["read"].sum()),
                 "listed_over_cap": int((scored["count_mass"] > MAX_READ_CANDIDATES).sum()),
                 "calibration_molecules": int(len(calibrators.start)),
                 "calibration_gaps": int(np.isfinite(calibrated["gap"][:, 0]).sum()),
                 "reps_per_read_molecule": ffm._distribution(scored.loc[scored["read"], "reps"]),
                 "reps_read_share": float(scored["reps_read"].sum() / max(scored["reps"].sum(), 1))},
        "list_rules": {str(fold): _rules_summary(policy) for fold, policy in policies.items()},
        "genuineness": genuineness.to_dict(orient="records"),
        "accuracy": {
            "overall": {name: fs._summary(scored, name) for name in names},
            "previous": {name: fs._summary(scored[scored["previous"]], name) for name in names},
            "read": {name: fs._summary(scored[scored["read"]], name) for name in main_names},
            "by_mass_bin": fs._grouped(scored, "mass_bin", main_names),
            "by_family": fs._grouped(scored, "family", main_names),
            "by_library": fs._grouped(scored, "library_name", main_names),
        },
    }
    report["run"]["seconds"]["total"] = round(time.time() - started, 1)
    (OUTPUT_DIR / "formula_scoring_report.json").write_text(json.dumps(report, indent=1, default=ffm._json_default)
                                                             + "\n")
    frame.drop(columns=["mass_bin"]).to_parquet(OUTPUT_DIR / "formula_scoring_molecules.parquet", index=False)
    summary = report["accuracy"]["overall"]
    ffm._log(f"{len(scored):,} molecules: formula listed {summary['mass']['covered']:.4f}, kept "
             f"{summary['both']['kept_true']:.4f} with candidates {summary['mass']['count']['median']:.0f} -> "
             f"{summary['both']['kept']['median']:.0f} (median); closest right {summary['mass']['top1']:.3f} -> "
             f"{summary['both']['top1']:.3f}; {report['run']['seconds']['total']:.0f} s")
    return report


if __name__ == "__main__":
    run()
