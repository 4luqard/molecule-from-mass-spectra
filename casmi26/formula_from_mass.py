"""Can a molecule's formula be found from its precursor m/z? Ranks candidate formulas by mass error.

Each evaluation molecule's mass is the one its spectra's precursor m/z and
adducts give, as pipeline.py's total-mass shortlist reads them. Every formula over
ELEMENTS within WINDOW_PPM of that mass is enumerated, checked for chemical
plausibility, and ranked by its mass error, closest first, as the "Peak by
Peak" artifact ranked fragment formulas. The rank of the true formula is
reported by mass, instrument, collision energy and library.

Each ranking is repeated after removing the average mass error of the
spectrum's instrument and ion mode, the median signed ppm error of such
spectra in the library.

Evaluation molecules are the first EVALUATION_SOURCES sources of each CV fold
of pipeline.py's split, so the holdout is never read. Element bounds, instrument
offsets and the library of known formulas come from the other folds, the
library pipeline.py's CV guesses from. Only train's metadata is read: no peak,
and never test.parquet.
"""
import io
import json
import lzma
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numba
import numpy as np
import pandas as pd

from casmi26 import pipeline as main

ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")
COLUMN = {element: column for column, element in enumerate(ELEMENTS)}
HILL_ORDER = ("C", "H", "Br", "Cl", "F", "I", "N", "O", "P", "S")
ELEMENT_MASSES = np.array([main.MONOISOTOPIC_MASSES[element] for element in ELEMENTS])
KEY_BITS = np.array([8, 9, 6, 7, 4, 4, 6, 4, 4, 4])  # bits of a formula's integer key each element's count takes
KEY_WEIGHTS = np.left_shift(1, np.concatenate([[0], np.cumsum(KEY_BITS)[:-1]])).astype(np.int64)
# Element/C ranges of Kind & Fiehn's seven golden rules (BMC Bioinformatics 8:105, 2007); iodine has none
RATIO_LOW = np.array([0.0, 0.2, 0, 0, 0, 0, 0, 0, 0, 0])
RATIO_HIGH = np.array([np.inf, 3.1, 1.3, 1.2, 0.3, 0.8, 1.5, 0.8, 0.8, np.inf])
WINDOW_PPM = main.MZ_TOLERANCE_PCT * 1e4  # 10 ppm, the shortlist's own window
NARROW_WINDOWS_PPM = (3.0, 5.0)  # narrower windows the candidate counts and coverage are also reported at
EVALUATION_SOURCES = 2_000  # per CV fold; pipeline.py scores the first VALIDATION_MOLECULES of them
BOUND_QUANTILE = 0.999  # share of library molecules whose count of a heteroatom the enumeration reaches
TOP_KS = (1, 3, 5, 10)
METHODS = ("rdbe", "golden", "library")  # candidates ranked: integer RDBE >= 0; also the golden rules; known formulas
MASS_EDGES = [0, 200, 300, 400, 500, 600, 800, np.inf]  # Da
CURVE_STEP = 50  # Da, width of the mass bins the curves are drawn over
CURVE_RANGE = (100, 1000)  # Da; lighter and heavier molecules join the first and last bins
ENERGY_EDGES = [0, 15, 25, 35, 50, 70, np.inf]  # eV
ERROR_EDGES = np.arange(-20, 20.25, 0.5)  # ppm, of the mass error histogram
ERROR_THRESHOLDS = (0.2, 1, 2, 3, 5, 10)  # ppm; within 0.2 is closer than a measurement, as a calculated m/z is
ERROR_BINS = [0, 0.5, 1, 2, 3, 5, 10, np.inf]  # ppm, of a molecule's actual mass error
HETEROATOM_LOOPS = (9, 8, 7, 6, 5, 4, 3, 2)  # columns of _enumerate's heteroatom loops, outermost first: I to N
SEARCH_SLACK = 1e-6  # Da searched past a window's edges, so that _enumerate's own tests decide there
PEAK_BY_PEAK = "KIIHNAFDWWCCQJ"  # the molecule the "Peak by Peak" artifact read
PEAK_BY_PEAK_MZ = 238.0377  # its [M+H]+ peak there, made by C10H9ClN3O2+
EXAMPLE_MASSES = (450, 750)  # Da, the range the example the closest formula gets wrong is drawn from
EXAMPLE_RANKS = (2, 6)  # true formula ranks that example may have
EXAMPLE_ROWS = 8  # candidates in an example's table
TYPICAL_MASSES = (300, 400)  # Da, the range the typical enveda-180 example is drawn from
META_COLUMNS = ["inchikey14", "molecular_formula", "adduct", "precursor_mz", "instrument_type",
                "collision_energy_ev", "ingest_lib", "ionization_mode"]
CATEGORIES = ["inchikey14", "molecular_formula", "adduct", "instrument_type", "ingest_lib", "ionization_mode"]
SOURCES_PATH = Path("train_sources.npy.xz")  # main._cached_train_sources' array, packed with the notebook
OUTPUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()

LOG_EVERY = 1_000  # molecules ranked between progress lines

_TABLES: dict[tuple[int, ...], tuple[np.ndarray, ...]] = {}  # _heteroatom_table's, by heteroatom bounds
_TABLES_LOCK = threading.Lock()


def _log(message: str) -> None:
    """Prints `message` after the date and time to the process's stdout, which Kaggle's log keeps."""
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", file=sys.__stdout__, flush=True)


# ---- Formulas ----

def _parse(formulas: pd.Index) -> tuple[np.ndarray, np.ndarray]:
    """Each formula's atoms of every ELEMENTS, and whether it is neutral, over ELEMENTS only and fits a key."""
    counts = np.zeros((len(formulas), len(ELEMENTS)), np.int64)
    usable = np.array(["+" not in formula and "-" not in formula for formula in formulas], dtype=bool)
    for row, formula in enumerate(formulas):
        for element, count in main.ELEMENT.findall(formula):
            if element in COLUMN:
                counts[row, COLUMN[element]] += int(count or 1)
            else:
                usable[row] = False
    return counts, usable & (counts < (1 << KEY_BITS)).all(axis=1)


def _hill(counts: np.ndarray, column: dict[str, int] = COLUMN, order: tuple[str, ...] = HILL_ORDER) -> str:
    """A formula in Hill order, e.g. "C10H8ClN3O2", from its counts of the elements `column` places."""
    return "".join(
        element + (str(count) if count > 1 else "")
        for element in order if (count := int(counts[column[element]]))
    )


def _twice_rdbe(counts: np.ndarray) -> np.ndarray:
    """Twice the rings plus double bonds of formulas, with P trivalent and S divalent."""
    halogens = counts[..., COLUMN["F"]] + counts[..., COLUMN["Cl"]] + counts[..., COLUMN["Br"]] + counts[..., COLUMN["I"]]
    return (2 * counts[..., COLUMN["C"]] + 2 + counts[..., COLUMN["N"]] + counts[..., COLUMN["P"]]
            - counts[..., COLUMN["H"]] - halogens)


@numba.njit(nogil=True)
def _is_golden(counts, ratio_low, ratio_high):
    """Whether a formula passes the golden rules' element/C ratio and HNOPS checks."""
    carbons = counts[0]
    if carbons == 0:
        return False
    for element in range(1, len(counts)):
        ratio = counts[element] / carbons
        if ratio < ratio_low[element] or ratio > ratio_high[element]:
            return False
    n, o, p, s = counts[2], counts[3], counts[4], counts[5]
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
def _enumerate(low, high, bounds, masses, ratio_low, ratio_high, out, golden, rdbe_floor, whole_rdbe):
    """Writes every formula over ELEMENTS with a mass in [low, high] Da and an RDBE of at least rdbe_floor / 2 to `out`.

    Heteroatoms are looped heaviest first, each loop ending once the mass
    passes `high`; carbon is looped last, over only the counts some number of
    hydrogens can close the gap for, and those hydrogens are computed.

    Args:
        low: Lightest mass, Da.
        high: Heaviest mass, Da.
        bounds: Most atoms of each element, ELEMENTS order.
        masses: ELEMENT_MASSES.
        ratio_low: RATIO_LOW.
        ratio_high: RATIO_HIGH.
        out: Rows each formula's counts of ELEMENTS are written to.
        golden: Set for each formula that also passes the golden rules; empty, and they are not checked.
        rdbe_floor: Least twice the RDBE written: 0 for a neutral molecule, -1 for an ion.
        whole_rdbe: Whether only whole RDBEs are written, as a closed-shell neutral molecule has.

    Returns:
        How many formulas were written, or -1 if more fit than `out` holds.
    """
    written = 0
    carbon, hydrogen = masses[0], masses[1]
    for i in range(bounds[9] + 1):
        mass_i = i * masses[9]
        if mass_i > high:
            break
        for br in range(bounds[8] + 1):
            mass_br = mass_i + br * masses[8]
            if mass_br > high:
                break
            for cl in range(bounds[7] + 1):
                mass_cl = mass_br + cl * masses[7]
                if mass_cl > high:
                    break
                for f in range(bounds[6] + 1):
                    mass_f = mass_cl + f * masses[6]
                    if mass_f > high:
                        break
                    for s in range(bounds[5] + 1):
                        mass_s = mass_f + s * masses[5]
                        if mass_s > high:
                            break
                        for p in range(bounds[4] + 1):
                            mass_p = mass_s + p * masses[4]
                            if mass_p > high:
                                break
                            for o in range(bounds[3] + 1):
                                mass_o = mass_p + o * masses[3]
                                if mass_o > high:
                                    break
                                for n in range(bounds[2] + 1):
                                    mass_n = mass_o + n * masses[2]
                                    if mass_n > high:
                                        break
                                    first_c = max(0, math.ceil((low - mass_n - bounds[1] * hydrogen) / carbon))
                                    last_c = min(bounds[0], math.floor((high - mass_n) / carbon))
                                    for c in range(first_c, last_c + 1):
                                        rest = mass_n + c * carbon
                                        first_h = max(0, math.ceil((low - rest) / hydrogen))
                                        last_h = min(bounds[1], math.floor((high - rest) / hydrogen))
                                        for h in range(first_h, last_h + 1):
                                            twice_rdbe = 2 * c + 2 + n + p - h - f - cl - br - i
                                            if twice_rdbe < rdbe_floor or (whole_rdbe and twice_rdbe % 2):
                                                continue
                                            if written == len(out):
                                                return -1
                                            for column, count in enumerate((c, h, n, o, p, s, f, cl, br, i)):
                                                out[written, column] = count
                                            if len(golden):
                                                golden[written] = _is_golden(out[written], ratio_low, ratio_high)
                                            written += 1
    return written


def _heteroatom_table(bounds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Every count of the heteroatoms within `bounds`, which _enumerate_by_table searches; built once per bounds.

    Returns:
        Per row, its counts of ELEMENTS past C and H, its mass summed in
        _enumerate's order and its place in _enumerate's loops, rows sorted
        by the parity of their share of twice the RDBE, then by mass; and
        the row each parity starts at, then the end.
    """
    key = tuple(int(bound) for bound in bounds[2:])
    if max(key) > np.iinfo(np.int8).max:
        raise ValueError(f"Heteroatom bounds {key} exceed the table's 8-bit counts")
    with _TABLES_LOCK:
        if key not in _TABLES:
            loops = HETEROATOM_LOOPS
            grid = np.indices([int(bounds[column]) + 1 for column in loops], dtype=np.int8).reshape(len(loops), -1)
            masses = np.zeros(grid.shape[1])
            for counts, column in zip(grid, loops):
                masses = masses + counts * ELEMENT_MASSES[column]
            counts = np.ascontiguousarray(grid[::-1].T)  # ELEMENTS order: N, O, P, S, F, Cl, Br, I
            parity = (counts[:, 0].astype(np.int64) + counts[:, 2] - counts[:, 4:].sum(axis=1)) % 2
            order = np.lexsort((masses, parity))
            _TABLES[key] = (counts[order], masses[order], order,
                            np.array([0, np.count_nonzero(parity == 0), len(order)]))
        return _TABLES[key]


@numba.njit(nogil=True)
def _table_pass(low, high, bounds, masses, table_counts, table_masses, table_ranks, starts, rdbe_floor, whole_rdbe,
                out, keys):
    """Counts _enumerate_by_table's formulas, writing them and their places in _enumerate's order while `out` has room."""
    written = 0
    carbon, hydrogen = masses[0], masses[1]
    heaviest = 0.0
    for parity in range(2):
        if starts[parity + 1] > starts[parity]:
            heaviest = max(heaviest, table_masses[starts[parity + 1] - 1])
    most_raising = bounds[2] + bounds[4]  # N and P each raise twice the RDBE by one, the most a row can
    for c in range(bounds[0] + 1):
        mass_c = c * carbon
        if mass_c > high + SEARCH_SLACK:
            break
        for h in range(max(0, math.ceil((low - SEARCH_SLACK - heaviest - mass_c) / hydrogen)), bounds[1] + 1):
            base = mass_c + h * hydrogen
            if base > high + SEARCH_SLACK or 2 * c + 2 + most_raising - h < rdbe_floor:
                break
            for parity in range(2):
                if whole_rdbe and parity != h % 2:
                    continue
                segment = table_masses[starts[parity]:starts[parity + 1]]
                first = starts[parity] + np.searchsorted(segment, low - base - SEARCH_SLACK)
                last = starts[parity] + np.searchsorted(segment, high - base + SEARCH_SLACK, side="right")
                for row in range(first, last):
                    # _enumerate's own tests, so that rounding at a window's edge decides as it does there
                    mass_n = table_masses[row]
                    first_c = max(0, math.ceil((low - mass_n - bounds[1] * hydrogen) / carbon))
                    last_c = min(bounds[0], math.floor((high - mass_n) / carbon))
                    rest = mass_n + c * carbon
                    first_h = max(0, math.ceil((low - rest) / hydrogen))
                    last_h = min(bounds[1], math.floor((high - rest) / hydrogen))
                    if c < first_c or c > last_c or h < first_h or h > last_h:
                        continue
                    halogens = (np.int64(table_counts[row, 4]) + table_counts[row, 5] + table_counts[row, 6]
                                + table_counts[row, 7])
                    twice_rdbe = 2 * c + 2 + np.int64(table_counts[row, 0]) + table_counts[row, 2] - h - halogens
                    if twice_rdbe < rdbe_floor or (whole_rdbe and twice_rdbe % 2):
                        continue
                    if written < len(out):
                        out[written, 0] = c
                        out[written, 1] = h
                        for column in range(table_counts.shape[1]):
                            out[written, 2 + column] = table_counts[row, column]
                        keys[written] = (table_ranks[row] * (bounds[0] + 1) + c) * (bounds[1] + 1) + h
                    written += 1
    return written


@numba.njit(nogil=True)
def _enumerate_by_table(low, high, bounds, masses, table_counts, table_masses, table_ranks, starts, ratio_low,
                        ratio_high, rdbe_floor, whole_rdbe):
    """_enumerate's formulas, in its order, found by searching a _heteroatom_table for what each C and H count leaves.

    Each count of carbon and hydrogen leaves a mass range for the
    heteroatoms, searched among the rows whose parity gives a whole RDBE
    when one is asked for. The searches cost the same at any mass, where
    _enumerate's heteroatom loops grow with every bound.

    Returns:
        Each formula's counts of ELEMENTS, and whether it passes the golden rules.
    """
    written = _table_pass(low, high, bounds, masses, table_counts, table_masses, table_ranks, starts, rdbe_floor,
                          whole_rdbe, np.empty((0, len(masses)), np.int16), np.empty(0, np.int64))
    out, keys = np.empty((written, len(masses)), np.int16), np.empty(written, np.int64)
    _table_pass(low, high, bounds, masses, table_counts, table_masses, table_ranks, starts, rdbe_floor, whole_rdbe,
                out, keys)
    out = out[np.argsort(keys)]
    golden = np.empty(written, np.bool_)
    for row in range(written):
        golden[row] = _is_golden(out[row], ratio_low, ratio_high)
    return out, golden


def _formulas(low: float, high: float, bounds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """_enumerate's formulas with a mass in [low, high] Da, and whether each passes the golden rules."""
    return _enumerate_by_table(low, high, bounds, ELEMENT_MASSES, *_heteroatom_table(bounds), RATIO_LOW, RATIO_HIGH,
                               0, True)


def _windows(masses: np.ndarray, window_ppm: float = WINDOW_PPM) -> list[list[float]]:
    """The `window_ppm` windows around `masses`, overlapping ones merged."""
    merged = []
    for mass in np.sort(masses):
        low, high = mass * (1 - window_ppm * 1e-6), mass * (1 + window_ppm * 1e-6)
        if merged and low <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], high)
        else:
            merged.append([low, high])
    return merged


def _candidates(masses: np.ndarray, bounds: np.ndarray, window_ppm: float = WINDOW_PPM
                ) -> tuple[np.ndarray, np.ndarray]:
    """Every formula within `window_ppm` of any of `masses`, and whether each passes the golden rules."""
    parts = [_formulas(low, high, bounds) for low, high in _windows(masses, window_ppm)]
    return np.concatenate([counts for counts, _ in parts]), np.concatenate([golden for _, golden in parts])


# ---- Ranking ----

def _rank(errors: np.ndarray, members: np.ndarray, true: int, window: float) -> tuple[np.ndarray, np.ndarray]:
    """How many `members` lie within `window` ppm of each mass, and the true formula's rank among them by error.

    Args:
        errors: Each candidate's absolute error from each mass, ppm, one row per mass.
        members: Which candidates the ranked set holds.
        true: The true formula's column, or -1 if no candidate is it.
        window: Widest error ranked, ppm.

    Returns:
        Per mass, the count, and the rank counted from 1, or 0 where the true formula is not among them.
    """
    inside = members & (errors <= window)
    counts = inside.sum(axis=1)
    if true < 0:
        return counts, np.zeros_like(counts)
    closer = (inside & (errors < errors[:, true:true + 1])).sum(axis=1)
    return counts, np.where(inside[:, true], closer + 1, 0)


def _ranks(errors: np.ndarray, sets: dict[str, np.ndarray], true: int, windows: dict) -> list[dict]:
    """_rank of each candidate set at each window, per mass, as "count_<set>[<suffix>]" and "rank_..." fields."""
    fields = {}
    for suffix, window in windows.items():
        for method, members in sets.items():
            fields[f"count_{method}{suffix}"], fields[f"rank_{method}{suffix}"] = _rank(errors, members, true, window)
    return [{name: int(values[row]) for name, values in fields.items()} for row in range(len(errors))]


def _evaluate(
    masses: np.ndarray, offsets: np.ndarray, true_key: int, bounds: np.ndarray, library: np.ndarray
) -> tuple[dict, list[dict]]:
    """Ranks a molecule's candidate formulas by their error from its pooled mass, then from each spectrum's.

    Args:
        masses: The molecule's mass that each of its spectra's precursor m/z and adduct give, Da.
        offsets: The average signed error of each spectrum's instrument, ppm, removed for "_calibrated" ranks.
        true_key: The integer key of its formula; -1 for one outside ELEMENTS.
        bounds: Most atoms of each element enumerated.
        library: Sorted keys of the formulas its library holds.

    Returns:
        _ranks at the pooled mass, the median of `masses`, at WINDOW_PPM and
        NARROW_WINDOWS_PPM, and at each spectrum's mass at WINDOW_PPM; both
        also with the offsets removed, at WINDOW_PPM.
    """
    started = time.perf_counter()
    calibrated = masses * (1 - offsets * 1e-6)
    pooled, pooled_calibrated = float(np.median(masses)), float(np.median(calibrated))
    counts, golden = _candidates(np.concatenate([masses, calibrated, [pooled, pooled_calibrated]]), bounds)
    enumerated = time.perf_counter()
    candidate_masses = counts @ ELEMENT_MASSES
    keys = counts.astype(np.int64) @ KEY_WEIGHTS
    true = int(np.flatnonzero(keys == true_key)[0]) if (keys == true_key).any() else -1
    sets = {"rdbe": np.ones(len(keys), dtype=bool), "golden": golden, "library": np.isin(keys, library)}

    def ranks(of: np.ndarray, windows: dict) -> list[dict]:
        return _ranks(np.abs(candidate_masses - of[:, None]) / of[:, None] * 1e6, sets, true, windows)

    windows = {"": WINDOW_PPM, **{f"_{window:g}ppm": window for window in NARROW_WINDOWS_PPM}}
    molecule = {"pooled_mass": pooled, "pooled_calibrated_mass": pooled_calibrated, "candidates": len(keys),
                **ranks(np.array([pooled]), windows)[0],
                **ranks(np.array([pooled_calibrated]), {"_calibrated": WINDOW_PPM})[0]}
    spectra = [{**raw, **corrected} for raw, corrected in zip(
        ranks(masses, {"": WINDOW_PPM}), ranks(calibrated, {"_calibrated": WINDOW_PPM}))]
    molecule["seconds_enumerating"] = enumerated - started
    molecule["seconds_ranking"] = time.perf_counter() - enumerated
    return molecule, spectra


# ---- Data ----

def _read_train(data_dir: Path) -> pd.DataFrame:
    """train's META_COLUMNS, CATEGORIES as categoricals."""
    return pd.read_parquet(data_dir / "train.parquet", columns=META_COLUMNS, read_dictionary=CATEGORIES)


def _split(n_rows: int, sources: np.ndarray | None = None, libraries: np.ndarray | None = None,
           apart: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each train row's source, CV fold and the place of its source in that fold, both -1 for the holdout.

    The sources are main._cached_train_sources' array, read from
    SOURCES_PATH unless given; main._splits splits them as pipeline.py's
    validation does. A fold's first EVALUATION_SOURCES sources are its
    evaluation molecules. Given each row's library, main._test_like's
    sources are kept apart as main's validation keeps them, in fold -1 with
    the holdout, every other source keeping its fold and place. So are the
    `apart` sources, such as main.TEST_LIKE_NOVEL_SPLIT's.
    """
    if sources is None:
        sources = np.load(io.BytesIO(lzma.decompress(SOURCES_PATH.read_bytes())))
    if len(sources) != n_rows:
        raise ValueError(f"{len(sources):,} sources for {n_rows:,} train rows")
    holdout, folds = main._splits(sources, np.random.default_rng(main.SEED))
    fold_of = np.full(sources.max() + 1, -1)
    place = np.full(sources.max() + 1, -1)
    for fold, fold_sources in enumerate(folds):
        fold_of[fold_sources] = fold
        place[fold_sources] = np.arange(len(fold_sources))
    if (place[holdout] != -1).any() or (fold_of[holdout] != -1).any():
        raise AssertionError("A holdout source is in a fold")
    if libraries is not None:
        test_like = main._test_like(sources, libraries)
        fold_of[test_like], place[test_like] = -1, -1
    if apart is not None:
        fold_of[apart], place[apart] = -1, -1
    return sources, fold_of[sources], place[sources]


def _adduct_lines(adducts: pd.Index) -> tuple[np.ndarray, np.ndarray]:
    """Slope and intercept of main._molecule_mass in the precursor m/z, per adduct; NaN for unparsable ones."""
    intercept = np.array([main._molecule_mass(adduct, 0.0) for adduct in adducts])
    slope = np.array([main._molecule_mass(adduct, 1.0) for adduct in adducts]) - intercept
    check = np.array([main._molecule_mass(adduct, 777.0) for adduct in adducts])
    if not np.allclose(slope * 777.0 + intercept, check, rtol=0, atol=1e-9, equal_nan=True):
        raise AssertionError("main._molecule_mass is not linear in the precursor m/z")
    return slope, intercept


def _family(instrument: str) -> str:
    """The instrument family of an instrument_type, e.g. "Q-TOF/TOF" for "LC-ESI-QTOF"."""
    name = instrument.lower()
    if "tims" in name:
        return "timsTOF"
    if "orbitrap" in name or "ft" in name:
        return "Orbitrap/FT"
    if "tof" in name:
        return "Q-TOF/TOF"
    if any(part in name for part in ("qq", "trap", "qit", "-it")):
        return "Low resolution"
    return "Other"


def _energy_class(energies) -> str:
    """A spectrum's collision energy bin, "Several" for merged energies or "Unknown"."""
    values = np.unique(np.abs(np.asarray([] if energies is None else energies, dtype=float)))
    values = values[np.isfinite(values)]
    if not len(values):
        return "Unknown"
    if len(values) > 1:
        return "Several"
    low = ENERGY_EDGES[np.searchsorted(ENERGY_EDGES, values[0], side="right") - 1]
    high = ENERGY_EDGES[ENERGY_EDGES.index(low) + 1]
    return f"> {low:g} eV" if np.isinf(high) else f"{low:g}–{high:g} eV"


def _bounds(counts: np.ndarray) -> np.ndarray:
    """Most atoms of each element enumerated: heteroatoms' BOUND_QUANTILE over molecules, C and H's maximum."""
    bounds = np.ceil(np.quantile(counts, BOUND_QUANTILE, axis=0)).astype(np.int64)
    bounds[:2] = counts[:, :2].max(axis=0)
    return bounds


def _offsets(error: np.ndarray, groups: np.ndarray, rows: np.ndarray, n_groups: int) -> np.ndarray:
    """Median signed ppm error of each instrument and ion mode group's spectra among `rows`, within WINDOW_PPM.

    Returns:
        One offset per group, 0 for a group without such spectra.
    """
    frame = pd.DataFrame({"group": groups[rows], "error": error[rows]})
    medians = frame[frame["error"].abs() <= WINDOW_PPM].groupby("group")["error"].median()
    offsets = np.zeros(n_groups)
    offsets[medians.index.to_numpy()] = medians.to_numpy()
    return offsets


# ---- Summaries ----

def _shares(frame: pd.DataFrame, suffix: str = "") -> dict:
    """Count, and each method's coverage and top-k shares, of the rows' true-formula ranks (0: absent)."""
    summary = {"n": int(len(frame))}
    for method in METHODS:
        ranks = frame[f"rank_{method}{suffix}"]
        summary[method] = {"covered": float((ranks > 0).mean()),
                           **{f"top{k}": float(((ranks > 0) & (ranks <= k)).mean()) for k in TOP_KS}}
    return summary


def _grouped(frame: pd.DataFrame, column: str, suffix: str = "") -> list[dict]:
    """_shares of each value of `column`, in its order."""
    return [{column: str(value), **_shares(group, suffix)}
            for value, group in frame.groupby(column, observed=True, sort=True)]


def _distribution(values: pd.Series) -> dict:
    """Median, quartiles, 90th percentile and mean of `values`."""
    q25, q50, q75, q90 = values.quantile([0.25, 0.5, 0.75, 0.9]).tolist() if len(values) else [np.nan] * 4
    return {"median": q50, "q25": q25, "q75": q75, "q90": q90, "mean": float(values.mean())}


def _histogram(errors: np.ndarray) -> dict:
    """Counts of the finite `errors` in each ERROR_EDGES bin, and of those outside them."""
    errors = errors[np.isfinite(errors)]
    inside = (errors >= ERROR_EDGES[0]) & (errors <= ERROR_EDGES[-1])
    return {"counts": np.histogram(errors[inside], ERROR_EDGES)[0].tolist(), "outside": int((~inside).sum())}


def _within(errors: pd.Series) -> dict:
    """Count, median absolute ppm error and the share within each of ERROR_THRESHOLDS."""
    absolute = errors.abs()
    return {"n": int(len(errors)), "median_abs_ppm": float(absolute.median()),
            **{f"within_{threshold}ppm": float((absolute <= threshold).mean()) for threshold in ERROR_THRESHOLDS}}


def _table(masses: np.ndarray, true_key: int, bounds: np.ndarray, library: np.ndarray, golden_only: bool) -> list[dict]:
    """The EXAMPLE_ROWS candidates closest to the pooled mass of `masses`, and the true formula if not among them."""
    pooled = float(np.median(masses))
    counts, golden = _candidates(np.append(masses, pooled), bounds)
    candidate_masses = counts @ ELEMENT_MASSES
    keys = counts.astype(np.int64) @ KEY_WEIGHTS
    errors = (pooled - candidate_masses) / candidate_masses * 1e6
    keep = (np.abs(errors) <= WINDOW_PPM) & (golden if golden_only else True)
    order = np.flatnonzero(keep)[np.argsort(np.abs(errors[keep]), kind="stable")]
    shown = list(order[:EXAMPLE_ROWS]) + [row for row in order[EXAMPLE_ROWS:] if keys[row] == true_key][:1]
    return [{"rank": int(np.flatnonzero(order == row)[0]) + 1, "formula": _hill(counts[row]),
             "mass": float(candidate_masses[row]), "error_ppm": float(errors[row]),
             "rdbe": float(_twice_rdbe(counts[row].astype(np.int64)) / 2), "golden": bool(golden[row]),
             "in_library": bool(np.isin(keys[row], library)), "true": bool(keys[row] == true_key)}
            for row in shown]


# ---- Report ----

def _check_enumerator(counts: np.ndarray, bounds: np.ndarray, rng: np.random.Generator) -> int:
    """Asserts _formulas finds sampled formulas within `bounds` at their own exact mass; returns how many."""
    inside = (counts <= bounds).all(axis=1) & (_twice_rdbe(counts) >= 0) & (_twice_rdbe(counts) % 2 == 0)
    sample = counts[rng.choice(np.flatnonzero(inside), size=300, replace=False)]
    for formula in sample:
        mass = float(formula @ ELEMENT_MASSES)
        found, _ = _formulas(mass - 1e-6, mass + 1e-6, bounds)
        if not (found == formula).all(axis=1).any():
            raise AssertionError(f"_enumerate missed {_hill(formula)}")
    return len(sample)


def _check_peak_by_peak_ion() -> float:
    """The ppm error of PEAK_BY_PEAK_MZ from C10H9ClN3O2+, which "Peak by Peak" gave as 0.3 ppm."""
    ion = main._formula_mass("C10H8ClN3O2") + main.MONOISOTOPIC_MASSES["H"] - main.ELECTRON_MASS
    error = (PEAK_BY_PEAK_MZ - ion) / ion * 1e6
    if abs(error) > 1:
        raise AssertionError(f"C10H9ClN3O2+ is {error:.2f} ppm from {PEAK_BY_PEAK_MZ}")
    return error


@dataclass(frozen=True)
class TrainData:
    """train's metadata and what is derived from it; arrays named formula_* are per formula, the rest per row."""

    train: pd.DataFrame  # META_COLUMNS, CATEGORIES as categoricals
    sources: np.ndarray
    folds: np.ndarray  # CV fold, -1 for the holdout
    places: np.ndarray  # place of the row's source in its fold, -1 for the holdout
    formulas: pd.Index
    formula_codes: np.ndarray  # -1 for a row without a formula
    formula_counts: np.ndarray
    formula_usable: np.ndarray
    formula_keys: np.ndarray  # -1 for an unusable formula
    formula_masses: np.ndarray
    mz: np.ndarray  # precursor m/z
    mass: np.ndarray  # Da, of the molecule the precursor m/z and adduct give; NaN for an unparsable adduct
    true_mass: np.ndarray  # Da, of the labelled formula
    error: np.ndarray  # ppm, mass less true_mass
    instruments: pd.Index
    family: np.ndarray
    modes: pd.Index
    offset_groups: np.ndarray  # an instrument and ion mode group per row
    n_offset_groups: int
    molecule_codes: np.ndarray


def _appended(column: pd.Series, values: pd.Series) -> pd.Categorical:
    """A categorical `column` with `values` after it: its categories keep their codes, new ones come last."""
    categories = column.cat.categories
    new = pd.Index(pd.unique(values.dropna().astype(str)), dtype=categories.dtype).difference(categories, sort=False)
    categories = categories.append(new)
    codes = np.concatenate([column.cat.codes.to_numpy(), categories.get_indexer(values.astype(object))])
    return pd.Categorical.from_codes(codes, categories=categories)


QUERY_FOLD = -2  # the fold of query rows _train_data appends, guessed from all of train
QUERY_COLUMNS = ["adduct", "precursor_mz", "instrument_type", "collision_energy_ev", "ionization_mode"]


def _train_data(data_dir: Path, sources: np.ndarray | None = None, queries: pd.DataFrame | None = None,
                apart: np.ndarray | None = None) -> TrainData:
    """Reads train's metadata and derives each row's split, formula, masses and instrument.

    Args:
        data_dir: Holds train.parquet.
        sources: main._cached_train_sources' array; read from SOURCES_PATH if not given.
        queries: Spectra of molecules to guess, such as test's, with QUERY_COLUMNS and "molecule_id";
            appended after train's rows without a formula, each molecule a source of QUERY_FOLD.
            Without them, the rows are split for validation, main._test_like's sources kept apart;
            with them, every train source stays in its fold, as a submission learns from them all.
        apart: Sources kept apart in fold -1 too, as _split keeps them.
    """
    train = _read_train(data_dir)
    sources, folds, places = _split(len(train), sources,
                                    train["ingest_lib"].to_numpy() if queries is None else None, apart)
    if queries is not None:
        molecules = pd.factorize(queries["molecule_id"])[0]
        extra = queries[QUERY_COLUMNS].assign(ingest_lib="query")
        train = pd.DataFrame({
            column: _appended(train[column], extra.get(column, pd.Series([None] * len(extra))))
            if column in CATEGORIES else np.concatenate([train[column].to_numpy(), extra[column].to_numpy()])
            for column in train.columns})
        sources = np.concatenate([sources, sources.max() + 1 + molecules])
        folds = np.concatenate([folds, np.full(len(extra), QUERY_FOLD)])
        places = np.concatenate([places, np.full(len(extra), -1)])
    formulas = train["molecular_formula"].cat.categories
    formula_codes = train["molecular_formula"].cat.codes.to_numpy()
    formula_counts, formula_usable = _parse(formulas)
    formula_masses = np.array([main._formula_mass(formula) for formula in formulas])
    slope, intercept = _adduct_lines(train["adduct"].cat.categories)
    adduct_codes = train["adduct"].cat.codes.to_numpy()
    mz = train["precursor_mz"].to_numpy()
    mass = np.where(adduct_codes >= 0, slope[adduct_codes] * mz + intercept[adduct_codes], np.nan)
    true_mass = np.where(formula_codes >= 0, formula_masses[formula_codes], np.nan)
    instruments = train["instrument_type"].cat.categories
    instrument_codes = train["instrument_type"].cat.codes.to_numpy().astype(np.int64)  # int8 codes overflow groups
    modes = train["ionization_mode"].cat.categories
    return TrainData(
        train=train, sources=sources, folds=folds, places=places, formulas=formulas, formula_codes=formula_codes,
        formula_counts=formula_counts, formula_usable=formula_usable,
        formula_keys=np.where(formula_usable, formula_counts @ KEY_WEIGHTS, -1), formula_masses=formula_masses,
        mz=mz, mass=mass, true_mass=true_mass, error=(mass - true_mass) / true_mass * 1e6, instruments=instruments,
        family=np.where(instrument_codes >= 0, instruments.map(_family).to_numpy()[instrument_codes], "Other"),
        modes=modes,
        # An instrument and ion mode group per spectrum; code -1, a missing value, becomes 0.
        offset_groups=(instrument_codes + 1) * (len(modes) + 1) + train["ionization_mode"].cat.codes.to_numpy() + 1,
        n_offset_groups=(len(instruments) + 1) * (len(modes) + 1),
        molecule_codes=train["inchikey14"].cat.codes.to_numpy(),
    )


def _libraries(data: TrainData, folds: tuple[int, ...] = tuple(range(main.N_FOLDS))) -> dict[int, dict]:
    """Library of each of `folds`: the other folds, as pipeline.py's CV guesses from them; fold -1, the holdout, gets all.

    Returns:
        Per fold, the "bounds" formulas are enumerated within, the sorted
        "keys" of its formulas, the count of "structures" per key, and the
        "offsets" of each instrument and ion mode group.
    """
    libraries = {}
    for fold in folds:
        libraries[fold] = _library_of(data, np.flatnonzero((data.folds >= 0) & (data.folds != fold)))
        _log(f"Fold {fold} library: {libraries[fold]['structures'].sum():,} molecules, "
             f"{len(libraries[fold]['keys']):,} formulas, "
             f"bounds {dict(zip(ELEMENTS, libraries[fold]['bounds'].tolist()))}")
    return libraries


def _library_of(data: TrainData, library_rows: np.ndarray) -> dict:
    """_libraries' library of the given train rows."""
    rows = library_rows[data.formula_codes[library_rows] >= 0]
    rows = rows[data.formula_usable[data.formula_codes[rows]]]
    molecules = pd.DataFrame({"molecule": data.molecule_codes[rows],
                              "key": data.formula_keys[data.formula_codes[rows]],
                              "formula": data.formula_codes[rows]}).drop_duplicates("molecule")
    return {"bounds": _bounds(data.formula_counts[molecules["formula"].to_numpy()]),
            "keys": np.unique(molecules["key"].to_numpy()), "structures": molecules.groupby("key").size(),
            "offsets": _offsets(data.error, data.offset_groups, library_rows, data.n_offset_groups)}


def _spectra(data: TrainData, rows: np.ndarray) -> pd.DataFrame:
    """Each of train's `rows` with its source, fold, mass, error, instrument family, library, adduct and energy."""
    return pd.DataFrame({
        "row": rows, "source": data.sources[rows], "fold": data.folds[rows], "mass": data.mass[rows],
        "error_ppm": data.error[rows], "family": data.family[rows],
        "library_name": data.train["ingest_lib"].to_numpy()[rows].astype(str),
        "adduct": data.train["adduct"].to_numpy()[rows].astype(str),
        "energy": [_energy_class(energies) for energies in data.train["collision_energy_ev"].to_numpy()[rows]],
        "formula": data.formula_codes[rows], "offset_group": data.offset_groups[rows],
    })


def run() -> dict:
    """Ranks the evaluation molecules' formulas and writes formula_report.json and formula_candidates.parquet."""
    started = time.time()
    rng = np.random.default_rng(main.SEED)
    data = _train_data(main._data_dir())
    evaluated = (data.places >= 0) & (data.places < EVALUATION_SOURCES)
    _log(f"Read {len(data.train):,} train spectra; {np.count_nonzero(data.folds == -1):,} holdout ones are left out")
    _log(f"Peak by Peak's [M+H]+ peak is {_check_peak_by_peak_ion():+.2f} ppm from C10H9ClN3O2+")
    libraries = _libraries(data)
    checked = _check_enumerator(data.formula_counts[data.formula_usable], libraries[0]["bounds"], rng)
    _log(f"_enumerate found all {checked} sampled train formulas at their exact mass")

    # Evaluation molecules: their spectra with a mass, grouped by source.
    rows = np.flatnonzero(evaluated & np.isfinite(data.mass) & (data.formula_codes >= 0))
    spectra = _spectra(data, rows)
    groups = list(spectra.groupby("source", sort=True))
    _log(f"Listing and ranking candidate formulas of {len(groups):,} molecules from {len(spectra):,} spectra "
                f"({np.count_nonzero(evaluated) - len(spectra):,} spectra without a parsable adduct or formula left out)")

    def evaluate(group: pd.DataFrame) -> tuple[dict, list[dict]]:
        library = libraries[int(group["fold"].iat[0])]
        return _evaluate(group["mass"].to_numpy(), library["offsets"][group["offset_group"].to_numpy()],
                         int(data.formula_keys[group["formula"].iat[0]]), library["bounds"], library["keys"])

    ranking_started = time.time()
    results = []
    with ThreadPoolExecutor(main.N_JOBS) as pool:
        for result in pool.map(evaluate, (group for _, group in groups)):
            results.append(result)
            if len(results) % LOG_EVERY == 0:
                _log(f"Listed and ranked {len(results):,}/{len(groups):,} molecules")
    enumerating = sum(molecule["seconds_enumerating"] for molecule, _ in results)
    ranking = sum(molecule["seconds_ranking"] for molecule, _ in results)
    _log(f"Listed and ranked in {time.time() - ranking_started:.1f} s on {main.N_JOBS} threads: "
         f"listing formulas took {enumerating:.1f} s and ranking them {ranking:.1f} s, summed over threads")

    records = []
    for (source, group), (molecule, _) in zip(groups, results):
        code = group["formula"].iat[0]
        fold = int(group["fold"].iat[0])
        counts = data.formula_counts[code]
        records.append({
            "source": int(source), "fold": fold, "inchikey14": data.train["inchikey14"].iat[group["row"].iat[0]],
            "formula": data.formulas[code], "usable": bool(data.formula_usable[code]),
            "true_mass": float(data.formula_masses[code]),
            "spectra": len(group), "family": group["family"].mode().iat[0], "library_name": group["library_name"].iat[0],
            "within_bounds": bool((counts <= libraries[fold]["bounds"]).all()),
            "rdbe_ok": bool(_twice_rdbe(counts) >= 0 and _twice_rdbe(counts) % 2 == 0),
            "golden_ok": bool(_is_golden(counts, RATIO_LOW, RATIO_HIGH)),
            "in_library": bool(np.isin(data.formula_keys[code], libraries[fold]["keys"])),
            "structures": int(libraries[fold]["structures"].get(data.formula_keys[code], 0)),
            **molecule,
        })
    molecules = pd.DataFrame(records)
    molecules["pooled_error_ppm"] = (molecules["pooled_mass"] - molecules["true_mass"]) / molecules["true_mass"] * 1e6
    molecules["pooled_calibrated_error_ppm"] = (
        (molecules["pooled_calibrated_mass"] - molecules["true_mass"]) / molecules["true_mass"] * 1e6)
    molecules["error_bin"] = pd.cut(molecules["pooled_error_ppm"].abs(), ERROR_BINS, right=False)
    molecules["mass_bin"] = pd.cut(molecules["true_mass"], MASS_EDGES, right=False)
    molecules["curve_bin"] = (molecules["true_mass"].clip(*CURVE_RANGE) // CURVE_STEP * CURVE_STEP).clip(
        upper=CURVE_RANGE[1] - CURVE_STEP)
    spectra = pd.concat([spectra, pd.DataFrame([spectrum for _, ranked in results for spectrum in ranked],
                                               index=spectra.sort_values("source", kind="stable").index)], axis=1)
    usable_sources = molecules.loc[molecules["usable"], "source"]
    scored = molecules[molecules["usable"]]
    scored_spectra = spectra[spectra["source"].isin(usable_sources)]

    report = {
        "run": {"finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "seconds_listing_formulas": enumerating, "seconds_ranking_formulas": ranking,
                "seconds_listing_and_ranking_wall": time.time() - ranking_started, "threads": main.N_JOBS,
                "seconds": round(time.time() - started), "window_ppm": WINDOW_PPM, "top_ks": TOP_KS,
                "evaluation_sources_per_fold": EVALUATION_SOURCES, "bound_quantile": BOUND_QUANTILE},
        "data": {
            "train_spectra": len(data.train), "holdout_spectra": int(np.count_nonzero(data.folds == -1)),
            "evaluation_molecules": len(molecules), "evaluation_spectra": len(spectra),
            "scored_molecules": len(scored), "scored_spectra": len(scored_spectra),
            "left_out": {"charged_or_other_elements": int((~molecules["usable"]).sum()),
                         "spectra_without_parsable_adduct": int(np.count_nonzero(evaluated) - len(spectra))},
            "bounds": {fold: dict(zip(ELEMENTS, library["bounds"].tolist())) for fold, library in libraries.items()},
            "enumerator_checked_formulas": checked,
            "peak_by_peak_ion_error_ppm": _check_peak_by_peak_ion(),
        },
        "true_formula_passes": {column: float(scored[column].mean())
                                for column in ("within_bounds", "rdbe_ok", "golden_ok", "in_library")},
        "mass_error": {
            "spectra_by_family": {
                name: _within(pd.Series(data.error[(data.folds != -1) & (data.family == name)]).dropna())
                                  for name in np.unique(data.family)},
            "spectra_by_library": {
                name: _within(pd.Series(
                    data.error[(data.folds != -1) & (data.train["ingest_lib"] == name).to_numpy()]).dropna())
                for name in data.train["ingest_lib"].cat.categories},
            "spectra_all": _within(pd.Series(data.error[data.folds != -1]).dropna()),
            "molecules_pooled": _within(scored["pooled_error_ppm"]),
            "molecules_pooled_calibrated": _within(scored["pooled_calibrated_error_ppm"]),
            "molecules_pooled_by_library": {name: {"raw": _within(group["pooled_error_ppm"]),
                                                   "calibrated": _within(group["pooled_calibrated_error_ppm"])}
                                            for name, group in scored.groupby("library_name")},
            "signed_median_by_library_and_mode": {
                f"{name} {mode}": {"n": int(len(group)), "median_ppm": float(group["error"].median())}
                for (name, mode), group in pd.DataFrame({
                    "library": data.train["ingest_lib"].to_numpy(), "mode": data.train["ionization_mode"].to_numpy(),
                    "error": data.error})[(data.folds != -1) & (np.abs(data.error) <= WINDOW_PPM)].groupby(
                        ["library", "mode"], observed=True)},
            "offsets_fold0": {
                f"{data.instruments[group // (len(data.modes) + 1) - 1]} "
                f"{data.modes[group % (len(data.modes) + 1) - 1]}":
                    float(libraries[0]["offsets"][group])
                for group in pd.Series(data.offset_groups[data.folds == 1]).value_counts().index[:16]
                if group // (len(data.modes) + 1) > 0 and group % (len(data.modes) + 1) > 0},
            "evaluation_spectra": _within(scored_spectra["error_ppm"]),
            "histogram": {"edges": ERROR_EDGES.tolist(), **{
                name: _histogram(data.error[(data.folds != -1) & selected])
                for name, selected in (("enveda-180", (data.train["ingest_lib"] == "enveda-180").to_numpy()),
                                       ("other", (data.train["ingest_lib"] != "enveda-180").to_numpy()))}},
        },
        "candidates": {
            "by_mass_bin": [{"mass_bin": str(interval), "n": len(group), **{
                f"{method}{suffix}": _distribution(group[f"count_{method}{suffix}"])
                for method in METHODS for suffix in ("", *(f"_{w:g}ppm" for w in NARROW_WINDOWS_PPM))
                if f"count_{method}{suffix}" in group}} for interval, group in scored.groupby("mass_bin", observed=True)],
            "overall": {f"{method}": _distribution(scored[f"count_{method}"]) for method in METHODS},
        },
        "accuracy": {
            "molecules": _shares(scored),
            "molecules_calibrated": _shares(scored, "_calibrated"),
            "spectra_calibrated": _shares(scored_spectra, "_calibrated"),
            "by_library_name": _grouped(scored, "library_name"),
            "by_library_name_calibrated": _grouped(scored, "library_name", "_calibrated"),
            "by_family_calibrated": _grouped(scored, "family", "_calibrated"),
            "by_error_bin": _grouped(scored, "error_bin"),
            "by_mass_bin_calibrated": _grouped(scored, "mass_bin", "_calibrated"),
            "enveda_by_mass_bin": _grouped(scored[scored["library_name"] == "enveda-180"], "mass_bin"),
            "enveda_by_mass_bin_calibrated": _grouped(scored[scored["library_name"] == "enveda-180"], "mass_bin",
                                                      "_calibrated"),
            "enveda_spectra_by_energy": _grouped(scored_spectra[scored_spectra["library_name"] == "enveda-180"],
                                                 "energy"),
            "orbitrap_spectra_by_energy": _grouped(scored_spectra[scored_spectra["family"] == "Orbitrap/FT"],
                                                   "energy"),
            "molecules_narrow": {f"{w:g}ppm": _shares(scored, f"_{w:g}ppm") for w in NARROW_WINDOWS_PPM},
            "spectra": _shares(scored_spectra),
            "by_mass_bin": _grouped(scored, "mass_bin"),
            "by_family": _grouped(scored, "family"),
            "by_library": _grouped(scored.assign(enveda=np.where(scored["library_name"] == "enveda-180",
                                                                 "enveda-180", "other")), "enveda"),
            "spectra_by_energy": _grouped(scored_spectra, "energy"),
            "spectra_by_family": _grouped(scored_spectra, "family"),
            "spectra_by_adduct": [entry for entry in _grouped(scored_spectra, "adduct") if entry["n"] >= 100],
            "curve": [{"mass": float(start), **_shares(group),
                       "median_rdbe": float(group["count_rdbe"].median()),
                       "median_golden": float(group["count_golden"].median()),
                       "median_library": float(group["count_library"].median())}
                      for start, group in scored.groupby("curve_bin")],
        },
        "misses": {
            "mass_off": int((scored["pooled_error_ppm"].abs() > WINDOW_PPM).sum()),
            "outside_bounds": int((~scored["within_bounds"]).sum()),
            "fails_golden": int((~scored["golden_ok"]).sum()),
            "golden_rank_distribution": {int(rank): int(count) for rank, count in
                                         scored["rank_golden"].value_counts().sort_index().head(30).items()},
        },
        "library": {
            "answer_formula_in_library": float(scored["in_library"].mean()),
            "structures_sharing_formula": _distribution(scored.loc[scored["in_library"], "structures"]),
            "structures_sharing_formula_bins": {
                label: float(scored["structures"].between(low, high).mean())
                for label, (low, high) in {"0": (0, 0), "1": (1, 1), "2-10": (2, 10), "11-100": (11, 100),
                                           ">100": (101, np.inf)}.items()},
            "library_formulas_in_window": _distribution(scored["count_library"]),
        },
        "examples": {},
    }

    # "Peak by Peak"'s molecule, unless it is in the holdout.
    inchikeys = data.train["inchikey14"].cat.categories
    rows = np.flatnonzero((data.molecule_codes == inchikeys.get_loc(PEAK_BY_PEAK)) & (data.folds != -1)
                          & np.isfinite(data.mass)) if PEAK_BY_PEAK in inchikeys else []
    if len(rows):
        fold = int(data.folds[rows[0]])
        library = libraries[fold]
        report["examples"]["peak_by_peak"] = {
            "inchikey14": PEAK_BY_PEAK, "formula": data.formulas[data.formula_codes[rows[0]]],
            "true_mass": float(data.true_mass[rows[0]]), "pooled_mass": float(np.median(data.mass[rows])),
            "spectra": [{"precursor_mz": float(data.mz[row]), "adduct": str(data.train["adduct"].iat[row]),
                         "instrument": str(data.train["instrument_type"].iat[row]),
                         "energy": _energy_class(data.train["collision_energy_ev"].iat[row]),
                         "mass": float(data.mass[row]), "error_ppm": float(data.error[row])} for row in rows],
            "table": _table(data.mass[rows], int(data.formula_keys[data.formula_codes[rows[0]]]), library["bounds"],
                            library["keys"], golden_only=False),
        }
    else:
        _log("Peak by Peak's molecule is in the holdout, so it is not shown")

    # A heavier molecule whose closest formula is wrong.
    pool = scored[scored["true_mass"].between(*EXAMPLE_MASSES) & scored["rank_golden"].between(*EXAMPLE_RANKS)]
    if pool.empty:
        raise AssertionError(f"No molecule of {EXAMPLE_MASSES} Da has a golden rank in {EXAMPLE_RANKS}")
    chosen = pool.iloc[rng.integers(len(pool))]
    group = dict(groups)[chosen["source"]]
    library = libraries[int(chosen["fold"])]
    report["examples"]["outranked"] = {
        "inchikey14": chosen["inchikey14"], "formula": chosen["formula"], "true_mass": chosen["true_mass"],
        "pooled_mass": chosen["pooled_mass"], "spectra": int(chosen["spectra"]), "family": chosen["family"],
        "library_name": chosen["library_name"], "rank_golden": int(chosen["rank_golden"]),
        "count_golden": int(chosen["count_golden"]), "count_rdbe": int(chosen["count_rdbe"]),
        "pool_size": len(pool),
        "table": _table(group["mass"].to_numpy(), int(data.formula_keys[group["formula"].iat[0]]), library["bounds"],
                        library["keys"], golden_only=True),
    }

    # A typical enveda-180 molecule, ranked from its measured masses and again with its instrument's offset removed.
    typical = scored[(scored["library_name"] == "enveda-180") & scored["true_mass"].between(*TYPICAL_MASSES)]
    chosen = typical.iloc[rng.integers(len(typical))]
    group = dict(groups)[chosen["source"]]
    library = libraries[int(chosen["fold"])]
    masses = group["mass"].to_numpy()
    offsets = library["offsets"][group["offset_group"].to_numpy()]
    key = int(data.formula_keys[group["formula"].iat[0]])
    report["examples"]["typical_enveda"] = {
        "inchikey14": chosen["inchikey14"], "formula": chosen["formula"], "true_mass": chosen["true_mass"],
        "pooled_mass": chosen["pooled_mass"], "pooled_calibrated_mass": chosen["pooled_calibrated_mass"],
        "spectra": int(chosen["spectra"]), "adducts": sorted(set(group["adduct"])),
        "offsets_ppm": sorted(set(offsets.round(3).tolist())), "count_golden": int(chosen["count_golden"]),
        "rank_golden": int(chosen["rank_golden"]), "rank_golden_calibrated": int(chosen["rank_golden_calibrated"]),
        "rank_library": int(chosen["rank_library"]), "rank_library_calibrated": int(chosen["rank_library_calibrated"]),
        "table": _table(masses, key, library["bounds"], library["keys"], golden_only=True),
        "table_calibrated": _table(masses * (1 - offsets * 1e-6), key, library["bounds"], library["keys"],
                                   golden_only=True),
    }

    report["run"]["seconds"] = round(time.time() - started)
    (OUTPUT_DIR / "formula_report.json").write_text(json.dumps(report, indent=1, default=_json_default) + "\n")
    molecules.drop(columns=["mass_bin", "error_bin"]).to_parquet(OUTPUT_DIR / "formula_candidates.parquet",
                                                               index=False)
    spectra.to_parquet(OUTPUT_DIR / "formula_spectra.parquet", index=False)
    accuracy = report["accuracy"]["molecules"]["golden"]
    _log(f"Pooled golden-rule ranking: top-1 {accuracy['top1']:.3f}, top-5 {accuracy['top5']:.3f}, "
                f"covered {accuracy['covered']:.3f} of {len(scored):,} molecules; wrote {OUTPUT_DIR}")
    return report


def _json_default(value):
    """JSON for numpy scalars and arrays."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


if __name__ == "__main__":
    run()
