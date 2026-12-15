"""Can a molecule's spectra pick its formula among those its mass allows? Checks every candidate against the peaks.

formula_from_mass.py lists every formula within WINDOW_PPM of a molecule's
mass and ranks them by mass error. Here each candidate is also checked
against the molecule's spectra, the way the "Peak by Peak" artifact read one.
A spectrum's precursor ion is the candidate with the spectrum's adduct, so
- each fragment peak is a part of that ion: some sub-formula of the ion
  weighs the peak's m/z, which is to say the loss from the precursor to the
  peak fits inside the ion;
- the gap between two fragment peaks, within LOSS_RANGE, is a neutral loss
  when the lighter fragment came from the heavier one, and then fits inside
  the ion too.
A candidate explains each peak and gap that some part of its ion weighs
within the fragment tolerance. Many-atom formulas explain peaks by chance,
so each is scored by the log likelihood ratio of what it explains and
misses, a peak counting by how seldom the formula explains decoy masses
beside it and how often such peaks are genuine. Candidates scoring within a
margin of the best are kept and ranked by mass error, the rest after them by
score; the margin keeps KEEP_SHARE of calibration molecules' own formulas.
Counting misses alone, the first idea, is kept for comparison.

Fragment tolerances, per instrument family and ion mode, how often peaks are
genuine, and the margins are read from the spectra of the
CALIBRATION_SOURCES sources after the evaluated ones in each CV fold,
against their own formulas; those molecules are never evaluated.
Evaluation molecules, candidates and everything taken from the library are
formula_from_mass.py's. The holdout is never read, nor is test.parquet.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import pyarrow.compute as pc

from casmi26 import formula_from_mass as ffm
from casmi26 import pipeline as main

ION_ELEMENTS = (*ffm.ELEMENTS, "Na", "K")  # an ion's atoms: its formula's, and any metal its adduct brings
ION_COLUMN = {element: column for column, element in enumerate(ION_ELEMENTS)}
ION_HILL_ORDER = ("C", "H", "Br", "Cl", "F", "I", "K", "N", "Na", "O", "P", "S")
ION_MASSES = np.array([main.MONOISOTOPIC_MASSES[element] for element in ION_ELEMENTS])
PROTON = main.MONOISOTOPIC_MASSES["H"] - main.ELECTRON_MASS  # Da
HIGH_RESOLUTION = ("timsTOF", "Orbitrap/FT", "Q-TOF/TOF")  # families whose fragment m/z can name a formula
MAX_READ_MASS = 1_000.0  # Da; heavier molecules' parts take minutes each to search, so their spectra are not read
PEAKS_PER_SPECTRUM = 10  # most intense fragment peaks checked per spectrum
MIN_INTENSITY = 0.01  # share of the base peak below which a peak is left out as noise
PRECURSOR_GAP = 0.9  # Da; a peak this close to the precursor m/z or above it is the precursor, its isotope or noise
ISOTOPE_SHIFTS = np.array([1.0033548, 1.9970499, 1.9979534, 1.9957959])  # Da above the lightest: 13C, 37Cl, 81Br, 34S
CANDIDATE_PPM = 15.0  # candidates lie within this of a molecule's masses; 10 ppm missed 1 in 50 formulas
MISREADS = np.array([PROTON, -PROTON, -ISOTOPE_SHIFTS[1], -ISOTOPE_SHIFTS[2]])  # Da a pooled mass may be off by:
# an adduct read a proton off, or a precursor picked at its 37Cl or 81Br isotope peak
BOUND_FLOORS = np.array([0, 0, 15, 33, 3, 4, 9, 3, 2, 3])  # least atoms of each ffm.ELEMENTS candidates may hold,
# past the library's 99.9% bounds, which left out formulas such as C10H16N5O12P3 and C11H11Br2N5O
ISOTOPE_SHARE = 0.5  # a peak an isotope shift above one holding this share of its intensity is that one's isotope
LOSS_RANGE = (0.9, 180.0)  # Da, gaps between fragment peaks read as neutral losses: an H atom up to past a hexose's 162
FRAGMENT, LOSS = 0, 1  # kinds of evidence: a fragment peak, or the gap between two
RDBE_FLOORS = np.array([-1, 0])  # least twice the RDBE of a fragment ion, and of a neutral loss
BUFFER_ROWS = 4_096  # parts one search holds; more is still a match
CALIBRATION_SOURCES = 500  # per CV fold, right after its evaluated sources
CALIBRATION_SEARCH = (50.0, 0.01)  # ppm and floor, Da, searched around a calibration peak
CALIBRATION_ERROR_PPM = 20.0  # calibration errors beyond this are chance matches, not the peak's part
TOLERANCE_QUANTILE = 0.95  # share of calibration fragments inside their family and ion mode's tolerance
TOLERANCE_SPLIT_MZ = 200.0  # the tolerance's ppm is read above this m/z, and its floor, Da, below it
MIN_CALIBRATION_PEAKS = 300  # fewer on either side, and a family's tolerance pools its ion modes
DECOYS_PER_SIDE = 10  # decoy windows beside each item, telling how readily a formula explains a mass by chance
GENUINE_BOUNDS = (0.01, 0.99)  # an item's genuineness is kept within these
MIN_GENUINE_ITEMS = 200  # fewer calibration items of a family, kind and rank, and it takes all families' genuineness
KEEP_SHARE = 0.95  # calibration molecules whose own formula a scored ranking's margin keeps
VARIANTS = {  # evidence each ranking reads (kinds, top peaks per spectrum) and how it keeps candidates: None
    # keeps all, "misses" those missing no more items than the best, and a share those scoring within the margin
    # of the best that keeps that share of calibration molecules' own formulas
    "mass": ((), PEAKS_PER_SPECTRUM, None),
    "count_fragments": ((FRAGMENT,), PEAKS_PER_SPECTRUM, "misses"),
    "count_losses": ((LOSS,), PEAKS_PER_SPECTRUM, "misses"),
    "count_both": ((FRAGMENT, LOSS), PEAKS_PER_SPECTRUM, "misses"),
    "fragments": ((FRAGMENT,), PEAKS_PER_SPECTRUM, KEEP_SHARE),
    "losses": ((LOSS,), PEAKS_PER_SPECTRUM, KEEP_SHARE),
    "both": ((FRAGMENT, LOSS), PEAKS_PER_SPECTRUM, KEEP_SHARE),
    "both_top3": ((FRAGMENT, LOSS), 3, KEEP_SHARE),
    "both_top5": ((FRAGMENT, LOSS), 5, KEEP_SHARE),
    "both_keep90": ((FRAGMENT, LOSS), PEAKS_PER_SPECTRUM, 0.90),
    "both_keep99": ((FRAGMENT, LOSS), PEAKS_PER_SPECTRUM, 0.99),
    "both_keep995": ((FRAGMENT, LOSS), PEAKS_PER_SPECTRUM, 0.995),
}
SETUPS = ("", "_calibrated")  # ranked from the pooled mass as given, and with the instrument's offset removed
SETS = ("golden", "library")  # candidates: formulas passing the golden rules; formulas the library holds
MAIN = "golden_both_calibrated"  # the ranking the report leads with
BASELINE = "golden_mass_calibrated"  # formula_from_mass.py's best mass-only ranking
LIST = "golden_both_keep995_calibrated"  # the formula list: candidates the spectra keep, losing almost no answer
HOLDOUT_RANKINGS = ("golden_mass", "golden_mass_calibrated", "golden_both_calibrated", "golden_both_keep99_calibrated",
                    LIST, "library_mass_calibrated")
COMPARED = ("golden_mass_calibrated", "golden_count_both_calibrated", "golden_fragments_calibrated",
            "golden_losses_calibrated", "golden_both_calibrated", "library_mass_calibrated",
            "library_both_calibrated")
ERROR_EDGES = np.arange(-20, 20.5, 1.0)  # ppm, of the calibration error histograms
EXAMPLE_ROWS = 8  # candidates in an example's table
GRID_CANDIDATES = 3  # wrong candidates an example's peaks are checked against
TYPICAL_MASSES = (300, 400)  # Da, the range the enveda-180 examples are drawn from
HETEROATOM_RANKINGS = ("mass", "count_both", "both")  # rankings whose first golden candidate's heteroatoms are kept
LOG_EVERY = 500  # molecules ranked between progress lines
OUTPUT_DIR = ffm.OUTPUT_DIR


# ---- Ions ----

def _ion(adduct: str) -> tuple[int, np.ndarray, int] | None:
    """How an adduct makes its ion from a molecule: molecules taken, ION_ELEMENTS gained and the charge.

    Returns:
        None for an adduct that is not of the form [nM±parts]z±, holds an
        element outside ION_ELEMENTS, or charges the ion more than once.
    """
    match = main.ADDUCT.fullmatch(adduct)
    if match is None:
        return None
    molecules, parts, charges, sign = match.groups()
    if int(charges or 1) != 1:
        return None
    gained = np.zeros(len(ION_ELEMENTS), np.int64)
    for part_sign, count, formula in main.ADDUCT_PART.findall(parts):
        for element, atoms in main.ELEMENT.findall(formula):
            if element not in ION_COLUMN:
                return None
            gained[ION_COLUMN[element]] += main.SIGNS[part_sign] * int(count or 1) * int(atoms or 1)
    return int(molecules or 1), gained, main.SIGNS[sign]


def _check_ions() -> None:
    """Asserts _ion makes the ions of a few common adducts."""
    expected = {"[M+H]+": (1, {"H": 1}, 1), "[M-H2O+H]+": (1, {"H": -1, "O": -1}, 1), "[2M+Na]+": (2, {"Na": 1}, 1),
                "[M+CH2O2-H]-": (1, {"C": 1, "H": 1, "O": 2}, -1), "[M+NH4]+": (1, {"N": 1, "H": 4}, 1)}
    for adduct, (molecules, gained, charge) in expected.items():
        counts = np.zeros(len(ION_ELEMENTS), np.int64)
        for element, count in gained.items():
            counts[ION_COLUMN[element]] = count
        made = _ion(adduct)
        if made is None or made[0] != molecules or made[2] != charge or not (made[1] == counts).all():
            raise AssertionError(f"_ion makes {made} of {adduct}")
    if _ion("[M+2H]2+") is not None or _ion("[Cat]2+") is not None:
        raise AssertionError("_ion makes an ion it cannot weigh fragments of")


# ---- Peaks ----

@dataclass(frozen=True)
class Peaks:
    """The peaks of some sorted train rows that may be fragments: the i-th row's are [offsets[i], offsets[i + 1])."""

    rows: np.ndarray
    mzs: np.ndarray
    intensities: np.ndarray
    offsets: np.ndarray

    def of(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        """A row's m/z and intensities."""
        place = np.searchsorted(self.rows, row)
        span = slice(self.offsets[place], self.offsets[place + 1])
        return self.mzs[span], self.intensities[span]


def _peaks(data_dir: Path, rows: np.ndarray, precursor_mz: np.ndarray) -> Peaks:
    """Reads the peaks of train's sorted `rows` that may be fragments.

    Peaks within PRECURSOR_GAP of their row's precursor m/z or above it, and
    those below MIN_INTENSITY of its base peak, are dropped as they are read.

    Args:
        data_dir: Holds train.parquet.
        rows: Sorted train rows.
        precursor_mz: Every train row's precursor m/z.
    """
    mzs, intensities, counts, first = [], [], [], 0
    for table in main._row_groups(data_dir, "Reading peaks"):
        local = rows[(rows >= first) & (rows < first + table.num_rows)] - first
        if len(local):
            taken = table.take(local)
            lists = taken.column("ms2_mzs").combine_chunks()
            row_mzs = lists.flatten().to_numpy(zero_copy_only=False)
            row_intensities = taken.column("ms2_normalized_intensities").combine_chunks().flatten().to_numpy(
                zero_copy_only=False)
            owner = np.repeat(np.arange(len(local)), pc.list_value_length(lists).fill_null(0).to_numpy())
            base = np.zeros(len(local))
            np.maximum.at(base, owner, row_intensities)
            keep = ((row_mzs < precursor_mz[first + local][owner] - PRECURSOR_GAP)
                    & (row_intensities >= MIN_INTENSITY * base[owner]))
            mzs.append(row_mzs[keep])
            intensities.append(row_intensities[keep])
            counts.append(np.bincount(owner[keep], minlength=len(local)))
        first += table.num_rows
    return Peaks(rows, np.concatenate(mzs), np.concatenate(intensities),
                 np.concatenate([[0], np.cumsum(np.concatenate(counts))]))


def _tolerance(mz: np.ndarray, ppm: float, floor: float) -> np.ndarray:
    """Fragment m/z tolerance, Da: `ppm` of the m/z, and never less than `floor`."""
    return np.maximum(mz * ppm * 1e-6, floor)


def _fragment_peaks(mzs: np.ndarray, intensities: np.ndarray, ppm: float, floor: float) -> np.ndarray:
    """Indices of a spectrum's PEAKS_PER_SPECTRUM most intense peaks that are no isotope peak, most intense first.

    A peak is an isotope peak when one of ISOTOPE_SHIFTS below it, within
    the tolerance, sits a peak holding ISOTOPE_SHARE of its intensity.
    """
    order = np.argsort(mzs, kind="stable")
    mzs, intensities = mzs[order], intensities[order]
    keep = np.ones(len(mzs), dtype=bool)
    tolerance = _tolerance(mzs, ppm, floor)
    for shift in ISOTOPE_SHIFTS:
        lighter = np.searchsorted(mzs, mzs - shift - tolerance)
        last = np.searchsorted(mzs, mzs - shift + tolerance, side="right")
        for peak in np.flatnonzero(keep & (last > lighter)):
            if intensities[lighter[peak]:last[peak]].max() >= ISOTOPE_SHARE * intensities[peak]:
                keep[peak] = False
    kept = np.flatnonzero(keep)
    return order[kept[np.argsort(-intensities[kept], kind="stable")][:PEAKS_PER_SPECTRUM]]


def _evidence(mzs: np.ndarray, charge: int, ppm: float, floor: float) -> dict[str, np.ndarray]:
    """The fragments and losses one spectrum's peaks `mzs`, most intense first, show.

    A fragment's target is the mass of the part it is: its m/z with the
    electron its charge took or brought. A loss's is the gap between two
    fragments.

    Returns:
        Per item: "kind", "target" (Da), "tolerance" (Da) and "rank", the
        intensity rank of its weaker peak, counted from 0.
    """
    tolerance = _tolerance(mzs, ppm, floor)
    first, second = np.triu_indices(len(mzs), k=1)  # second is the less intense
    gaps = np.abs(mzs[first] - mzs[second])
    losses = (gaps >= LOSS_RANGE[0]) & (gaps <= LOSS_RANGE[1])
    return {
        "kind": np.concatenate([np.full(len(mzs), FRAGMENT), np.full(losses.sum(), LOSS)]),
        "target": np.concatenate([mzs + charge * main.ELECTRON_MASS, gaps[losses]]),
        "tolerance": np.concatenate([tolerance, np.hypot(tolerance[first], tolerance[second])[losses]]),
        "rank": np.concatenate([np.arange(len(mzs)), second[losses]]),
    }


# ---- Parts ----

@numba.njit(nogil=True)
def _nearest_part(ion, target, window, tolerance, decoys, rdbe_floor, masses, ratio_low, ratio_high, buffer):
    """The signed error, Da, of the part of `ion` weighing closest to `target` within `window`, and decoy windows hit.

    A part is any formula with no more of each of ION_ELEMENTS than `ion`
    and twice its RDBE at least `rdbe_floor`; each Na or K counts as a
    hydrogen does. The error is the target less the part's mass, inf if no
    part is within `window`. On each side of the target, `decoys` windows
    twice `tolerance` wide tile the masses from twice the tolerance out; how
    many hold a part tells how readily the ion explains a nearby mass by
    chance.
    """
    best = np.inf
    hit = 0  # a bit per decoy window holding a part
    for na in range(ion[10] + 1):
        for k in range(ion[11] + 1):
            metal = na * masses[10] + k * masses[11]
            written = ffm._enumerate(target - window - metal, target + window - metal, ion[:10], masses[:10],
                                     ratio_low, ratio_high, buffer, np.empty(0, np.bool_), rdbe_floor + na + k,
                                     False)
            for row in range(len(buffer) if written < 0 else written):
                mass = metal
                for column in range(10):
                    mass += buffer[row, column] * masses[column]
                error = target - mass
                if abs(error) < abs(best):
                    best = error
                decoy = int(abs(error) // (2 * tolerance))
                if 1 <= decoy <= decoys:
                    hit |= 1 << (decoy - 1 + (decoys if error < 0 else 0))
    hits = 0
    while hit:
        hits += hit & 1
        hit >>= 1
    return best, hits


@numba.njit(nogil=True)
def _errors(candidates, molecules, gained, spectrum, kind, target, tolerance, decoys, masses, ratio_low, ratio_high,
            rdbe_floors, buffer_rows):
    """_nearest_part of every evidence item in every candidate's ion: errors, Da, inf where its ion cannot form.

    Each item is searched as wide as its decoy windows reach, or within its
    `tolerance` when there are none.

    Args:
        candidates: Counts of ffm.ELEMENTS of each candidate formula.
        molecules: Molecules each spectrum's ion holds.
        gained: ION_ELEMENTS each spectrum's adduct adds to them.
        spectrum: The spectrum each item comes from, items of a spectrum together.
        kind: FRAGMENT or LOSS, per item.
        target: Mass each item's part must weigh, Da.
        tolerance: Error each item's part may have, Da.
        decoys: Decoy windows on each side of an item.
        masses: ION_MASSES.
        ratio_low: ffm.RATIO_LOW.
        ratio_high: ffm.RATIO_HIGH.
        rdbe_floors: RDBE_FLOORS.
        buffer_rows: Parts one search holds.

    Returns:
        The errors, and the decoy windows hit, one row per candidate and one column per item.
    """
    errors = np.full((len(candidates), len(spectrum)), np.inf, np.float32)
    hits = np.zeros((len(candidates), len(spectrum)), np.uint8)
    buffer = np.empty((buffer_rows, 10), np.int16)
    ion = np.zeros(12, np.int64)
    for row in range(len(candidates)):
        formable = False
        for item in range(len(spectrum)):
            if item == 0 or spectrum[item] != spectrum[item - 1]:
                formable = True
                for column in range(12):
                    held = candidates[row, column] if column < 10 else 0
                    ion[column] = molecules[spectrum[item]] * held + gained[spectrum[item], column]
                    formable &= ion[column] >= 0
            if formable:
                window = (2 * decoys + 2) * tolerance[item] if decoys else tolerance[item]
                errors[row, item], hits[row, item] = _nearest_part(
                    ion, target[item], window, tolerance[item], decoys, rdbe_floors[kind[item]], masses, ratio_low,
                    ratio_high, buffer)
    return errors, hits


def _parts(ion: np.ndarray, target: float, window: float, rdbe_floor: int) -> list[tuple[str, float]]:
    """Every part of `ion` within `window` of `target`, as _nearest_part searches, closest first: formula and error."""
    buffer = np.empty((BUFFER_ROWS, 10), np.int16)
    found = []
    for na in range(ion[10] + 1):
        for k in range(ion[11] + 1):
            metal = na * ION_MASSES[10] + k * ION_MASSES[11]
            written = ffm._enumerate(target - window - metal, target + window - metal, ion[:10].copy(),
                                     ION_MASSES[:10].copy(), ffm.RATIO_LOW, ffm.RATIO_HIGH, buffer,
                                     np.empty(0, np.bool_), rdbe_floor + na + k, False)
            for counts in buffer[:BUFFER_ROWS if written < 0 else written]:
                part = np.concatenate([counts, [na, k]]).astype(np.int64)
                found.append((ffm._hill(part, ION_COLUMN, ION_HILL_ORDER), float(target - part @ ION_MASSES)))
    return sorted(found, key=lambda part: abs(part[1]))


# ---- Calibration ----

def _calibration_errors(spectra: pd.DataFrame, peaks: Peaks, data: ffm.TrainData, ions: dict) -> pd.DataFrame:
    """Each calibration spectrum's fragment peaks and their error from the nearest part of its own formula's ion.

    Peaks are chosen as for evaluation, and searched within CALIBRATION_SEARCH.

    Returns:
        One row per peak: "family", "mode", "target" (Da) and the
        "error_da" and "error_ppm" of its nearest part, inf with none.
    """
    columns = {"family": [], "mode": [], "target": [], "error_da": []}
    for spectrum in spectra.itertuples():
        molecules, gained, charge = ions[spectrum.adduct]
        mzs, intensities = peaks.of(spectrum.row)
        items = _evidence(mzs[_fragment_peaks(mzs, intensities, *CALIBRATION_SEARCH)], charge, *CALIBRATION_SEARCH)
        fragment = items["kind"] == FRAGMENT
        errors, _ = _errors(
            data.formula_counts[spectrum.formula][None, :].astype(np.int16), np.array([molecules]), gained[None, :],
            np.zeros(fragment.sum(), np.int64), items["kind"][fragment], items["target"][fragment],
            items["tolerance"][fragment], 0, ION_MASSES, ffm.RATIO_LOW, ffm.RATIO_HIGH, RDBE_FLOORS, BUFFER_ROWS)
        columns["error_da"].append(errors[0])
        columns["target"].append(items["target"][fragment])
        columns["family"].append(np.full(fragment.sum(), spectrum.family, dtype=object))
        columns["mode"].append(np.full(fragment.sum(), spectrum.mode, dtype=object))
    frame = pd.DataFrame({name: np.concatenate(parts) for name, parts in columns.items()})
    frame["error_ppm"] = frame["error_da"] / frame["target"] * 1e6
    return frame


def _fit_tolerance(errors: pd.DataFrame) -> tuple[float, float] | None:
    """TOLERANCE_QUANTILE of the ppm errors above TOLERANCE_SPLIT_MZ and of the Da errors below it, or None."""
    near = errors[errors["error_ppm"].abs() <= CALIBRATION_ERROR_PPM]
    heavy, light = near[near["target"] >= TOLERANCE_SPLIT_MZ], near[near["target"] < TOLERANCE_SPLIT_MZ]
    if min(len(heavy), len(light)) < MIN_CALIBRATION_PEAKS:
        return None
    return (float(heavy["error_ppm"].abs().quantile(TOLERANCE_QUANTILE)),
            float(light["error_da"].abs().quantile(TOLERANCE_QUANTILE)))


def _tolerances(errors: pd.DataFrame, modes: pd.Index) -> dict[tuple[str, str], tuple[float, float]]:
    """Fragment tolerance (ppm, floor Da) of each HIGH_RESOLUTION family and ion mode, from calibration errors.

    A family and mode with too few calibration peaks takes the family's
    tolerance over all its modes; a family with too few has none, and its
    spectra are not read.
    """
    tolerances = {}
    for family in HIGH_RESOLUTION:
        of_family = errors[errors["family"] == family]
        pooled = _fit_tolerance(of_family)
        for mode in modes:
            tolerance = _fit_tolerance(of_family[of_family["mode"] == mode]) or pooled
            if tolerance is not None:
                tolerances[(family, mode)] = tolerance
    return tolerances


def _chance(hits: np.ndarray) -> np.ndarray:
    """How readily an ion explains a mass near an item by chance: the smoothed share of decoy windows it fills."""
    return (hits + 0.5) / (2 * DECOYS_PER_SIDE + 1)


def _genuineness(spectra: pd.DataFrame, peaks: Peaks, data: ffm.TrainData, ions: dict, tolerances: dict
                 ) -> pd.DataFrame:
    """How often each family's fragments and losses, by intensity rank, are a part of their molecule beyond chance.

    Calibration molecules' items are read as evaluation reads them, one per
    cluster, and checked against the molecules' own formulas: genuine is the
    share explained less the chance rate, over what chance leaves unexplained.

    Returns:
        Per "family", "kind" and "rank": "items", "explained", "chance" and
        "genuine", within GENUINE_BOUNDS.
    """
    records = []
    for _, group in spectra.groupby("source", sort=False):
        items, molecules, gained = _items(group, peaks, tolerances, ions)
        if len(items["kind"]):
            counts = data.formula_counts[group["formula"].iat[0]][None, :].astype(np.int16)
            errors, hits = _item_errors(counts, items, molecules, gained)
            read = _representatives(items, np.ones(len(items["kind"]), dtype=bool))
            records.append(pd.DataFrame({
                "family": items["family"][read], "kind": items["kind"][read], "rank": items["rank"][read],
                "explained": errors[0, read] <= items["tolerance"][read], "chance": _chance(hits[0, read])}))
    table = pd.concat(records, ignore_index=True).groupby(["family", "kind", "rank"]).agg(
        items=("explained", "size"), explained=("explained", "mean"), chance=("chance", "mean")).reset_index()
    table["genuine"] = ((table["explained"] - table["chance"]) / (1 - table["chance"])).clip(*GENUINE_BOUNDS)
    return table


def _genuine_lookup(table: pd.DataFrame) -> dict[tuple[str, int, int], float]:
    """_genuineness of every HIGH_RESOLUTION family, kind and rank; one with too few items takes all families'."""
    pooled = table.groupby(["kind", "rank"]).apply(
        lambda group: np.average(group["genuine"], weights=group["items"]), include_groups=False)
    lookup = {}
    for family in HIGH_RESOLUTION:
        for (kind, rank), fallback in pooled.items():
            row = table[(table["family"] == family) & (table["kind"] == kind) & (table["rank"] == rank)]
            enough = len(row) and row["items"].iat[0] >= MIN_GENUINE_ITEMS
            lookup[(family, int(kind), int(rank))] = float(row["genuine"].iat[0] if enough else fallback)
    return lookup


def _true_gaps(group: pd.DataFrame, peaks: Peaks, tolerances: dict, ions: dict, genuine: dict, library: dict,
               true_key: int) -> dict[str, float]:
    """How far below the best golden candidate's score a molecule's own formula scores, per VARIANTS kept by share.

    Candidates are those _candidates lists from the calibrated masses.
    Empty when the formula is not among them or no spectrum is read.
    """
    read = _read(group, peaks, tolerances, ions, genuine, library, true_key)
    candidates, items = read["candidates"], read["items"]
    members = candidates["golden"] & candidates["listed"]["_calibrated"]
    true = candidates["true"]
    if true < 0 or not members[true] or not len(read["molecules"]):
        return {}
    gaps = {}
    for variant, (kinds, top, keep) in VARIANTS.items():
        if isinstance(keep, float):
            values = _values(read["errors"], read["scores"], items, kinds, top, keep)
            gaps[variant] = float(values[members].max() - values[true])
    return gaps


def _rules(gaps: pd.DataFrame) -> dict[str, object]:
    """How each of VARIANTS keeps candidates: its own rule, or for a share, the margin keeping that share of `gaps`."""
    return {variant: float(gaps[variant].quantile(keep)) if isinstance(keep, float) else keep
            for variant, (_, _, keep) in VARIANTS.items()}


# ---- Ranking ----

def _items(group: pd.DataFrame, peaks: Peaks, tolerances: dict, ions: dict
           ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """The evidence a molecule's spectra show, and how each spectrum read makes its ion.

    Spectra of a family and mode without a tolerance, or of an adduct _ion
    cannot make, are not read.

    Returns:
        Per item, _evidence's fields with the "spectrum" it comes from,
        counted among the spectra read, that spectrum's "family" and
        "energy", and its _clusters "cluster"; and per spectrum read, the
        molecules its ion holds and the ION_ELEMENTS its adduct adds.
    """
    parts, adducts, molecules, gained = [], [], [], []
    for spectrum in group.itertuples():
        tolerance, ion = tolerances.get((spectrum.family, spectrum.mode)), ions[spectrum.adduct]
        if tolerance is None or ion is None:
            continue
        mzs, intensities = peaks.of(spectrum.row)
        items = _evidence(mzs[_fragment_peaks(mzs, intensities, *tolerance)], ion[2], *tolerance)
        items["spectrum"] = np.full(len(items["kind"]), len(molecules))
        items["family"] = np.full(len(items["kind"]), spectrum.family, dtype=object)
        items["energy"] = np.full(len(items["kind"]), spectrum.energy, dtype=object)
        parts.append(items)
        adducts.append(spectrum.adduct)
        molecules.append(ion[0])
        gained.append(ion[1])
    if not parts:
        empty = {"kind": np.zeros(0, np.int64), "target": np.zeros(0), "tolerance": np.zeros(0),
                 "rank": np.zeros(0, np.int64), "spectrum": np.zeros(0, np.int64), "family": np.zeros(0, object),
                 "energy": np.zeros(0, object), "cluster": np.zeros(0, np.int64)}
        return empty, np.zeros(0, np.int64), np.zeros((0, len(ION_ELEMENTS)), np.int64)
    items = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    items["cluster"] = _clusters(items, np.array(adducts)[items["spectrum"]])
    return items, np.array(molecules), np.array(gained)


def _clusters(items: dict, adducts: np.ndarray) -> np.ndarray:
    """Numbers items so that those of one adduct and kind, each within tolerance of the next, share a number.

    A molecule's replicate spectra, such as Enveda's at three energies and
    their merge, show the same fragments; each cluster is counted once.
    """
    keys = pd.factorize(adducts)[0] * 2 + items["kind"]
    order = np.lexsort((items["target"], keys))
    starts = np.ones(len(order), dtype=bool)
    starts[1:] = (np.diff(keys[order]) != 0) | (np.diff(items["target"][order]) > items["tolerance"][order][1:])
    clusters = np.empty(len(order), np.int64)
    clusters[order] = np.cumsum(starts) - 1
    return clusters


def _representatives(items: dict, read: np.ndarray) -> np.ndarray:
    """The best-ranked of the `read` items in each cluster holding one."""
    chosen = np.flatnonzero(read)
    chosen = chosen[np.lexsort((items["rank"][chosen], items["cluster"][chosen]))]
    first = np.ones(len(chosen), dtype=bool)
    first[1:] = np.diff(items["cluster"][chosen]) != 0
    return chosen[first]


def _item_errors(counts: np.ndarray, items: dict, molecules: np.ndarray, gained: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray]:
    """|_errors| of `items` in each candidate of `counts`, and the DECOYS_PER_SIDE decoy windows each hits."""
    errors, hits = _errors(counts, molecules, gained, items["spectrum"], items["kind"], items["target"],
                           items["tolerance"], DECOYS_PER_SIDE, ION_MASSES, ffm.RATIO_LOW, ffm.RATIO_HIGH, RDBE_FLOORS,
                           BUFFER_ROWS)
    return np.abs(errors), hits


def _scores(errors: np.ndarray, hits: np.ndarray, items: dict, genuine: np.ndarray) -> np.ndarray:
    """Per candidate and item, the log likelihood ratio of the candidate being the molecule's formula.

    A genuine item, a part of the molecule, is explained by the molecule's
    formula; any other item is explained by a formula only by chance, at the
    rate its decoys give. Explaining an item a formula seldom explains by
    chance counts most; missing one costs what its genuineness says.
    """
    chance = _chance(hits)
    return np.where(errors <= items["tolerance"], np.log(genuine / chance + 1 - genuine), np.log(1 - genuine))


def _values(errors: np.ndarray, scores: np.ndarray, items: dict, kinds: tuple, top: int, keep, selected=True
            ) -> np.ndarray:
    """What a VARIANTS ranking reads of each candidate: its misses for "misses", else its summed score.

    Items read are the _representatives of those of `kinds` from each
    spectrum's `top` peaks, and `selected`.
    """
    read = _representatives(items, np.isin(items["kind"], kinds) & (items["rank"] < top) & selected)
    if keep == "misses":
        return (errors[:, read] > items["tolerance"][read]).sum(axis=1)
    return scores[:, read].sum(axis=1)


def _tiers(values: np.ndarray, rule, members: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each candidate's tier, lower ranked first, and whether it is kept, under a _rules rule among `members`.

    None keeps all in one tier. "misses" keeps the members missing no more
    items than the best and tiers by misses. A margin keeps those scoring
    within it of the best, all in the first tier, and tiers the rest by how
    far below the best they score.
    """
    if rule is None or not members.any():
        return np.zeros(len(values)), np.ones(len(values), dtype=bool)
    if rule == "misses":
        return values.astype(float), values == values[members].min()
    best = values[members].max()
    kept = values >= best - rule
    return np.where(kept, 0.0, best - values), kept


def _ranking(tiers: np.ndarray, kept: np.ndarray, mass_errors: np.ndarray, members: np.ndarray, true: int,
             name: str) -> dict:
    """How `members` fare ranked by tier, then mass error: how many, how many kept, and the true formula's fate.

    The rank counts from 1, 0 if the true formula is not a member.
    """
    fields = {f"count_{name}": int(members.sum()), f"kept_{name}": int((members & kept).sum())}
    if true < 0 or not members[true]:
        return {**fields, f"rank_{name}": 0, f"kept_true_{name}": False}
    ahead = members & ((tiers < tiers[true]) | ((tiers == tiers[true]) & (mass_errors < mass_errors[true])))
    return {**fields, f"rank_{name}": int(ahead.sum()) + 1, f"kept_true_{name}": bool(kept[true])}


def _first(tiers: np.ndarray, mass_errors: np.ndarray, members: np.ndarray) -> int:
    """The member ranked first by tier, then mass error; -1 if there is none."""
    rows = np.flatnonzero(members)
    return int(rows[np.lexsort((mass_errors[rows], tiers[rows]))[0]]) if len(rows) else -1


def _strict(misses: np.ndarray, members: np.ndarray, true: int, name: str) -> dict:
    """The members missing no item at all, and whether the true formula is one."""
    return {f"strict_{name}": int((members & (misses == 0)).sum()),
            f"strict_true_{name}": bool(true >= 0 and members[true] and misses[true] == 0)}


def _candidates(group: pd.DataFrame, library: dict, true_key: int) -> dict:
    """The formulas a molecule's masses allow, as given and calibrated, that any SETS holds.

    A formula is listed when it lies within CANDIDATE_PPM of the spectra's
    pooled mass, of any one spectrum's mass, or of the pooled mass off by one
    of MISREADS. Its atoms are bounded by the library's bounds, raised to
    BOUND_FLOORS.

    Returns:
        The "pooled" mass of each of SETUPS, and per candidate its "counts",
        "mass", membership of each of SETS, whether it is "listed" from each
        setup's masses, and "true", the true formula's candidate, -1 if none.
    """
    masses = group["mass"].to_numpy()
    calibrated = masses * (1 - library["offsets"][group["offset_group"].to_numpy()] * 1e-6)
    pooled = dict(zip(SETUPS, (float(np.median(masses)), float(np.median(calibrated)))))
    centers = {setup: np.concatenate([[pooled[setup]], spectra, pooled[setup] + MISREADS])
               for setup, spectra in zip(SETUPS, (masses, calibrated))}
    counts, golden = ffm._candidates(np.concatenate(list(centers.values())),
                                     np.maximum(library["bounds"], BOUND_FLOORS), CANDIDATE_PPM)
    keys = counts.astype(np.int64) @ ffm.KEY_WEIGHTS
    known = np.isin(keys, library["keys"])
    held = golden | known
    keys, counts = keys[held], counts[held]
    candidate_masses = counts @ ffm.ELEMENT_MASSES
    return {"pooled": pooled, "counts": counts, "mass": candidate_masses, "golden": golden[held],
            "library": known[held], "listed": {setup: _near(candidate_masses, centers[setup]) for setup in SETUPS},
            "true": int(np.flatnonzero(keys == true_key)[0]) if (keys == true_key).any() else -1}


def _near(masses: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Whether each of `masses` lies within CANDIDATE_PPM of any of `centers`, one distinct center at a time."""
    near = np.zeros(len(masses), dtype=bool)
    for center in np.unique(centers):
        near |= np.abs(masses - center) <= center * CANDIDATE_PPM * 1e-6
    return near


def _read(group: pd.DataFrame, peaks: Peaks, tolerances: dict, ions: dict, genuine: dict, library: dict,
          true_key: int) -> dict:
    """A molecule's candidates, its spectra's evidence, and every candidate's error, decoys and score per item.

    The spectra of a molecule heavier than MAX_READ_MASS are not read.
    """
    candidates = _candidates(group, library, true_key)
    read = group if candidates["pooled"]["_calibrated"] <= MAX_READ_MASS else group.iloc[:0]
    items, molecules, gained = _items(read, peaks, tolerances, ions)
    errors, hits = _item_errors(candidates["counts"], items, molecules, gained)
    items["genuine"] = np.array([genuine.get(key, GENUINE_BOUNDS[0])
                                 for key in zip(items["family"], items["kind"], items["rank"])])
    return {"candidates": candidates, "items": items, "molecules": molecules, "errors": errors, "hits": hits,
            "scores": _scores(errors, hits, items, items["genuine"])}


def _evaluate(group: pd.DataFrame, peaks: Peaks, tolerances: dict, ions: dict, genuine: dict, rules: dict,
              library: dict, true_key: int) -> tuple[dict, list[dict]]:
    """Ranks a molecule's candidate formulas by every one of VARIANTS, SETUPS and SETS, and by each energy's spectra.

    Returns:
        _ranking's fields of each "<set>_<variant><setup>", _strict's of
        those keeping by misses, and the evidence's size; and per collision
        energy of its spectra read, MAIN from those spectra alone.
    """
    started = time.perf_counter()
    read = _read(group, peaks, tolerances, ions, genuine, library, true_key)
    candidates, items, errors, scores = read["candidates"], read["items"], read["errors"], read["scores"]
    values = {variant: _values(errors, scores, items, kinds, top, keep)
              for variant, (kinds, top, keep) in VARIANTS.items()}
    heteroatoms = candidates["counts"][:, 2:].sum(axis=1)  # atoms other than C and H
    record = {"pooled_mass": candidates["pooled"][""], "pooled_calibrated_mass": candidates["pooled"]["_calibrated"],
              "spectra_read": len(read["molecules"]), "fragments": int((items["kind"] == FRAGMENT).sum()),
              "losses": int((items["kind"] == LOSS).sum()),
              "heteroatoms_true": int(heteroatoms[candidates["true"]]) if candidates["true"] >= 0 else -1}
    by_energy = []
    for setup, pooled in candidates["pooled"].items():
        mass_errors = np.abs(candidates["mass"] - pooled) / pooled * 1e6
        inside = candidates["listed"][setup]
        for name in SETS:
            members = candidates[name] & inside
            for variant, rule in rules.items():
                label = f"{name}_{variant}{setup}"
                tiers, kept = _tiers(values[variant], rule, members)
                record |= _ranking(tiers, kept, mass_errors, members, candidates["true"], label)
                if rule == "misses":
                    record |= _strict(values[variant], members, candidates["true"], label)
                if f"{name}{setup}" == "golden_calibrated" and variant in HETEROATOM_RANKINGS:
                    first = _first(tiers, mass_errors, members)
                    record[f"heteroatoms_{variant}"] = int(heteroatoms[first]) if first >= 0 else -1
        if setup == "_calibrated":
            kinds, top, keep = VARIANTS["both"]
            members = candidates["golden"] & inside
            for energy in np.unique(items["energy"]):
                energy_values = _values(errors, scores, items, kinds, top, keep, items["energy"] == energy)
                by_energy.append({"energy": energy, **_ranking(*_tiers(energy_values, rules["both"], members),
                                                               mass_errors, members, candidates["true"], MAIN)})
    record["seconds"] = time.perf_counter() - started
    return record, by_energy


# ---- Summaries ----

def _summary(frame: pd.DataFrame, name: str) -> dict:
    """Candidates and kept ones, how often the true formula is kept, and top-k of a ranking over frame's molecules."""
    ranks = frame[f"rank_{name}"]
    summary = {"n": int(len(frame)), "count": ffm._distribution(frame[f"count_{name}"]),
               "kept": ffm._distribution(frame[f"kept_{name}"]), "covered": float((ranks > 0).mean()),
               "kept_true": float(frame[f"kept_true_{name}"].mean()),
               **{f"top{k}": float(((ranks > 0) & (ranks <= k)).mean()) for k in ffm.TOP_KS}}
    if f"strict_{name}" in frame:
        summary |= {"strict": ffm._distribution(frame[f"strict_{name}"]),
                    "strict_true": float(frame[f"strict_true_{name}"].mean())}
    return summary


def _grouped(frame: pd.DataFrame, column: str, names: tuple[str, ...] = COMPARED) -> list[dict]:
    """_summary of each of `names` per value of `column`, in its order."""
    return [{column: str(value), **{name: _summary(group, name) for name in names}}
            for value, group in frame.groupby(column, observed=True, sort=True)]


def _histograms(errors: pd.DataFrame) -> dict:
    """Counts of each family's finite calibration errors in each ERROR_EDGES bin, ppm."""
    finite = errors[np.isfinite(errors["error_ppm"])]
    return {family: np.histogram(group["error_ppm"].clip(ERROR_EDGES[0], ERROR_EDGES[-1]), ERROR_EDGES)[0].tolist()
            for family, group in finite.groupby("family")}


def _within(errors: pd.DataFrame) -> dict:
    """Per family and mode: peaks, and the shares with a part of the true ion within 1, 2, 5, 10 and 20 ppm."""
    return {f"{family} {mode}": {"n": int(len(group)), **{
        f"within_{ppm}ppm": float((group["error_ppm"].abs() <= ppm).mean()) for ppm in (1, 2, 5, 10, 20)}}
        for (family, mode), group in errors.groupby(["family", "mode"])}


# ---- Examples ----

def _example(group: pd.DataFrame, peaks: Peaks, tolerances: dict, ions: dict, genuine: dict, rules: dict,
             library: dict, true_key: int) -> dict:
    """A molecule's closest EXAMPLE_ROWS candidates by calibrated mass, with what its spectra say about each.

    Returns:
        The table, the true formula's row added when it ranks lower, and
        for the spectrum with the most fragments, each item's parts in the
        true ion and which of the closest GRID_CANDIDATES wrong candidates
        explain it.
    """
    read = _read(group, peaks, tolerances, ions, genuine, library, true_key)
    candidates, items, errors, scores = read["candidates"], read["items"], read["errors"], read["scores"]
    pooled = candidates["pooled"]["_calibrated"]
    mass_errors = (pooled - candidates["mass"]) / candidates["mass"] * 1e6
    members = candidates["golden"] & candidates["listed"]["_calibrated"]
    values = {variant: _values(errors, scores, items, *VARIANTS[variant])
              for variant in ("count_fragments", "count_losses", "both")}
    tiers, kept = _tiers(values["both"], rules["both"], members)
    rows = np.flatnonzero(members)
    by_mass = rows[np.argsort(np.abs(mass_errors[rows]), kind="stable")]
    by_evidence = rows[np.lexsort((np.abs(mass_errors[rows]), tiers[rows]))]
    true = candidates["true"]
    shown = list(by_mass[:EXAMPLE_ROWS]) + ([true] if true in by_mass[EXAMPLE_ROWS:] else [])
    best = values["both"][rows].max() if len(rows) else 0.0
    table = [{"formula": ffm._hill(candidates["counts"][row]), "mass": float(candidates["mass"][row]),
              "error_ppm": float(mass_errors[row]), "mass_rank": int(np.flatnonzero(by_mass == row)[0]) + 1,
              "fragment_misses": int(values["count_fragments"][row]), "loss_misses": int(values["count_losses"][row]),
              "score_gap": float(best - values["both"][row]), "kept": bool(kept[row]),
              "rank": int(np.flatnonzero(by_evidence == row)[0]) + 1, "true": bool(row == true)} for row in shown]
    example = {"pooled_calibrated_mass": pooled, "candidates": int(members.sum()), "kept": int((members & kept).sum()),
               "spectra_read": int(len(read["molecules"])), "fragments": int((items["kind"] == FRAGMENT).sum()),
               "losses": int((items["kind"] == LOSS).sum()), "table": table}
    if true >= 0 and len(read["molecules"]):
        rivals = [row for row in by_mass if row != true][:GRID_CANDIDATES]
        example["spectrum"] = _example_spectrum(group, peaks, tolerances, ions, read, rivals)
    return example


def _example_spectrum(group: pd.DataFrame, peaks: Peaks, tolerances: dict, ions: dict, read: dict,
                      rivals: list[int]) -> dict:
    """_example's reading of the spectrum read with the most fragment peaks."""
    candidates, items, errors, hits = read["candidates"], read["items"], read["errors"], read["hits"]
    chosen = int(np.bincount(items["spectrum"][items["kind"] == FRAGMENT]).argmax())
    spectrum = [spectrum for spectrum in group.itertuples()
                if (spectrum.family, spectrum.mode) in tolerances and ions[spectrum.adduct] is not None][chosen]
    molecules, gained, charge = ions[spectrum.adduct]
    true = candidates["true"]
    ion = np.concatenate([candidates["counts"][true], [0, 0]]).astype(np.int64) * molecules + gained
    mzs, intensities = peaks.of(spectrum.row)
    explained = errors <= items["tolerance"]
    chance = _chance(hits)
    rows = []
    for item in np.flatnonzero(items["spectrum"] == chosen):
        parts = _parts(ion, items["target"][item], items["tolerance"][item], RDBE_FLOORS[items["kind"][item]])
        row = {"kind": ("fragment", "loss")[items["kind"][item]], "target": float(items["target"][item]),
               "rank": int(items["rank"][item]), "genuine": float(items["genuine"][item]),
               "chance": float(chance[true, item]), "parts": [formula for formula, _ in parts[:3]],
               "error_ppm": float(parts[0][1] / items["target"][item] * 1e6) if parts else None,
               "rivals": [bool(explained[rival, item]) for rival in rivals]}
        if items["kind"][item] == FRAGMENT:
            row["mz"] = float(items["target"][item] - charge * main.ELECTRON_MASS)
            row["intensity"] = float(intensities[np.argmin(np.abs(mzs - row["mz"]))])
            if parts:
                part = np.zeros(len(ION_ELEMENTS), np.int64)
                for element, count in main.ELEMENT.findall(parts[0][0]):
                    part[ION_COLUMN[element]] = int(count or 1)
                row["lost"] = ffm._hill(ion - part, ION_COLUMN, ION_HILL_ORDER)
        rows.append(row)
    return {"row": int(spectrum.row), "adduct": spectrum.adduct, "energy": spectrum.energy, "family": spectrum.family,
            "ion": ffm._hill(ion, ION_COLUMN, ION_HILL_ORDER), "precursor_mz": float(spectrum.precursor_mz),
            "rivals": [ffm._hill(candidates["counts"][rival]) for rival in rivals], "items": rows}


# ---- Report ----

def _rows(data: ffm.TrainData, ions: dict) -> dict[str, np.ndarray]:
    """Masks of train rows: "evaluated", "calibration", "holdout", and "peak_by_peak", that artifact's molecule."""
    with_mass = np.isfinite(data.mass) & (data.formula_codes >= 0)
    usable = with_mass.copy()
    usable[usable] = data.formula_usable[data.formula_codes[usable]]
    readable = np.array([ions[adduct] is not None for adduct in data.train["adduct"].cat.categories])
    adduct_codes = data.train["adduct"].cat.codes.to_numpy()
    usable &= (adduct_codes >= 0) & readable[adduct_codes] & np.isin(data.family, HIGH_RESOLUTION)
    inchikeys = data.train["inchikey14"].cat.categories
    peak_by_peak = (data.folds != -1) & with_mass & (
        data.molecule_codes == (inchikeys.get_loc(ffm.PEAK_BY_PEAK) if ffm.PEAK_BY_PEAK in inchikeys else -2))
    return {"evaluated": (data.places >= 0) & (data.places < ffm.EVALUATION_SOURCES) & with_mass,
            "calibration": ((data.places >= ffm.EVALUATION_SOURCES)
                            & (data.places < ffm.EVALUATION_SOURCES + CALIBRATION_SOURCES) & usable),
            "holdout": (data.folds == -1) & with_mass, "peak_by_peak": peak_by_peak}


def _molecule(data: ffm.TrainData, source: int, group: pd.DataFrame) -> dict:
    """An evaluation molecule's source, fold, identity, formula, mass, spectra, main family and library."""
    code = group["formula"].iat[0]
    return {"source": source, "fold": int(group["fold"].iat[0]),
            "inchikey14": data.train["inchikey14"].iat[group["row"].iat[0]], "formula": data.formulas[code],
            "usable": bool(data.formula_usable[code]), "true_mass": float(data.formula_masses[code]),
            "spectra": len(group), "family": group["family"].mode().iat[0],
            "library_name": group["library_name"].iat[0]}


def _holdout(data: ffm.TrainData, spectra: pd.DataFrame, evaluate) -> dict:
    """HOLDOUT_RANKINGS' _summary over the holdout molecules, ranked once with the library of all folds.

    Everything they are ranked by was fixed on other molecules, and only
    these totals are kept: no holdout molecule is written out or shown.
    """
    groups = [group for _, group in spectra.groupby("source", sort=True)]
    with ThreadPoolExecutor(main.N_JOBS) as pool:
        records = [record for record, _ in pool.map(evaluate, groups)]
    frame = pd.DataFrame([{"usable": bool(data.formula_usable[group["formula"].iat[0]])} | record
                          for group, record in zip(groups, records)])
    scored = frame[frame["usable"]]
    ffm._log(f"Ranked the {len(scored):,} holdout molecules; their formula is listed for "
             f"{_summary(scored, LIST)['kept_true']:.3f} of them")
    return {name: _summary(scored, name) for name in HOLDOUT_RANKINGS}


def run() -> dict:
    """Ranks the evaluation molecules' formulas with their spectra and writes spectrum_report.json and its tables."""
    started = time.time()
    rng = np.random.default_rng(main.SEED)
    _check_ions()
    data_dir = main._data_dir()
    data = ffm._train_data(data_dir)
    ffm._log(f"Read {len(data.train):,} train spectra; "
             f"{np.count_nonzero(data.folds == -1):,} holdout ones are left out")
    libraries = ffm._libraries(data, (*range(main.N_FOLDS), -1))
    ions = {adduct: _ion(adduct) for adduct in data.train["adduct"].cat.categories}
    masks = _rows(data, ions)
    rows = np.flatnonzero(masks["evaluated"] | masks["calibration"] | masks["holdout"] | masks["peak_by_peak"])
    peaks = _peaks(data_dir, rows, data.mz)
    ffm._log(f"Kept {len(peaks.mzs):,} peaks of {len(rows):,} spectra that may be fragments")
    spectra = ffm._spectra(data, rows)
    spectra["mode"] = data.train["ionization_mode"].to_numpy()[rows].astype(str)
    spectra["precursor_mz"] = data.mz[rows]

    calibrating = spectra[masks["calibration"][rows]]
    calibration = _calibration_errors(calibrating, peaks, data, ions)
    tolerances = _tolerances(calibration, data.train["ionization_mode"].cat.categories)
    ffm._log(f"Fragment tolerances from {len(calibration):,} calibration peaks: "
             + ", ".join(f"{family} {mode} {ppm:.1f} ppm, {floor * 1e3:.2f} mDa"
                         for (family, mode), (ppm, floor) in tolerances.items()))
    genuineness = _genuineness(calibrating, peaks, data, ions, tolerances)
    genuine = _genuine_lookup(genuineness)
    ffm._log(f"Genuineness of {int(genuineness['items'].sum()):,} calibration items read")

    def true_gaps(group: pd.DataFrame) -> dict[str, float]:
        return _true_gaps(group, peaks, tolerances, ions, genuine, libraries[int(group["fold"].iat[0])],
                          int(data.formula_keys[group["formula"].iat[0]]))

    with ThreadPoolExecutor(main.N_JOBS) as pool:
        gaps = pd.DataFrame(list(pool.map(true_gaps, (group for _, group in calibrating.groupby("source")))))
    rules = _rules(gaps)
    ffm._log(f"Margins keeping calibration molecules' own formulas, from {len(gaps.dropna()):,} molecules: "
             + ", ".join(f"{variant} {rule:.2f}" for variant, rule in rules.items() if isinstance(rule, float)))

    evaluated = spectra[masks["evaluated"][rows]]
    groups = list(evaluated.groupby("source", sort=True))
    ffm._log(f"Ranking the candidate formulas of {len(groups):,} molecules from {len(evaluated):,} spectra")

    def evaluate(group: pd.DataFrame) -> tuple[dict, list[dict]]:
        return _evaluate(group, peaks, tolerances, ions, genuine, rules, libraries[int(group["fold"].iat[0])],
                         int(data.formula_keys[group["formula"].iat[0]]))

    ranking_started = time.time()
    results = []
    with ThreadPoolExecutor(main.N_JOBS) as pool:
        for result in pool.map(evaluate, (group for _, group in groups)):
            results.append(result)
            if len(results) % LOG_EVERY == 0:
                ffm._log(f"Ranked {len(results):,}/{len(groups):,} molecules")
    ranking_seconds = time.time() - ranking_started
    ffm._log(f"Ranked in {ranking_seconds:.1f} s on {main.N_JOBS} threads")

    holdout = _holdout(data, spectra[masks["holdout"][rows]], evaluate)
    molecules = pd.DataFrame([_molecule(data, int(source), group) | record
                              for (source, group), (record, _) in zip(groups, results)])
    molecules["mass_bin"] = pd.cut(molecules["true_mass"], ffm.MASS_EDGES, right=False)
    curve_mass = molecules["true_mass"].clip(*ffm.CURVE_RANGE)
    molecules["curve_bin"] = (curve_mass // ffm.CURVE_STEP * ffm.CURVE_STEP).clip(
        upper=ffm.CURVE_RANGE[1] - ffm.CURVE_STEP)
    scored = molecules[molecules["usable"]]
    energies = pd.DataFrame([{"source": int(source), "library_name": group["library_name"].iat[0], **entry}
                             for (source, group), (_, by_energy) in zip(groups, results) for entry in by_energy])
    baseline = [column for column in scored if column.endswith(f"_{BASELINE}")]
    energies = energies.merge(scored[["source", *baseline]], on="source")  # the same molecules ranked by mass alone
    enveda = scored[scored["library_name"] == "enveda-180"]
    names = [f"{name}_{variant}{setup}" for setup in SETUPS for name in SETS for variant in VARIANTS]

    report = {
        "run": {"finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "seconds_ranking_wall": ranking_seconds, "seconds_ranking_summed": float(molecules["seconds"].sum()),
                "threads": main.N_JOBS, "candidate_ppm": CANDIDATE_PPM, "peaks_per_spectrum": PEAKS_PER_SPECTRUM,
                "min_intensity": MIN_INTENSITY, "loss_range": LOSS_RANGE, "isotope_share": ISOTOPE_SHARE,
                "tolerance_quantile": TOLERANCE_QUANTILE, "calibration_sources_per_fold": CALIBRATION_SOURCES,
                "decoys_per_side": DECOYS_PER_SIDE, "keep_share": KEEP_SHARE, "rules": rules,
                "max_read_mass": MAX_READ_MASS,
                "calibration_gaps": {variant: ffm._distribution(gaps[variant]) for variant in gaps},
                "variants": {name: {"kinds": [("fragment", "loss")[kind] for kind in kinds], "top": top, "keep": keep}
                             for name, (kinds, top, keep) in VARIANTS.items()}},
        "data": {
            "evaluation_molecules": len(molecules), "evaluation_spectra": len(evaluated),
            "scored_molecules": len(scored),
            "calibration_molecules": int(calibrating["source"].nunique()), "calibration_spectra": len(calibrating),
            "calibration_peaks": len(calibration), "spectra_read": int(scored["spectra_read"].sum()),
            "spectra": int(scored["spectra"].sum()),
            "molecules_without_spectra_read": int((scored["spectra_read"] == 0).sum()),
            "molecules_too_heavy_to_read": int((scored["pooled_calibrated_mass"] > MAX_READ_MASS).sum()),
            "fragments_per_molecule": ffm._distribution(scored["fragments"]),
            "losses_per_molecule": ffm._distribution(scored["losses"]),
            "spectra_read_per_molecule": ffm._distribution(scored["spectra_read"]),
            "evaluation_families": evaluated["family"].value_counts().to_dict(),
        },
        "tolerances": {f"{family} {mode}": {"ppm": ppm, "floor_mda": floor * 1e3}
                       for (family, mode), (ppm, floor) in tolerances.items()},
        "calibration": {"edges": ERROR_EDGES.tolist(), "histograms": _histograms(calibration),
                        "within": _within(calibration)},
        "genuineness": genuineness.to_dict(orient="records"),
        "accuracy": {
            "overall": {name: _summary(scored, name) for name in names},
            "enveda": {name: _summary(enveda, name) for name in names},
            "with_spectra": {name: _summary(scored[scored["spectra_read"] > 0], name) for name in COMPARED},
            "by_mass_bin": _grouped(scored, "mass_bin"),
            "enveda_by_mass_bin": _grouped(enveda, "mass_bin"),
            "by_library": _grouped(scored, "library_name"),
            "by_family": _grouped(scored, "family"),
            "curve": [{"mass": float(start), "n": int(len(group)), "count": float(group[f"count_{BASELINE}"].median()),
                       "kept": float(group[f"kept_{MAIN}"].median()),
                       "kept_count_both": float(group["kept_golden_count_both_calibrated"].median())}
                      for start, group in scored.groupby("curve_bin")],
            "enveda_by_energy": _grouped(energies[energies["library_name"] == "enveda-180"], "energy",
                                         (MAIN, BASELINE)),
            "by_energy": _grouped(energies, "energy", (MAIN, BASELINE)),
        },
        "heteroatoms": {ranking: float(scored.loc[scored[f"heteroatoms_{ranking}"] >= 0,
                                                  f"heteroatoms_{ranking}"].mean())
                        for ranking in ("true", *HETEROATOM_RANKINGS)},
        "holdout": holdout,
        "examples": {},
    }

    peak_by_peak = spectra[masks["peak_by_peak"][rows]]
    if len(peak_by_peak):
        report["examples"]["peak_by_peak"] = {
            "inchikey14": ffm.PEAK_BY_PEAK, "formula": data.formulas[peak_by_peak["formula"].iat[0]],
            **_example(peak_by_peak, peaks, tolerances, ions, genuine, rules,
                       libraries[int(peak_by_peak["fold"].iat[0])],
                       int(data.formula_keys[peak_by_peak["formula"].iat[0]]))}
    typical = enveda[enveda["true_mass"].between(*TYPICAL_MASSES)]
    by_source = dict(groups)
    for label, pool in (("rescued", typical[(typical[f"rank_{BASELINE}"] > 1) & (typical[f"rank_{MAIN}"] == 1)]),
                        ("lost", typical[(typical[f"rank_{BASELINE}"] > 0) & ~typical[f"kept_true_{MAIN}"]])):
        if pool.empty:
            continue
        chosen = pool.iloc[rng.integers(len(pool))]
        group = by_source[chosen["source"]]
        report["examples"][label] = {
            "inchikey14": chosen["inchikey14"], "formula": chosen["formula"], "true_mass": float(chosen["true_mass"]),
            "pool_size": int(len(pool)), "mass_rank": int(chosen[f"rank_{BASELINE}"]),
            "rank": int(chosen[f"rank_{MAIN}"]),
            **_example(group, peaks, tolerances, ions, genuine, rules, libraries[int(chosen["fold"])],
                       int(data.formula_keys[group["formula"].iat[0]]))}

    report["run"]["seconds"] = round(time.time() - started)
    (OUTPUT_DIR / "spectrum_report.json").write_text(json.dumps(report, indent=1, default=ffm._json_default) + "\n")
    molecules.drop(columns=["mass_bin"]).to_parquet(OUTPUT_DIR / "spectrum_molecules.parquet", index=False)
    calibration.to_parquet(OUTPUT_DIR / "spectrum_calibration.parquet", index=False)
    before, after = report["accuracy"]["overall"][BASELINE], report["accuracy"]["overall"][MAIN]
    ffm._log(f"Closest formula right {before['top1']:.3f} → {after['top1']:.3f} with the spectra; candidates "
             f"{before['count']['median']:.0f} → {after['kept']['median']:.0f} kept, true formula kept "
             f"{after['kept_true']:.3f}, of {len(scored):,} molecules; wrote {OUTPUT_DIR}")
    return report


def _listed(group: pd.DataFrame, library: dict, true_key: int) -> dict:
    """Whether _candidates lists a molecule's formula among its calibrated masses' golden ones, and how many."""
    candidates = _candidates(group, library, true_key)
    listed = candidates["golden"] & candidates["listed"]["_calibrated"]
    return {"listed": bool(candidates["true"] >= 0 and listed[candidates["true"]]), "candidates": int(listed.sum())}


def _list_summary(records: pd.DataFrame) -> dict:
    """How many molecules have their formula listed, and the lists' sizes."""
    return {"n": int(len(records)), "listed": float(records["listed"].mean()),
            "missed": int((~records["listed"]).sum()), "candidates": ffm._distribution(records["candidates"])}


def run_lists(name: str) -> dict:
    """Scores _candidates' formula lists on the "evaluated" or "holdout" molecules; writes formula_lists_<name>.json.

    No peak is read. The holdout is listed from the library of all folds,
    and only its totals are kept.
    """
    started = time.time()
    data = ffm._train_data(main._data_dir())
    libraries = ffm._libraries(data, (*range(main.N_FOLDS), -1))
    masks = _rows(data, {adduct: _ion(adduct) for adduct in data.train["adduct"].cat.categories})
    groups = [group for _, group in ffm._spectra(data, np.flatnonzero(masks[name])).groupby("source")
              if data.formula_usable[group["formula"].iat[0]]]

    def listed(group: pd.DataFrame) -> dict:
        library = libraries[int(group["fold"].iat[0])]
        return _listed(group, library, int(data.formula_keys[group["formula"].iat[0]]))

    with ThreadPoolExecutor(main.N_JOBS) as pool:
        summary = _list_summary(pd.DataFrame(list(pool.map(listed, groups))))
    ffm._log(f"{name}: formula listed for {summary['listed']:.4f} of {summary['n']:,} molecules, "
             f"{summary['candidates']['median']:.0f} candidates (median)")
    report = {"molecules": name, **summary, "candidate_ppm": CANDIDATE_PPM, "misreads_da": MISREADS.tolist(),
              "bound_floors": BOUND_FLOORS.tolist(), "seconds": round(time.time() - started)}
    (OUTPUT_DIR / f"formula_lists_{name}.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    run()
