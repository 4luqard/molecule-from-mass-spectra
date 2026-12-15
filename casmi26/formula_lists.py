"""Formula candidate lists that hold the right formula for 99.9% of CV molecules, every rule learned out of fold.

formula_from_spectrum's lists hold the golden formulas within CANDIDATE_PPM of
a molecule's masses (the pooled mass, each spectrum's, and the pooled mass off
by a proton or a 37Cl or 81Br isotope), and miss the right formula for 1% of
CV molecules: formulas that fail the golden rules or the bounds, precursor
m/z recorded with a few decimals or by an imprecise instrument, and adducts
read wrong. A fold's lists here also hold, each rule read from the spectra
and formulas of the other folds, as pipeline.py's CV guesses from them:
- every library formula within a lookup window of the masses, whatever its
  chemistry, the window being the LOOKUP_QUANTILE of the mass errors of
  library spectra of the same instrument, ion mode and precursor decimals;
- golden formulas within an enumeration window, the ENUMERATION_QUANTILE of
  those errors, never narrower than CANDIDATE_PPM;
- golden formulas past the bounds' N, O and S counts, from a heavy table
  reaching the library's most, at masses where library formulas hold them;
- formulas past the bounds' halogen counts, from a halogen table holding
  every halogen count some library formula holds as many of, with the
  extended ratios of Kind and Fiehn, at masses where library formulas
  hold them;
- below ODD_MAX_MASS, formulas within the bounds that fail the golden
  ratios but pass the extended ones, and formulas holding no carbon;
- the library formulas' one-edit neighbours (EDITS) within the enumeration
  window (the lookup window with NEIGHBOURS_WITHIN_LOOKUP);
- library formulas and neighbours at the masses other adducts, or mass
  shifts, give a spectrum, within its enumeration window, as a misread
  rarely meets a wild m/z: for each adduct label, instrument family and
  ion mode, those explaining at least RATE_PER_FORMULA of its library
  molecules per library formula they add to each of its lists, and their
  neighbours too where the rate pays for those as well.
Keys are columns test.parquet has: never the source library. The holdout is
never read, nor is test.parquet.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from casmi26 import formula_from_mass as ffm
from casmi26 import formula_from_spectrum as fs
from casmi26 import pipeline as main

CANDIDATE_PPM = fs.CANDIDATE_PPM
LOOKUP_QUANTILE = 0.999  # share of library spectra of a key whose mass the lookup window reaches
ENUMERATION_QUANTILE = {True: 0.99, False: 0.999}  # the enumeration window's share, families read or not
MAX_WINDOW_ERROR = 1.0  # Da; spectra off by more are misread or mislabelled, not window material
MIN_KEY_SPECTRA = 100  # fewer library spectra and a window key falls back to a coarser one
FALLBACK_WINDOW = 0.65  # Da, for spectra no key reaches: a nominal m/z's rounding and error
MAX_DECIMALS = 3  # precursor m/z decimals told apart; more read as this many
MIN_ALTERNATIVE_SPECTRA = 100  # library spectra an adduct needs to be another label's alternative
MIN_SHIFT_MOLECULES = 3  # library molecules a mass shift needs to be a hypothesis at all
RATE_PER_FORMULA = 1e-5  # share of a label's library molecules a hypothesis must explain per formula it adds
MIN_EVENTS = 3  # library molecules a hypothesis must explain for a label to use it
COST_SPECTRA = 300  # library spectra of a label its hypotheses' cost is averaged over
NEIGHBOURS_WITHIN_LOOKUP = False  # neighbours within the masses' lookup windows, not their enumeration windows
EDITS = {  # chemical edits whose results, from library formulas, are neighbours: homologues, halogen and
    # hydroxy substitutions, sugar, phosphate, sulfate and amino acid residues
    "CH2": {"C": 1, "H": 2}, "CF2": {"C": 1, "F": 2}, "Cl-H": {"Cl": 1, "H": -1}, "Br-H": {"Br": 1, "H": -1},
    "I-H": {"I": 1, "H": -1}, "F-H": {"F": 1, "H": -1}, "O": {"O": 1}, "H2": {"H": 2}, "H2O": {"H": 2, "O": 1},
    "NH": {"N": 1, "H": 1}, "CO2": {"C": 1, "O": 2}, "C2H2O": {"C": 2, "H": 2, "O": 1},
    "hexose": {"C": 6, "H": 10, "O": 5}, "S": {"S": 1}, "SO3": {"S": 1, "O": 3}, "HPO3": {"H": 1, "P": 1, "O": 3},
    "NH3": {"N": 1, "H": 3}, "C2H4": {"C": 2, "H": 4}, "CO": {"C": 1, "O": 1}, "C5H8": {"C": 5, "H": 8},
    "CHN": {"C": 1, "H": 1, "N": 1}, "Gly": {"C": 2, "H": 3, "N": 1, "O": 1}, "Ala": {"C": 3, "H": 5, "N": 1, "O": 1},
    "Ser": {"C": 3, "H": 5, "N": 1, "O": 2}, "Pro": {"C": 5, "H": 7, "N": 1, "O": 1},
    "Val": {"C": 5, "H": 9, "N": 1, "O": 1}, "Thr": {"C": 4, "H": 7, "N": 1, "O": 2},
    "Leu": {"C": 6, "H": 11, "N": 1, "O": 1}, "Asn": {"C": 4, "H": 6, "N": 2, "O": 2},
    "Asp": {"C": 4, "H": 5, "N": 1, "O": 3}, "Gln": {"C": 5, "H": 8, "N": 2, "O": 2},
    "Lys": {"C": 6, "H": 12, "N": 2, "O": 1}, "Glu": {"C": 5, "H": 7, "N": 1, "O": 3},
    "Met": {"C": 5, "H": 9, "N": 1, "O": 1, "S": 1}, "His": {"C": 6, "H": 7, "N": 3, "O": 1},
    "Phe": {"C": 9, "H": 9, "N": 1, "O": 1}, "Arg": {"C": 6, "H": 12, "N": 4, "O": 1},
    "Tyr": {"C": 9, "H": 9, "N": 1, "O": 2}, "Trp": {"C": 11, "H": 10, "N": 2, "O": 1},
    "Cys": {"C": 3, "H": 5, "N": 1, "O": 1, "S": 1},
}
HEAVY_COLUMNS = (2, 3, 5)  # N, O and S: the counts the heavy table raises past the bounds
HALOGEN_COLUMNS = (6, 7, 8, 9)  # F, Cl, Br and I: the counts the halogen table raises past the bounds
EXTENDED_LOW = np.array([0.0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0])  # element/C ratios Kind and Fiehn find 99.9% of
EXTENDED_HIGH = np.array([np.inf, 6.0, 4.0, 3.0, 2.0, 3.0, 6.0, 2.0, 2.0, np.inf])  # formulas within
HALOGEN_LOW = np.array([0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0])  # and with no least H/C, as perhalogenated ones hold none
ODD_MAX_MASS = 300.0  # Da; lighter windows also list formulas within the extended ratios, or without carbon
WINDOW_LEVELS = (("offset_group", "decimals"), ("family", "decimals"), ("decimals",))  # finest first
SHIFT, ADDUCT = 0, 1  # kinds of hypothesis


def _edit_array() -> np.ndarray:
    """EDITS as rows of ffm.ELEMENTS counts, each edit added and taken away."""
    rows = np.zeros((len(EDITS), len(ffm.ELEMENTS)), np.int64)
    for row, atoms in enumerate(EDITS.values()):
        for element, count in atoms.items():
            rows[row, ffm.COLUMN[element]] = count
    return np.concatenate([rows, -rows])


def _decimals(mz: np.ndarray) -> np.ndarray:
    """Decimals each m/z was recorded with, MAX_DECIMALS for that many or more."""
    out = np.full(len(mz), MAX_DECIMALS)
    for places in range(MAX_DECIMALS - 1, -1, -1):
        scaled = mz * 10.0 ** places
        out[np.abs(scaled - np.round(scaled)) < 1e-6] = places
    return out


@dataclass(frozen=True)
class Formulas:
    """Formulas sorted by mass: counts of ffm.ELEMENTS, masses and integer keys."""

    counts: np.ndarray
    masses: np.ndarray
    keys: np.ndarray

    @staticmethod
    def of(counts: np.ndarray) -> "Formulas":
        masses = counts @ ffm.ELEMENT_MASSES
        order = np.argsort(masses, kind="stable")
        counts = np.ascontiguousarray(counts[order]).astype(np.int16)
        return Formulas(counts, masses[order], counts.astype(np.int64) @ ffm.KEY_WEIGHTS)

    def near(self, centers: np.ndarray, widths: np.ndarray) -> np.ndarray:
        """Indices of the formulas within widths[i] of some centers[i], each once, ascending."""
        if not len(centers):
            return np.zeros(0, np.int64)
        firsts = np.searchsorted(self.masses, centers - widths, side="left")
        lasts = np.searchsorted(self.masses, centers + widths, side="right")
        found = [np.flatnonzero(np.abs(self.masses[a:b] - c) <= w) + a
                 for a, b, c, w in zip(firsts, lasts, centers, widths) if b > a]
        return np.unique(np.concatenate(found)) if found else np.zeros(0, np.int64)


@dataclass(frozen=True)
class Policy:
    """What one fold's lists hold beyond fs._candidates' golden formulas, read from the other folds.

    windows: per WINDOW_LEVELS level, the lookup window and both enumeration
    windows, Da, of each key. hypotheses: per (adduct code, family, mode),
    the kinds and parameters of the masses its spectra are also read at,
    and whether neighbours are looked up there too.
    """

    windows: dict
    hypotheses: dict
    library: Formulas
    neighbours: Formulas
    heavy_bounds: np.ndarray  # most of each ffm.ELEMENTS the heavy table reaches; N, O, S past the bounds
    heavy_min_mass: float  # Da; lighter windows are not searched in the heavy table
    shifts: np.ndarray  # Da, the mass shifts some label uses
    halogen_bounds: np.ndarray  # most of each ffm.ELEMENTS the halogen table reaches
    halogen_combos: np.ndarray  # F, Cl, Br, I counts it holds: those some library formula holds as many of
    halogen_min_mass: float  # Da; lighter windows are not searched in the halogen table


def _spectra(data: ffm.TrainData, rows: np.ndarray) -> pd.DataFrame:
    """Each of `rows` with what lists and their rules read: masses, m/z, adduct, instrument, mode and decimals."""
    adduct_codes = data.train["adduct"].cat.codes.to_numpy()[rows]
    return pd.DataFrame({
        "row": rows, "source": data.sources[rows], "fold": data.folds[rows], "mass": data.mass[rows],
        "true_mass": data.true_mass[rows], "mz": data.mz[rows], "adduct": adduct_codes,
        "offset_group": data.offset_groups[rows], "family": data.family[rows],
        "mode": data.train["ionization_mode"].to_numpy()[rows].astype(str), "decimals": _decimals(data.mz[rows]),
        "formula": data.formula_codes[rows]})


def _key_values(frame: pd.DataFrame, table: dict, column: int, default: float) -> np.ndarray:
    """Each row's value of `column` in the finest WINDOW_LEVELS key `table` holds, `default` where none does."""
    out = np.full(len(frame), np.nan)
    for level in WINDOW_LEVELS:
        if not table[level]:
            continue
        keys = pd.MultiIndex.from_frame(frame[list(level)]) if len(level) > 1 else pd.Index(frame[level[0]])
        index = pd.Index(list(table[level])) if len(level) == 1 else pd.MultiIndex.from_tuples(list(table[level]))
        values = np.array([value[column] for value in table[level].values()])
        place = index.get_indexer(keys)
        found = np.where(place >= 0, values[np.maximum(place, 0)], np.nan)
        out = np.where(np.isnan(out), found, out)
    return np.where(np.isnan(out), default, out)


def row_windows(policy: Policy, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Each spectrum's lookup window and enumeration window, Da, before CANDIDATE_PPM floors them."""
    look = _key_values(frame, policy.windows, 0, FALLBACK_WINDOW)
    read = np.isin(frame["family"].to_numpy(), fs.HIGH_RESOLUTION)
    enumeration = np.where(read, _key_values(frame, policy.windows, 1, FALLBACK_WINDOW),
                           _key_values(frame, policy.windows, 2, FALLBACK_WINDOW))
    return look, enumeration


def _hypothesis_masses(kinds, parameters, mz, mass, calibration, window, slopes, label_slope):
    """Calibrated masses and windows, Da, of hypotheses (rows) for spectra (columns).

    Another adduct's mass is read from the precursor m/z and calibrated; a
    shift is taken off the calibrated mass. A window scales with the m/z
    error another adduct's charge and molecules make of the mass error.
    """
    alternative = slopes[parameters[:, 0].astype(np.int64)]
    adduct = kinds[:, None] == ADDUCT
    centers = np.where(adduct, (alternative[:, None] * mz[None, :] + parameters[:, 1:2]) * calibration[None, :],
                       mass[None, :] * calibration[None, :] - parameters[:, 2:3])
    scale = np.where(adduct, np.abs(alternative[:, None] / label_slope[None, :]), 1.0)
    return centers, np.maximum(centers * CANDIDATE_PPM * 1e-6, window[None, :] * scale)


def row_hypotheses(policy: Policy, frame: pd.DataFrame, offsets: np.ndarray, look: np.ndarray,
                   enumeration: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The calibrated masses each spectrum is also read at, and their windows, Da, from its enumeration window or,
    for hypotheses read wide, its lookup window.

    Returns:
        Per spectrum the first of its hypotheses, then the end; their centers; their windows; and whether
        neighbours are looked up at them.
    """
    slopes, _ = _adduct_lines()
    calibration = 1 - offsets * 1e-6
    labels = frame[["adduct", "family", "mode"]].reset_index(drop=True)
    codes, uniques = pd.MultiIndex.from_frame(labels).factorize()
    keys = [(int(adduct), str(family), str(mode)) for adduct, family, mode in uniques]
    per_key = np.array([len(policy.hypotheses[key][0]) if key in policy.hypotheses else 0 for key in keys],
                       np.int64)
    counts = per_key[codes] if len(codes) else np.zeros(0, np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)])
    centers, widths = np.zeros(starts[-1]), np.zeros(starts[-1])
    with_neighbours = np.zeros(starts[-1], bool)
    mz, mass, adducts = frame["mz"].to_numpy(), frame["mass"].to_numpy(), frame["adduct"].to_numpy()
    for code, key in enumerate(keys):
        if key not in policy.hypotheses:
            continue
        members = np.flatnonzero(codes == code)
        kinds, parameters, neighboured, wide = policy.hypotheses[key]
        c, w = _hypothesis_masses(kinds, parameters, mz[members], mass[members], calibration[members],
                                  enumeration[members], slopes, slopes[adducts[members]])
        _, w_wide = _hypothesis_masses(kinds, parameters, mz[members], mass[members], calibration[members],
                                       look[members], slopes, slopes[adducts[members]])
        w = np.where(wide[:, None], w_wide, w)
        for column, member in enumerate(members):
            centers[starts[member]:starts[member + 1]] = c[:, column]
            widths[starts[member]:starts[member + 1]] = w[:, column]
            with_neighbours[starts[member]:starts[member + 1]] = neighboured
    return starts, centers, widths, with_neighbours


_LINES = {}


def _adduct_lines() -> tuple[np.ndarray, np.ndarray]:
    """ffm._adduct_lines of the categories set by set_adducts."""
    return _LINES["slopes"], _LINES["intercepts"]


def set_adducts(adducts: pd.Index) -> None:
    """Fixes the adduct categories hypotheses refer to, as train's adduct column codes them."""
    _LINES["slopes"], _LINES["intercepts"] = ffm._adduct_lines(adducts)


def _costs(candidates: pd.Index, codes: np.ndarray, lib: pd.DataFrame, offsets: np.ndarray, windows: tuple,
           kinds: np.ndarray, parameters: np.ndarray, slopes: np.ndarray, library_formulas: "Formulas",
           neighbours: "Formulas") -> dict:
    """Per (label code, hypothesis) of `candidates`, the formulas it adds to a list: library formulas within each
    of `windows` (the label's spectra's enumeration and lookup windows), and neighbours within CANDIDATE_PPM of it,
    each averaged over up to COST_SPECTRA of the label's spectra and one at least."""
    rng = np.random.default_rng(main.SEED)
    costs = {}
    for code, group in pd.Series(0, index=candidates).groupby(level=0):
        members = np.flatnonzero(codes == code)
        if len(members) > COST_SPECTRA:
            members = np.sort(rng.choice(members, COST_SPECTRA, replace=False))
        chosen = group.index.get_level_values(1).to_numpy()
        rows = lib.iloc[members]
        held = []
        for window in windows:
            c, w = _hypothesis_masses(kinds[chosen], parameters[chosen], rows["mz"].to_numpy(),
                                      rows["mass"].to_numpy(), 1 - offsets[members] * 1e-6, window[members], slopes,
                                      slopes[rows["adduct"].to_numpy()])
            held.append((np.searchsorted(library_formulas.masses, c + w, side="right")
                         - np.searchsorted(library_formulas.masses, c - w, side="left")).mean(axis=1))
        ppm = c * CANDIDATE_PPM * 1e-6
        near = (np.searchsorted(neighbours.masses, c + ppm, side="right")
                - np.searchsorted(neighbours.masses, c - ppm, side="left")).mean(axis=1)
        for i, hypothesis in enumerate(chosen):
            costs[code, hypothesis] = tuple(max(float(values[i]), 1.0) for values in (*held, near))
    return costs


def fit(data: ffm.TrainData, spectra: pd.DataFrame, library: dict, fold: int) -> Policy:
    """A fold's Policy, read from `spectra` of the other CV folds and their formulas.

    Args:
        data: train's metadata.
        spectra: _spectra of every CV row with a mass and a usable formula.
        library: ffm._libraries' library of the fold, whose offsets calibrate.
        fold: The fold whose lists the policy is for.
    """
    set_adducts(data.train["adduct"].cat.categories)
    slopes, intercepts = _adduct_lines()
    lib = spectra[spectra["fold"] != fold]
    offsets = library["offsets"][lib["offset_group"].to_numpy()]
    cal = lib["mass"].to_numpy() * (1 - offsets * 1e-6)
    true = lib["true_mass"].to_numpy()
    error = np.abs(cal - true)
    inside = error <= MAX_WINDOW_ERROR
    windows = {}
    for level in WINDOW_LEVELS:
        grouped = pd.Series(error[inside]).groupby([lib[column].to_numpy()[inside] for column in level])
        table = pd.DataFrame({"look": grouped.quantile(LOOKUP_QUANTILE),
                              "read": grouped.quantile(ENUMERATION_QUANTILE[True]),
                              "unread": grouped.quantile(ENUMERATION_QUANTILE[False]), "n": grouped.size()})
        table = table[table["n"] >= MIN_KEY_SPECTRA]
        windows[level] = {key: (row.look, row.read, row.unread) for key, row in table.iterrows()}
    empty = Formulas.of(np.zeros((0, 10), np.int64))
    policy = Policy(windows, {}, empty, empty, np.zeros(10, np.int64), np.inf, np.zeros(0), np.zeros(10, np.int64),
                    np.zeros((0, 4), np.int64), np.inf)
    look, enumeration = row_windows(policy, lib)
    width = np.maximum(cal * CANDIDATE_PPM * 1e-6, look)
    explained = error <= width
    explained |= (np.abs(cal[:, None] + fs.MISREADS[None, :] - true[:, None]) <= width[:, None]).any(axis=1)
    unexplained = np.flatnonzero(~explained)

    # Library formulas and their neighbours
    formula_codes = np.unique(lib["formula"].to_numpy())
    counts = data.formula_counts[formula_codes[data.formula_usable[formula_codes]]]
    library_formulas = Formulas.of(counts)
    neighbours = _neighbours(counts, library_formulas.keys)

    # Hypotheses: other adducts (of at least MIN_ALTERNATIVE_SPECTRA library spectra), then mass shifts, each read
    # within the enumeration window, or within the lookup window where what that adds pays for itself too
    adduct_counts = np.bincount(lib["adduct"].to_numpy()[lib["adduct"].to_numpy() >= 0], minlength=len(slopes))
    alternatives = np.flatnonzero((adduct_counts >= MIN_ALTERNATIVE_SPECTRA) & np.isfinite(slopes))
    u = lib.iloc[unexplained]
    u_true = true[unexplained]
    u_args = (u["mz"].to_numpy(), u["mass"].to_numpy(), 1 - offsets[unexplained] * 1e-6)
    label_slopes = slopes[u["adduct"].to_numpy()]
    windows_of = (enumeration, look)
    kinds = np.full(len(alternatives), ADDUCT)
    parameters = np.column_stack([alternatives, intercepts[alternatives], np.zeros(len(alternatives))])

    def explained_by(kinds_, parameters_):
        out = []
        for window in windows_of:
            c, w = _hypothesis_masses(kinds_, parameters_, *u_args, window[unexplained], slopes, label_slopes)
            out.append((np.abs(c - u_true[None, :]) <= w)
                       & ((kinds_[:, None] != ADDUCT) | (parameters_[:, 0:1] != u["adduct"].to_numpy()[None, :])))
        return out

    adduct_narrow, adduct_wide = explained_by(kinds, parameters)
    residual = ~adduct_wide.any(axis=0)
    shift_values = cal[unexplained][residual] - u_true[residual]
    bins = pd.DataFrame({"bin": np.round(shift_values, 2), "value": shift_values,
                         "source": u["source"].to_numpy()[residual]})
    clusters = bins.groupby("bin").agg(value=("value", "median"), molecules=("source", "nunique"))
    shifts = np.sort(clusters.loc[clusters["molecules"] >= MIN_SHIFT_MOLECULES, "value"].to_numpy())
    shift_kinds = np.full(len(shifts), SHIFT)
    shift_parameters = np.column_stack([np.zeros(len(shifts)), np.zeros(len(shifts)), shifts])
    shift_narrow, shift_wide = explained_by(shift_kinds, shift_parameters)
    all_kinds = np.concatenate([kinds, shift_kinds])
    all_parameters = np.concatenate([parameters, shift_parameters])
    labels = lib[["adduct", "family", "mode"]].reset_index(drop=True)
    codes, uniques = pd.MultiIndex.from_frame(labels).factorize()
    molecules = pd.Series(lib["source"].to_numpy()).groupby(codes).nunique()

    def events(ok):
        h, spectrum = np.nonzero(ok)
        frame = pd.DataFrame({"label": codes[unexplained][spectrum], "h": h,
                              "source": u["source"].to_numpy()[spectrum]}).drop_duplicates()
        return frame.groupby(["label", "h"]).size()

    hypotheses = {}
    if len(all_kinds) and len(unexplained):
        narrow = events(np.concatenate([adduct_narrow, shift_narrow]))
        wide = events(np.concatenate([adduct_wide, shift_wide]))
        candidates = wide.index[wide >= MIN_EVENTS]
        costs = _costs(candidates, codes, lib, offsets, windows_of, all_kinds, all_parameters, slopes,
                       library_formulas, neighbours)
        for code, hypothesis in candidates:
            narrow_cost, wide_cost, neighbour_cost = costs[code, hypothesis]
            narrow_events = narrow.get((code, hypothesis), 0)
            narrow_rate, wide_rate = narrow_events / molecules[code], wide[code, hypothesis] / molecules[code]
            use_narrow = narrow_events >= MIN_EVENTS and narrow_rate >= RATE_PER_FORMULA * narrow_cost
            if use_narrow:
                use_wide = wide_rate - narrow_rate >= RATE_PER_FORMULA * (wide_cost - narrow_cost)
            else:
                use_wide = wide_rate >= RATE_PER_FORMULA * wide_cost
            if use_narrow or use_wide:
                adduct, family, mode = uniques[code]
                hypotheses.setdefault((int(adduct), str(family), str(mode)), []).append(
                    (hypothesis, use_narrow and narrow_rate >= RATE_PER_FORMULA * (narrow_cost + neighbour_cost),
                     use_wide))
    hypotheses = {key: (all_kinds[np.array([h for h, _, _ in chosen])],
                        all_parameters[np.array([h for h, _, _ in chosen])],
                        np.array([with_neighbours for _, with_neighbours, _ in chosen]),
                        np.array([wide for _, _, wide in chosen]))
                  for key, chosen in hypotheses.items()}
    used_shifts = np.unique(np.concatenate([parameters_[kinds_ == SHIFT, 2] for kinds_, parameters_, _, _
                                            in hypotheses.values()] + [np.zeros(0)]))

    heavy_bounds, heavy_min_mass, halogen_bounds, combos, halogen_min_mass = _reach(
        counts, np.maximum(library["bounds"], fs.BOUND_FLOORS))
    return Policy(windows, hypotheses, library_formulas, neighbours, heavy_bounds, heavy_min_mass, used_shifts,
                  halogen_bounds, combos, halogen_min_mass)


def _neighbours(counts: np.ndarray, library_keys: np.ndarray) -> Formulas:
    """The formulas one of EDITS away from a library formula's counts, the library's own left out."""
    edited = (counts[:, None, :].astype(np.int64) + _edit_array()[None, :, :]).reshape(-1, counts.shape[1])
    edited = edited[(edited >= 0).all(axis=1) & (edited < (1 << ffm.KEY_BITS)).all(axis=1)]
    keys = edited @ ffm.KEY_WEIGHTS
    keep = ~np.isin(keys, library_keys)
    edited, keys = edited[keep], keys[keep]
    return Formulas.of(edited[np.unique(keys, return_index=True)[1]])


def _reach(counts: np.ndarray, bounds: np.ndarray) -> tuple:
    """The heavy and halogen tables' reach from library formulas' counts: the heavy bounds and lightest mass, then
    the halogen bounds, the halogen counts it holds and its lightest mass.

    A formula past `bounds` in N, O or S is heavy; the heavy table reaches
    the library's most of those, and of the rest the most a heavy formula
    holds. One past them in a halogen alone is halogenated; the halogen
    table reaches the most N, O, P and S a halogenated formula holds, and
    every count of F, Cl, Br and I past the bounds that one holds as many
    of in each.
    """
    counts = counts.astype(np.int64)
    heavy_columns, halogen_columns = list(HEAVY_COLUMNS), list(HALOGEN_COLUMNS)
    heavy = (counts[:, heavy_columns] > bounds[heavy_columns]).any(axis=1)
    heavy_bounds = bounds.copy()
    if heavy.any():
        heavy_bounds[heavy_columns] = np.maximum(bounds[heavy_columns], counts[:, heavy_columns].max(axis=0))
        for column in range(2, len(bounds)):
            if column not in HEAVY_COLUMNS:
                heavy_bounds[column] = counts[heavy, column].max()
    heavy_min_mass = float((counts[heavy] @ ffm.ELEMENT_MASSES).min()) if heavy.any() else np.inf
    halogenated = (counts[:, halogen_columns] > bounds[halogen_columns]).any(axis=1) & ~heavy
    halogen_bounds = bounds.copy()
    combos = np.zeros((0, 4), np.int64)
    if halogenated.any():
        region = counts[halogenated]
        halogen_bounds[2:] = region[:, 2:].max(axis=0)
        grid = np.indices(halogen_bounds[halogen_columns] + 1).reshape(4, -1).T
        dominated = (grid[:, None, :] <= region[None, :, halogen_columns]).all(axis=2).any(axis=1)
        combos = grid[dominated & (grid > bounds[halogen_columns]).any(axis=1)]
    halogen_min_mass = float((counts[halogenated] @ ffm.ELEMENT_MASSES).min()) if halogenated.any() else np.inf
    return heavy_bounds, heavy_min_mass, halogen_bounds, combos, halogen_min_mass


def policy_of(windows: dict, hypotheses: dict, counts: np.ndarray, bounds: np.ndarray) -> Policy:
    """A Policy of these windows and hypotheses whose library holds the formulas of `counts`."""
    library_formulas = Formulas.of(counts)
    heavy_bounds, heavy_min_mass, halogen_bounds, combos, halogen_min_mass = _reach(counts, bounds)
    return Policy(windows, hypotheses, library_formulas, _neighbours(counts, library_formulas.keys), heavy_bounds,
                  heavy_min_mass, np.zeros(0), halogen_bounds, combos, halogen_min_mass)


# ---- The heavy table ----

_HEAVY_TABLES = {}


def heavy_table(bounds: np.ndarray, heavy_bounds: np.ndarray) -> tuple[np.ndarray, ...]:
    """ffm._heteroatom_table's arrays for the heteroatom counts within heavy_bounds that pass `bounds` in N, O or S.

    The rows are those ffm._heteroatom_table(bounds) lacks, so formulas
    listed from the two tables never repeat.
    """
    key = (tuple(int(b) for b in bounds[2:]), tuple(int(b) for b in heavy_bounds[2:]))
    if key not in _HEAVY_TABLES:
        loops = ffm.HETEROATOM_LOOPS
        if max(key[1]) > np.iinfo(np.int8).max:
            raise ValueError(f"Heavy bounds {key[1]} exceed the table's 8-bit counts")
        grid = np.indices([int(heavy_bounds[column]) + 1 for column in loops], dtype=np.int8).reshape(len(loops), -1)
        counts = np.ascontiguousarray(grid[::-1].T)  # ELEMENTS order past C and H
        past = np.zeros(len(counts), bool)
        for column in HEAVY_COLUMNS:
            past |= counts[:, column - 2] > bounds[column]
        grid, counts = grid[:, past], counts[past]
        masses = np.zeros(grid.shape[1])
        for row, column in zip(grid, loops):
            masses = masses + row * ffm.ELEMENT_MASSES[column]
        parity = (counts[:, 0].astype(np.int64) + counts[:, 2] - counts[:, 4:].sum(axis=1)) % 2
        order = np.lexsort((masses, parity))
        _HEAVY_TABLES[key] = (counts[order], masses[order], order,
                              np.array([0, np.count_nonzero(parity == 0), len(order)]))
    return _HEAVY_TABLES[key]


_HALOGEN_TABLES = {}


def halogen_table(bounds: np.ndarray, halogen_bounds: np.ndarray, combos: np.ndarray) -> tuple[np.ndarray, ...]:
    """ffm._heteroatom_table's arrays for N, O, P and S within halogen_bounds joined to each of `combos` (F Cl Br I).

    Every combo passes `bounds` in some halogen, so none of these rows is in ffm._heteroatom_table(bounds).
    """
    key = (tuple(int(b) for b in halogen_bounds[2:6]), tuple(map(tuple, combos.tolist())))
    if key not in _HALOGEN_TABLES:
        if len(combos) and max(int(halogen_bounds[2:].max()), int(combos.max())) > np.iinfo(np.int8).max:
            raise ValueError("Halogen bounds exceed the table's 8-bit counts")
        box = np.indices([int(halogen_bounds[column]) + 1 for column in (2, 3, 4, 5)]).reshape(4, -1).T
        counts = np.concatenate([np.repeat(box, len(combos), axis=0), np.tile(combos, (len(box), 1))], axis=1)
        counts = counts.astype(np.int8)  # ELEMENTS order past C and H: N, O, P, S, F, Cl, Br, I
        masses = np.zeros(len(counts))
        for column in ffm.HETEROATOM_LOOPS:  # summed in _enumerate's order, as ffm._heteroatom_table sums them
            masses = masses + counts[:, column - 2] * ffm.ELEMENT_MASSES[column]
        parity = (counts[:, 0].astype(np.int64) + counts[:, 2] - counts[:, 4:].sum(axis=1)) % 2
        order = np.lexsort((masses, parity))
        _HALOGEN_TABLES[key] = (counts[order], masses[order], order,
                                np.array([0, np.count_nonzero(parity == 0), len(order)]))
    return _HALOGEN_TABLES[key]


# ---- Lists ----

def centers(masses: np.ndarray, offsets: np.ndarray, look: np.ndarray, enumeration: np.ndarray) -> dict:
    """A molecule's calibrated pooled mass and centers, with their lookup and enumeration windows, Da.

    The centers are fs._candidates' calibrated ones: the pooled mass, each
    spectrum's and the pooled mass off by each of fs.MISREADS. A spectrum's
    windows are its own, the pooled mass's the median of its spectra's,
    and none is narrower than CANDIDATE_PPM.
    """
    calibrated = masses * (1 - offsets * 1e-6)
    pooled = float(np.median(calibrated))
    points = np.concatenate([[pooled], calibrated, pooled + fs.MISREADS])
    ppm = points * CANDIDATE_PPM * 1e-6
    misread = np.full(len(fs.MISREADS), 1.0)

    def windows(own: np.ndarray) -> np.ndarray:
        middle = float(np.median(own))
        return np.maximum(ppm, np.concatenate([[middle], own, misread * middle]))

    return {"pooled": pooled, "raw_pooled": float(np.median(masses)), "centers": points, "ppm": ppm,
            "look": windows(look), "enumeration": windows(enumeration)}


def listing(masses: np.ndarray, offsets: np.ndarray, look: np.ndarray, enumeration: np.ndarray,
            hypothesis_centers: np.ndarray, hypothesis_windows: np.ndarray, hypothesis_neighbours: np.ndarray,
            bounds: np.ndarray, policy: Policy, true_counts: np.ndarray) -> dict:
    """A molecule's candidate formulas, the reference formula_scoring's kernel mirrors.

    Args:
        masses: Each spectrum's mass, Da, from its precursor m/z and adduct.
        offsets: Each spectrum's instrument offset, ppm.
        look: Each spectrum's lookup window, Da (row_windows).
        enumeration: Each spectrum's enumeration window, Da (row_windows).
        hypothesis_centers: Calibrated masses its spectra are also read at (row_hypotheses).
        hypothesis_windows: Their lookup windows, Da.
        hypothesis_neighbours: Whether neighbours are looked up at each.
        bounds: Most of each ffm.ELEMENTS golden formulas hold, the heavy table's past N, O and S aside.
        policy: The fold's Policy.
        true_counts: The true formula's counts of ffm.ELEMENTS.

    Returns:
        "counts" and "mass" of every listed formula, by mass; "true", the
        true formula's row or -1; "pooled", the calibrated pooled mass; and
        "ahead", how many lie closer to it than the true formula.
    """
    c = centers(masses, offsets, look, enumeration)
    raw = np.concatenate([[c["raw_pooled"]], masses, c["raw_pooled"] + fs.MISREADS])
    lows = np.concatenate([raw * (1 - CANDIDATE_PPM * 1e-6), c["centers"] - c["enumeration"]])
    highs = np.concatenate([raw * (1 + CANDIDATE_PPM * 1e-6), c["centers"] + c["enumeration"]])
    found = []
    order = np.argsort(lows, kind="stable")
    merged = []
    for low, high in zip(lows[order], highs[order]):
        if merged and low <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], high)
        else:
            merged.append([low, high])
    heavy = heavy_table(bounds, policy.heavy_bounds) if np.isfinite(policy.heavy_min_mass) else None
    halogens = (halogen_table(bounds, policy.halogen_bounds, policy.halogen_combos)
                if np.isfinite(policy.halogen_min_mass) else None)
    for low, high in merged:
        counts, golden = ffm._formulas(low, high, bounds)
        if low < ODD_MAX_MASS:
            golden = golden | np.array([row[0] == 0 or ffm._is_golden(row.astype(np.int64), EXTENDED_LOW,
                                                                        EXTENDED_HIGH) for row in counts], bool)
        found.append(counts[golden])
        if heavy is not None and high >= policy.heavy_min_mass and len(heavy[0]):
            counts, golden = ffm._enumerate_by_table(low, high, policy.heavy_bounds, ffm.ELEMENT_MASSES, *heavy,
                                                     ffm.RATIO_LOW, ffm.RATIO_HIGH, 0, True)
            found.append(counts[golden])
        if halogens is not None and high >= policy.halogen_min_mass and len(halogens[0]):
            counts, golden = ffm._enumerate_by_table(low, high, policy.halogen_bounds, ffm.ELEMENT_MASSES, *halogens,
                                                     HALOGEN_LOW, EXTENDED_HIGH, 0, True)
            found.append(counts[golden])
    enumerated = np.concatenate(found) if found else np.zeros((0, 10), np.int16)
    enumerated_masses = enumerated @ ffm.ELEMENT_MASSES
    near = (np.abs(enumerated_masses[:, None] - c["centers"][None, :]) <= c["enumeration"][None, :]).any(axis=1)
    enumerated = enumerated[near]
    parts = [enumerated.astype(np.int16),
             policy.library.counts[policy.library.near(c["centers"], c["look"])],
             policy.neighbours.counts[policy.neighbours.near(
                 c["centers"], c["look"] if NEIGHBOURS_WITHIN_LOOKUP else c["enumeration"])],
             policy.library.counts[policy.library.near(hypothesis_centers, hypothesis_windows)],
             policy.neighbours.counts[policy.neighbours.near(
                 hypothesis_centers[hypothesis_neighbours],
                 hypothesis_centers[hypothesis_neighbours] * CANDIDATE_PPM * 1e-6)]]
    every = np.concatenate(parts)
    keys = every.astype(np.int64) @ ffm.KEY_WEIGHTS
    every = every[np.unique(keys, return_index=True)[1]]
    mass = every @ ffm.ELEMENT_MASSES
    order = np.argsort(mass, kind="stable")
    every, mass = every[order], mass[order]
    true = np.flatnonzero((every == true_counts).all(axis=1))
    true = int(true[0]) if len(true) else -1
    pooled = c["pooled"]
    errors = np.abs(mass - pooled) / pooled * 1e6
    return {"counts": every, "mass": mass, "true": true, "pooled": pooled,
            "ahead": int((errors < errors[true]).sum()) if true >= 0 else 0}
