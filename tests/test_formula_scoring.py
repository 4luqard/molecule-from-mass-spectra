#!/usr/bin/env python3
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import formula_from_mass as ffm
import formula_from_spectrum as fs
import formula_lists as fl
import formula_scoring as fsc
from main import ELECTRON_MASS, _formula_mass

LIBRARY_BOUNDS = np.array([152, 232, 15, 33, 1, 3, 6, 2, 1, 1])  # formula_from_mass's bounds, the 99.9% quantile
BOUNDS = np.maximum(LIBRARY_BOUNDS, fs.BOUND_FLOORS)  # formula_from_spectrum's candidate bounds
TOLERANCES = {("Orbitrap/FT", "positive"): (8.3, 0.73e-3), ("Orbitrap/FT", "negative"): (8.1, 1.34e-3)}
FAMILY = {family: column for column, family in enumerate(fs.HIGH_RESOLUTION)}
MOLECULE = "C20H25NO6"
SPECTRA = (  # adduct, mode and the formulas of fragment ions, as the molecule's spectra show them
    ("[M+H]+", "positive", ["C20H24NO5", "C18H20NO4", "C16H16NO3", "C12H12NO2", "C9H9O2", "C8H9O", "C7H7",
                            "C6H5O"]),
    ("[M+H]+", "positive", ["C20H24NO5", "C18H20NO4", "C16H16NO3", "C12H12NO2", "C9H9O2", "C7H7"]),
    ("[M-H]-", "negative", ["C20H22NO5", "C18H18NO4", "C11H10NO2", "C8H7O2"]),
    ("[2M+Na]+", "positive", ["C20H25NNaO6", "C20H23NNaO5", "C18H19NNaO4", "C9H9O2"]),
)
NOISE = (160.51233, 233.33109, 254.61871, 87.04412)  # m/z no part of the molecule's ions weighs
CHARGES = {"positive": 1, "negative": -1}


def _table():
    """_fold_lists of a policy that adds nothing: no library, windows or hypotheses."""
    return fsc._fold_lists(fl.policy_of({}, {}, np.zeros((0, len(ffm.ELEMENTS)), np.int64), BOUNDS), BOUNDS)


@pytest.fixture(scope="module")
def table():
    return _table()


@pytest.fixture(scope="module")
def molecule():
    return _molecule()


def _molecule():
    """The molecule's spectra as formula_from_spectrum reads them, and the arrays formula_scoring reads."""
    rng = np.random.default_rng(13)
    ions = fsc._reading_ions(pd.Index([adduct for adduct, _, _ in SPECTRA]))
    mzs, intensities, offsets = [], [], [0]
    for spectrum, (adduct, mode, formulas) in enumerate(SPECTRA):
        charge = CHARGES[mode]
        peaks = [(_formula_mass(formula) - charge * ELECTRON_MASS) * (1 + rng.normal(0, 2e-6)) for formula in formulas]
        peaks += list(NOISE[:spectrum + 1])
        values = rng.uniform(0.05, 1.0, len(peaks))
        isotope = np.array(peaks[:2]) + fs.ISOTOPE_SHIFTS[0]  # 13C peaks the choice of fragments leaves out
        mzs.append(np.concatenate([peaks, isotope]))
        intensities.append(np.concatenate([values, values[:2] * 0.3]))
        offsets.append(offsets[-1] + len(mzs[-1]))
    peaks = fs.Peaks(np.arange(len(SPECTRA)), np.concatenate(mzs), np.concatenate(intensities), np.array(offsets))
    group = pd.DataFrame({"row": np.arange(len(SPECTRA)), "family": "Orbitrap/FT",
                          "mode": [mode for _, mode, _ in SPECTRA], "adduct": [adduct for adduct, _, _ in SPECTRA],
                          "energy": "20–25 eV"})
    selected_mz = np.zeros((len(SPECTRA), fs.PEAKS_PER_SPECTRUM))
    selected_count = np.zeros(len(SPECTRA), np.int64)
    ppm = np.array([TOLERANCES[("Orbitrap/FT", mode)][0] for _, mode, _ in SPECTRA])
    floor = np.array([TOLERANCES[("Orbitrap/FT", mode)][1] for _, mode, _ in SPECTRA])
    fsc._select_rows(np.arange(len(SPECTRA)), peaks.mzs, peaks.intensities, peaks.offsets[:-1], peaks.offsets[1:],
                     ppm, floor, selected_mz, selected_count)
    arrays = {"selected_mz": selected_mz, "selected_count": selected_count, "ppm": ppm, "floor": floor,
              "charge": np.array([ions[adduct][2] for adduct, _, _ in SPECTRA]),
              "adduct": pd.factorize(group["adduct"])[0],
              "family": np.full(len(SPECTRA), FAMILY["Orbitrap/FT"]),
              "gained": np.array([ions[adduct][1] for adduct, _, _ in SPECTRA])}
    return {"group": group, "peaks": peaks, "ions": ions, "arrays": arrays}


def _key(formula):
    counts, _ = ffm._parse(pd.Index([formula]))
    return int(counts[0] @ ffm.KEY_WEIGHTS)


def _counts(formula):
    counts, _ = ffm._parse(pd.Index([formula]))
    return counts[0]


def _expected_list(masses, offset_ppm, formula):
    """formula_from_spectrum's list: its golden candidates near the calibrated masses, and the true formula's place."""
    group = pd.DataFrame({"mass": masses, "offset_group": np.zeros(len(masses), dtype=int)})
    library = {"bounds": LIBRARY_BOUNDS, "keys": np.array([_key(formula)]), "offsets": np.array([offset_ppm])}
    candidates = fs._candidates(group, library, _key(formula))
    members = candidates["golden"] & candidates["listed"]["_calibrated"]
    true = candidates["true"] if candidates["true"] >= 0 and members[candidates["true"]] else -1
    return candidates, members, true


def _fast_list(table, masses, offset_ppm, formula, capacity=400_000):
    out_counts, out_mass = np.zeros((capacity, 10), np.int16), np.zeros(capacity)
    none = np.zeros(len(masses))
    listed = fsc._list_molecule(masses, np.full(len(masses), offset_ppm), none, none, np.zeros(0), np.zeros(0),
                                np.zeros(0, np.bool_), BOUNDS, *table, _counts(formula).astype(np.int64), out_counts,
                                out_mass, np.empty(fsc.LOOKUP_ROOM, np.int64), np.empty(fsc.LOOKUP_ROOM, np.int64))
    return listed, out_counts[:min(listed[0], capacity)], out_mass[:min(listed[0], capacity)]


def _rows_by_mass(counts):
    return counts[np.lexsort(counts.T[::-1])]


@pytest.mark.parametrize("formula, errors_ppm, offset_ppm", [
    ("C6H12O6", [0.0], 0.0),  # glucose
    ("C10H8ClN3O2", [1.0, -2.0, 30.0], 1.5),  # the "Peak by Peak" molecule, one spectrum 30 ppm off
    (MOLECULE, [3.0, 3.5, -1.0], -2.0),
    ("C27H30O16", [2.0], 1.0),  # rutin, 610 Da
])
def test_lists_the_golden_formulas_formula_from_spectrum_lists(table, formula, errors_ppm, offset_ppm):
    """With a policy that adds nothing, the kernel lists the golden formulas near the calibrated masses, past
    formula_lists.ODD_MAX_MASS those alone, and places the true one alike"""
    masses = _formula_mass(formula) * (1 + np.array(errors_ppm) * 1e-6)
    candidates, members, true = _expected_list(masses, offset_ppm, formula)
    (listed, place, listed_true, ahead, pooled), counts, masses_listed = _fast_list(table, masses, offset_ppm, formula)
    keys = set((counts.astype(np.int64) @ ffm.KEY_WEIGHTS).tolist())
    assert keys >= set((candidates["counts"][members].astype(np.int64) @ ffm.KEY_WEIGHTS).tolist())
    if masses.min() > fl.ODD_MAX_MASS:
        assert listed == members.sum()
        np.testing.assert_array_equal(_rows_by_mass(counts), _rows_by_mass(candidates["counts"][members]))
        errors = np.abs(candidates["mass"] - pooled) / pooled * 1e6
        assert ahead == (members & (errors < errors[true])).sum()
    assert pooled == candidates["pooled"]["_calibrated"]
    assert listed_true == (true >= 0)
    assert (counts[place] == _counts(formula)).all()


@pytest.mark.parametrize("formula, error_ppm", [("C27H30O16", 4.0), ("C27H30O16", -9.0), ("C20H25NO6", 1.0)])
def test_stops_a_list_past_its_room_and_still_ranks_the_formula(table, formula, error_ppm):
    """A list longer than its buffer stops one past it; its formula's verdict and rank by mass come out as in full"""
    masses = np.array([_formula_mass(formula) * (1 + error_ppm * 1e-6)])
    (listed, _, listed_true, ahead, _), _, _ = _fast_list(table, masses, 0.0, formula)
    room = 40
    assert listed > room
    (short, place, short_true, short_ahead, _), counts, _ = _fast_list(table, masses, 0.0, formula, capacity=room)
    assert (short, place, short_true, short_ahead) == (room + 1, -1, listed_true, ahead)
    assert listed_true and ahead > 0


def test_chooses_the_fragment_peaks_formula_from_spectrum_chooses():
    """The most intense peaks that are no 13C, 37Cl or 81Br isotope peak, most intense first"""
    rng = np.random.default_rng(13)
    for _ in range(30):
        mzs = np.sort(rng.uniform(50, 500, 25))
        intensities = rng.uniform(0.01, 1.0, 25)
        shifted = rng.choice(25, 6, replace=False)
        mzs = np.concatenate([mzs, mzs[shifted] + fs.ISOTOPE_SHIFTS[rng.integers(0, 4, 6)] + rng.normal(0, 1e-3, 6)])
        intensities = np.concatenate([intensities, intensities[shifted] * rng.uniform(0.1, 3.0, 6)])
        expected = mzs[fs._fragment_peaks(mzs, intensities, *TOLERANCES[("Orbitrap/FT", "positive")])]
        out = np.zeros(fs.PEAKS_PER_SPECTRUM)
        count = fsc._fragment_peaks(mzs, intensities, *TOLERANCES[("Orbitrap/FT", "positive")], out)
        np.testing.assert_array_equal(out[:count], expected)


def _expected_items(molecule):
    items, molecules, gained = fs._items(molecule["group"], molecule["peaks"], TOLERANCES, molecule["ions"])
    return items, fs._representatives(items, np.ones(len(items["kind"]), dtype=bool)), molecules, gained


def _fast_items(molecule, genuine_table=np.zeros((3, 2, fs.PEAKS_PER_SPECTRUM))):
    arrays = molecule["arrays"]
    rows = np.arange(len(SPECTRA))
    ion, gained = fsc._ions_of(rows, arrays["gained"])
    items = fsc._items(rows, ion, arrays["selected_mz"], arrays["selected_count"], arrays["charge"], arrays["ppm"],
                       arrays["floor"], arrays["adduct"], arrays["family"], genuine_table)
    return dict(zip(("kind", "rank", "target", "tolerance", "ion", "family", "genuine"), items)), gained


def test_reads_the_items_formula_from_spectrum_reads(molecule):
    """Each cluster of fragments or gaps of one adduct is read once, by its best-ranked item"""
    items, reps, _, _ = _expected_items(molecule)
    fast, _ = _fast_items(molecule)
    reps = reps[items["rank"][reps] < fsc.PEAKS_READ]
    expected = np.column_stack([items["kind"][reps], items["rank"][reps], items["target"][reps],
                                items["tolerance"][reps]])
    found = np.column_stack([fast["kind"], fast["rank"], fast["target"], fast["tolerance"]])
    np.testing.assert_array_equal(expected[np.lexsort(expected.T[::-1])], found[np.lexsort(found.T[::-1])])
    assert (np.diff(fast["ion"]) >= 0).all()


def test_scores_every_candidate_as_formula_from_spectrum_does(table, molecule):
    """Explained items, decoy hits and summed scores match its per-candidate search, dimers read as monomers"""
    masses = np.array([_formula_mass(MOLECULE) * (1 + 2e-6)])
    candidates, members, _ = _expected_list(masses, 0.0, MOLECULE)
    counts = candidates["counts"][members]
    counts = counts[np.argsort(counts @ ffm.ELEMENT_MASSES, kind="stable")]
    items, reps, molecules, gained = _expected_items(molecule)
    fast, ion_gained = _fast_items(molecule)
    reps = reps[items["rank"][reps] < fsc.PEAKS_READ]
    order = np.lexsort((items["target"][reps], items["kind"][reps], items["rank"][reps]))
    by_ion = np.lexsort((fast["target"], fast["kind"], fast["rank"]))
    reps, fast = reps[order], {key: values[by_ion] for key, values in fast.items()}
    groups = np.argsort(fast["ion"], kind="stable")
    reps, fast = reps[groups], {key: values[groups] for key, values in fast.items()}
    read = {key: values[reps] for key, values in items.items()}
    genuine = np.random.default_rng(7).uniform(0.05, 0.9, len(reps))
    explained = np.zeros((len(counts), len(reps)), np.bool_)
    hits = np.zeros((len(counts), len(reps)), np.int8)
    scores, explained_count, read_count = fsc._score(counts, fast["ion"], ion_gained, fast["kind"], fast["rank"],
                                                     fast["target"], fast["tolerance"], genuine, explained, hits)
    errors, expected_hits = fs._item_errors(counts, read, np.ones_like(molecules), gained)
    unread = hits[0] < 0
    assert unread.sum() == 1 and read["target"][unread][0] == pytest.approx(NOISE[2] + ELECTRON_MASS)
    assert (fast["target"] > fsc.FRAGMENT_SIDE_MASS).sum() > 3  # some heavy fragments are read from their losses
    np.testing.assert_array_equal(explained[:, ~unread], (errors <= read["tolerance"])[:, ~unread])
    np.testing.assert_array_equal(hits[:, ~unread], expected_hits[:, ~unread])
    expected_scores = fs._scores(errors, expected_hits, read, genuine)
    np.testing.assert_allclose(scores[0], expected_scores[:, ~unread].sum(axis=1), rtol=0, atol=1e-9)
    np.testing.assert_allclose(scores[3], expected_scores[:, ~unread & (read["rank"] < 3)].sum(axis=1), rtol=0,
                               atol=1e-9)
    np.testing.assert_array_equal(explained_count, (errors <= read["tolerance"])[:, ~unread].sum(axis=1))
    assert read_count == (~unread).sum()


def test_ranks_candidates_as_formula_from_spectrum_ranks():
    """Kept candidates and the true formula's rank by tier, then mass error, as fs._tiers and fs._ranking give them"""
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = int(rng.integers(5, 200))
        scores = np.round(rng.normal(0, 10, (len(fsc.VARIANTS), n)), 1)
        explained_count = rng.integers(0, 30, n)
        errors = rng.uniform(0, 15, n)
        true = int(rng.integers(0, n))
        margins = np.sort(rng.uniform(0, 30, (len(fsc.VARIANTS), len(fsc.KEEP_SHARES))), axis=1)
        margins[:, :2] = [0.0, 0.2]  # narrow enough that a dropped candidate can rank between kept ones
        gap, kept = np.full(len(fsc.VARIANTS), np.nan), np.zeros((len(fsc.VARIANTS), len(fsc.KEEP_SHARES)), np.int64)
        kept_true, rank = np.zeros_like(kept, dtype=bool), np.zeros_like(kept)
        misses = np.zeros(3, np.int64)
        fsc._summarize(scores, explained_count, 30, errors, true, margins, gap, kept, kept_true, rank, misses)
        members = np.ones(n, dtype=bool)
        for v in range(len(fsc.VARIANTS)):
            assert gap[v] == scores[v].max() - scores[v, true]
            for j in range(len(fsc.KEEP_SHARES)):
                expected = fs._ranking(*fs._tiers(scores[v], margins[v, j], members), errors, members, true, "x")
                assert (kept[v, j], kept_true[v, j], rank[v, j]) == (expected["kept_x"], expected["kept_true_x"],
                                                                     expected["rank_x"])
        expected = fs._ranking(*fs._tiers(30 - explained_count, "misses", members), errors, members, true, "x")
        assert tuple(misses) == (expected["kept_x"], expected["kept_true_x"], expected["rank_x"])


def test_ranks_every_kept_candidate_ahead_of_every_dropped_one():
    """A dropped rival closer by mass still ranks after the kept formula, however close below the best it scores"""
    scores = np.tile([10.0, 9.7, 2.0], (len(fsc.VARIANTS), 1))  # the formula, a rival 0.3 below, a far one
    errors = np.array([5.0, 1.0, 0.5])
    margins = np.full((len(fsc.VARIANTS), len(fsc.KEEP_SHARES)), 0.2)
    gap, kept = np.full(len(fsc.VARIANTS), np.nan), np.zeros((len(fsc.VARIANTS), len(fsc.KEEP_SHARES)), np.int64)
    kept_true, rank, misses = np.zeros_like(kept, dtype=bool), np.zeros_like(kept), np.zeros(3, np.int64)
    fsc._summarize(scores, np.zeros(3, np.int64), 0, errors, 0, margins, gap, kept, kept_true, rank, misses)
    assert (kept == 1).all() and kept_true.all() and (rank == 1).all()


def test_scores_a_block_of_molecules_as_its_parts_do(table, molecule):
    """A molecule's block run lists, reads and ranks it as the kernels do one by one"""
    masses = np.full(len(SPECTRA), _formula_mass(MOLECULE) * (1 + 2e-6))
    arrays = molecule["arrays"]
    true_counts = _counts(MOLECULE).astype(np.int64)
    genuine_table = np.full((3, 2, fs.PEAKS_PER_SPECTRUM), 0.4)
    margins = np.full((len(fsc.VARIANTS), len(fsc.KEEP_SHARES)), 5.0)
    out = fsc._block_outputs(1)
    none = np.zeros(len(SPECTRA))
    fsc._score_block(np.array([0]), np.array([0]), np.array([len(SPECTRA)]), BOUNDS[None, :], np.array([True]),
                     true_counts[None, :], masses, np.zeros(len(SPECTRA)), np.ones(len(SPECTRA), dtype=bool),
                     arrays["charge"], arrays["ppm"], arrays["floor"], arrays["adduct"], arrays["family"],
                     arrays["gained"], none, none, np.zeros(len(SPECTRA) + 1, np.int64), np.zeros(0), np.zeros(0),
                     np.zeros(0, np.bool_), arrays["selected_mz"], arrays["selected_count"], table, genuine_table,
                     margins, *out.values())
    (listed, place, _, ahead, pooled), counts, listed_mass = _fast_list(table, masses, 0.0, MOLECULE)
    order = np.argsort(listed_mass, kind="stable")
    fast, ion_gained = _fast_items(molecule, genuine_table)
    scores, explained_count, read = fsc._score(counts[order], fast["ion"], ion_gained, fast["kind"], fast["rank"],
                                               fast["target"], fast["tolerance"], fast["genuine"],
                                               np.zeros((0, 0), np.bool_), np.zeros((0, 0), np.int8))
    true = int(np.flatnonzero(order == place)[0])
    errors = np.abs(listed_mass[order] - pooled) / pooled * 1e6
    expected = fsc._block_outputs(1)
    fsc._summarize(scores, explained_count, read, errors, true, margins, expected["gap"][0], expected["kept"][0],
                   expected["kept_true"][0], expected["rank"][0], expected["misses"][0])
    assert (out["n"][0], out["ahead"][0], out["reps_read"][0]) == (listed, ahead, read)
    for name in ("gap", "kept", "kept_true", "rank", "misses"):
        np.testing.assert_array_equal(out[name], expected[name])
    best = scores[0].max()
    tiers = np.where(scores[0] >= best - margins[0, fsc.MAIN_SHARE], 0.0, best - scores[0])
    first = np.lexsort((np.arange(len(errors)), errors, tiers))[:fsc.FIRST_FORMULAS]
    assert out["top_found"][0, :len(first)].all() and not out["top_found"][0, len(first):].any()
    np.testing.assert_array_equal(out["top"][0, :len(first)], counts[order][first])


def test_takes_an_unread_molecules_closest_formula_first(table, molecule):
    """A molecule none of whose spectra is read has the listed formula closest to its pooled mass first"""
    masses = np.full(len(SPECTRA), _formula_mass(MOLECULE) * (1 + 2e-6))
    arrays = molecule["arrays"]
    out = fsc._block_outputs(1)
    none = np.zeros(len(SPECTRA))
    fsc._score_block(np.array([0]), np.array([0]), np.array([len(SPECTRA)]), BOUNDS[None, :], np.array([True]),
                     np.zeros((1, 10), np.int64), masses, np.zeros(len(SPECTRA)), np.zeros(len(SPECTRA), dtype=bool),
                     arrays["charge"], arrays["ppm"], arrays["floor"], arrays["adduct"], arrays["family"],
                     arrays["gained"], none, none, np.zeros(len(SPECTRA) + 1, np.int64), np.zeros(0), np.zeros(0),
                     np.zeros(0, np.bool_), arrays["selected_mz"], arrays["selected_count"], table,
                     np.full((3, 2, fs.PEAKS_PER_SPECTRUM), 0.4), np.full((len(fsc.VARIANTS), len(fsc.KEEP_SHARES)), 5.0),
                     *out.values())
    (listed, _, _, _, pooled), counts, listed_mass = _fast_list(table, masses, 0.0, MOLECULE)
    first = np.argsort(np.abs(listed_mass[:listed] - pooled), kind="stable")[:fsc.FIRST_FORMULAS]
    assert not out["read"][0] and out["top_found"][0, :len(first)].all()
    np.testing.assert_array_equal(out["top"][0, :len(first)], counts[first])


def test_reads_a_dimer_as_its_monomer_ion():
    """[2M+Na]+ makes its fragments from [M+Na]+, the ion a dimer falls apart into, and charges it once"""
    molecules, gained, charge = fsc._reading_ions(pd.Index(["[2M+Na]+"]))["[2M+Na]+"]
    expected = np.zeros(len(fs.ION_ELEMENTS), np.int64)
    expected[fs.ION_COLUMN["Na"]] = 1
    assert (molecules, charge) == (1, 1) and (gained == expected).all()


def test_measures_calibration_errors_as_formula_from_spectrum_does(molecule):
    """Each calibration fragment's error from the nearest part of its own ion, to the float32 it is kept as"""
    group, peaks, ions = molecule["group"], molecule["peaks"], molecule["ions"]
    counts = np.tile(_counts(MOLECULE), (len(SPECTRA), 1))
    spectra = group.assign(formula=np.zeros(len(SPECTRA), dtype=int))
    expected = fs._calibration_errors(spectra, peaks, SimpleNamespace(formula_counts=counts[:1]), ions)
    found = fsc._calibration_errors(peaks, group["row"].to_numpy(), group["adduct"].to_numpy(), counts,
                                    group["family"].to_numpy(), group["mode"].to_numpy(), ions)
    pd.testing.assert_frame_equal(found.reset_index(drop=True), expected.reset_index(drop=True), check_dtype=False)
    assert np.isfinite(found["error_da"]).sum() > len(SPECTRA)


def test_reads_the_peaks_formula_from_spectrum_reads(tmp_path):
    """Peaks below the precursor less PRECURSOR_GAP and holding MIN_INTENSITY of the base, across row groups"""
    import pyarrow as pa
    import pyarrow.parquet as pq
    rng = np.random.default_rng(13)
    counts = rng.integers(1, 40, 60)
    mzs = [np.sort(rng.uniform(50, 600, k)) for k in counts]
    intensities = [rng.uniform(0, 1, k) ** 3 for k in counts]
    table = pa.table({"ms2_mzs": pa.array([m.tolist() for m in mzs], pa.list_(pa.float64())),
                      "ms2_normalized_intensities": pa.array([i.tolist() for i in intensities], pa.list_(pa.float64()))})
    pq.write_table(table, tmp_path / "train.parquet", row_group_size=25)
    precursor = rng.uniform(100, 650, len(counts))
    rows = np.sort(rng.choice(len(counts), 40, replace=False))
    expected = fs._peaks(tmp_path, rows, precursor)
    found = fsc._read_peaks(tmp_path, rows, precursor)
    for name in ("rows", "mzs", "intensities", "offsets"):
        np.testing.assert_array_equal(getattr(found, name), getattr(expected, name))


def test_keeps_read_peaks_by_their_rows_and_file(tmp_path, monkeypatch):
    """A second read of the same rows of the same file comes from the cache; other rows are read anew"""
    import pyarrow as pa
    import pyarrow.parquet as pq
    rng = np.random.default_rng(13)
    counts = rng.integers(1, 40, 60)
    table = pa.table({
        "ms2_mzs": pa.array([np.sort(rng.uniform(50, 600, k)).tolist() for k in counts], pa.list_(pa.float64())),
        "ms2_normalized_intensities": pa.array([rng.uniform(0, 1, k).tolist() for k in counts],
                                               pa.list_(pa.float64()))})
    pq.write_table(table, tmp_path / "train.parquet", row_group_size=25)
    precursor = rng.uniform(100, 650, len(counts))
    rows = np.sort(rng.choice(len(counts), 40, replace=False))
    cache = tmp_path / "cache"
    first = fsc._read_peaks(tmp_path, rows, precursor, cache=cache)
    decoded = []
    real = pq.ParquetFile.read_row_group
    monkeypatch.setattr(pq.ParquetFile, "read_row_group", lambda self, *a, **k: decoded.append(a) or real(self, *a, **k))
    again = fsc._read_peaks(tmp_path, rows, precursor, cache=cache)
    assert not decoded
    for name in ("rows", "mzs", "intensities", "offsets"):
        np.testing.assert_array_equal(getattr(again, name), getattr(first, name))
    fsc._read_peaks(tmp_path, rows[1:], precursor, cache=cache)
    assert decoded and len(list(cache.glob("*.pickle"))) == 2


def test_reads_a_top_cluster_bridged_by_a_weaker_peak_once():
    """Clusters span all ten peaks' items, then their best is read if in the top PEAKS_READ, as fs.VARIANTS' both_top5"""
    tolerances = {("Orbitrap/FT", "positive"): (8.0, 5e-4)}
    filler = 300.0 + np.arange(1, 10) * 7.3  # peaks far from the cluster, and from each other's gaps
    first = np.concatenate([[200.0], filler])  # 200.0000 strongest
    second = np.concatenate([[200.0028], filler[:5], [200.0014], filler[5:8]])  # 200.0028 second, 200.0014 eighth
    second[[0, 1]] = second[[1, 0]]
    intensities = np.linspace(1.0, 0.1, 10)
    peaks = fs.Peaks(np.arange(2), np.concatenate([first, second]), np.tile(intensities, 2), np.array([0, 10, 20]))
    group = pd.DataFrame({"row": np.arange(2), "family": "Orbitrap/FT", "mode": "positive", "adduct": "[M+H]+",
                          "energy": "20–25 eV"})
    ions = fsc._reading_ions(pd.Index(["[M+H]+"]))
    items, _, _ = fs._items(group, peaks, tolerances, ions)
    expected = fs._representatives(items, items["rank"] < fsc.PEAKS_READ)
    selected_mz, selected_count = np.zeros((2, fs.PEAKS_PER_SPECTRUM)), np.zeros(2, np.int64)
    fsc._select_rows(np.arange(2), peaks.mzs, peaks.intensities, peaks.offsets[:-1], peaks.offsets[1:],
                     np.full(2, 8.0), np.full(2, 5e-4), selected_mz, selected_count)
    ion, _ = fsc._ions_of(np.arange(2), np.tile(ions["[M+H]+"][1], (2, 1)))
    kind, rank, target, *_ = fsc._items(np.arange(2), ion, selected_mz, selected_count, np.ones(2, np.int64),
                                        np.full(2, 8.0), np.full(2, 5e-4), np.zeros(2, np.int64),
                                        np.full(2, FAMILY["Orbitrap/FT"]), np.zeros((3, 2, fs.PEAKS_PER_SPECTRUM)))
    near = np.abs(target - (200.0 + ELECTRON_MASS)) < 0.01
    assert near.sum() == 1 and rank[near][0] == 0
    found = np.sort(target)
    np.testing.assert_allclose(found, np.sort(items["target"][expected]), rtol=0, atol=0)


def warm_up():
    """Compiles the kernels these tests call, a minute of compiling (tests/conftest.py runs this before the first test):
    the tests that call each kernel first run here, untimed, on the module's own data"""
    table, molecule = _table(), _molecule()
    test_lists_the_golden_formulas_formula_from_spectrum_lists(table, "C6H12O6", [0.0], 0.0)
    test_chooses_the_fragment_peaks_formula_from_spectrum_chooses()
    test_scores_every_candidate_as_formula_from_spectrum_does(table, molecule)
    test_ranks_candidates_as_formula_from_spectrum_ranks()
    test_scores_a_block_of_molecules_as_its_parts_do(table, molecule)
    test_measures_calibration_errors_as_formula_from_spectrum_does(molecule)
