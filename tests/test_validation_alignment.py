#!/usr/bin/env python3
"""Validation's per-row arrays follow train's rows when registered sets append their own spectra: _with_external
extends train, sources, libraries and adducts, and _joined_column extends any other array read from train.parquet
(the collision-energy units a set read with energy_known filters by), which once crashed _validate on 2,542,554
against 2,539,608 rows."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from casmi26 import pipeline as main  # noqa: E402


def _frame(n, units=None):
    """A registered set's own file: test.parquet's columns, the answers' TRAIN_COLUMNS and ingest_lib"""
    data = {"normalized_smiles": ["CCO"] * n, "inchikey14": [f"SETKEY{i:08d}" for i in range(n)], "adduct": ["[M+H]+"] * n,
            "molecular_formula": ["C2H6O"] * n, "precursor_mz": [47.049] * n, "ionization_mode": ["positive"] * n,
            "collision_energy_ev": [20.0] * n, "ms2_mzs": [[29.039, 31.018]] * n,
            "ms2_normalized_intensities": [[1.0, 0.5]] * n, "ingest_lib": ["set"] * n}
    if units is not None:
        data["collision_energy_orig_units"] = [units] * n
    return pd.DataFrame(data)


def test_joined_column_follows_the_appended_rows_in_order():
    """Train's values first, then each file's own column in the frames' order, a file without it as missing"""
    joined = main._joined_column(np.array(["eV", "NCE", "None"], dtype=object), [_frame(2, "eV"), _frame(1)],
                                 "collision_energy_orig_units")
    assert joined.tolist() == ["eV", "NCE", "None", "eV", "eV", "None"]


def test_every_per_row_array_keeps_step_with_train_after_sets_join():
    """After sets join, train, sources, libraries, adducts and the units all hold train's rows and then the sets'"""
    train = pd.DataFrame({
        "normalized_smiles": pd.Categorical(["CCC", "CCCC"]), "inchikey14": pd.Categorical(["TRAINKEY000001", "TRAINKEY000002"]),
        "adduct": pd.Categorical(["[M+H]+", "[M+Na]+"]), "molecular_formula": pd.Categorical(["C3H8", "C4H10"]),
        "precursor_mz": [45.07, 81.07]})
    frames = [_frame(2, "eV"), _frame(1)]
    units = np.array(["eV", "None"], dtype=object)
    joined = main._with_external(train, np.arange(2), np.array(["gnps", "gnps"], dtype=object), lambda rows: None,
                                 np.array(["[M+H]+", "[M+Na]+"], dtype=object), frames)
    extended_train, sources, libraries, _, adducts, peaks = joined
    units = main._joined_column(units, frames, "collision_energy_orig_units")
    assert len(extended_train) == len(sources) == len(libraries) == len(adducts) == len(units) == 5
    assert units.tolist() == ["eV", "None", "eV", "eV", "None"]
    assert list(peaks.index) == [2, 3, 4]
