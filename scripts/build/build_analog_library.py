#!/usr/bin/env python3
"""Builds main.ANALOG_LIBRARY's files from train: every train spectrum's _vectors cut to its ANALOG_PEAKS largest bins.

Writes, row for row with data/raw/train.parquet: analog_indptr.npy, analog_indices.npy and analog_data.npy (the cut
spectra as CSR arrays), analog_positive.npy (polarity), analog_mass.npy (main._molecule_mass of the row's adduct and
precursor m/z, NaN where it has none), analog_key.npy (the InChIKey14's code) and analog_pool_row.npy (the first
pool row of that InChIKey14, -1 outside the pool), plus the Kaggle dataset's metadata. Train only: no test data.

Usage: python3 scripts/build/build_analog_library.py [OUT_DIR]  (from the repository root; OUT_DIR defaults to
data/external/casmi26-analog-library, where main finds it locally)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from casmi26 import pipeline as main  # noqa: E402

CHUNK = 200_000  # train rows cut at once


def row_masses(adducts: np.ndarray, precursors: np.ndarray) -> np.ndarray:
    """Each row's main._molecule_mass, which is linear in the precursor m/z for each adduct"""
    masses = np.full(len(adducts), np.nan)
    for adduct in np.unique(adducts):
        at = adducts == adduct
        low, high = main._molecule_mass(adduct, 100.0), main._molecule_mass(adduct, 200.0)
        if np.isfinite(low) and np.isfinite(high):
            masses[at] = low + (precursors[at] - 100.0) * (high - low) / 100.0
    return masses


def main_(out: Path) -> None:
    data_dir = REPO_ROOT / "data" / "raw"
    train = pd.read_parquet(data_dir / "train.parquet",
                            columns=["inchikey14", "ionization_mode", "precursor_mz", "adduct"])
    vectors = main._train_vectors(data_dir)
    parts = [main._topped(vectors(np.arange(start, min(start + CHUNK, len(train)))), main.ANALOG_PEAKS)
             for start in range(0, len(train), CHUNK)]
    matrix = sparse.vstack(parts).tocsr()
    keys = train["inchikey14"].astype(str).to_numpy()
    codes, uniques = pd.factorize(keys)
    meta = pd.read_parquet(main._dataset_dir(*main.FPNET_POOL) / "pool_meta.parquet", columns=["key"])
    first = {}
    for row, key in enumerate(meta["key"].to_numpy()):
        first.setdefault(key, row)
    pool_of_code = np.array([first.get(key, -1) for key in uniques], np.int32)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "analog_indptr.npy", matrix.indptr.astype(np.int64))
    np.save(out / "analog_indices.npy", matrix.indices.astype(np.int32))
    np.save(out / "analog_data.npy", matrix.data.astype(np.float32))
    np.save(out / "analog_positive.npy", (train["ionization_mode"].astype(str) == "positive").to_numpy())
    np.save(out / "analog_mass.npy", row_masses(train["adduct"].astype(str).to_numpy(),
                                                train["precursor_mz"].to_numpy(float)))
    np.save(out / "analog_key.npy", codes.astype(np.int32))
    np.save(out / "analog_pool_row.npy", pool_of_code[codes])
    (out / "dataset-metadata.json").write_text(json.dumps({
        "title": main.ANALOG_LIBRARY[1], "id": "/".join(main.ANALOG_LIBRARY),
        "licenses": [{"name": "CC0-1.0"}]}, indent=2))
    print(f"wrote {matrix.shape[0]:,} rows, {matrix.nnz:,} bins to {out}")


if __name__ == "__main__":
    main_(Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "data" / "external" / main.ANALOG_LIBRARY[1])
