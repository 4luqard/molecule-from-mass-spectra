#!/usr/bin/env python3
"""Mass-shortlist baseline for the Enveda CASMI 2026 competition (no ML).

Every test molecule is guessed as the first TOP_K distinct train molecules, in
train order, that were measured under one of its adducts at a precursor m/z
within MZ_TOLERANCE_PCT percent of its own. A molecule without such a train
molecule gets TOP_K random train molecules instead.

Runs unchanged locally (data in data/raw/) and as a Kaggle notebook, writing
submission.csv to the working directory.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.progress import track

SEED = 13
TOP_K = 25  # most guesses the competition accepts per molecule
MZ_TOLERANCE_PCT = 0.001  # percent of the precursor m/z, i.e. 10 ppm
CATEGORICAL_COLUMNS = ["normalized_smiles", "inchikey14", "adduct"]  # row lookups ~20x faster than on Arrow strings
TRAIN_COLUMNS = [*CATEGORICAL_COLUMNS, "precursor_mz"]
TEST_COLUMNS = ["molecule_id", "adduct", "precursor_mz"]
KAGGLE_INPUT = Path("/kaggle/input")
SUBMISSION_PATH = Path("submission.csv")  # working directory, /kaggle/working on Kaggle

console = Console(log_time_format="[%Y-%m-%d %H:%M:%S]", log_path=False)


# ---- Data ----

def _data_dir() -> Path:
    """Finds the directory holding train.parquet and test.parquet.

    Searches Kaggle's input mount first, then data/raw/ in the working
    directory and its parents, so the same code runs on Kaggle and locally.

    Raises:
        FileNotFoundError: If no directory holds both files.
    """
    candidates = [path.parent for path in KAGGLE_INPUT.rglob("test.parquet")]
    candidates += [base / "data" / "raw" for base in (Path.cwd(), *Path.cwd().parents)]
    for candidate in candidates:
        if (candidate / "train.parquet").is_file() and (candidate / "test.parquet").is_file():
            return candidate
    raise FileNotFoundError("No directory holds both train.parquet and test.parquet")


# ---- Shortlist ----

def _mz_index(train: pd.DataFrame) -> dict[str, pd.Series]:
    """Maps each adduct to its train precursor m/z, ascending and indexed by train row."""
    return {adduct: mz.sort_values() for adduct, mz in train.groupby("adduct", observed=True)["precursor_mz"]}


def _matching_rows(mz_index: dict[str, pd.Series], adduct: str, mz: float) -> np.ndarray:
    """Train rows measured under `adduct` within MZ_TOLERANCE_PCT percent of `mz`."""
    sorted_mz = mz_index.get(adduct, pd.Series(dtype=float))
    tolerance = mz * MZ_TOLERANCE_PCT / 100
    lo = sorted_mz.searchsorted(mz - tolerance, side="left")
    hi = sorted_mz.searchsorted(mz + tolerance, side="right")
    return sorted_mz.index.to_numpy()[lo:hi]


def _shortlist(train: pd.DataFrame, mz_index: dict[str, pd.Series], spectra: pd.DataFrame) -> list[str]:
    """Guesses a molecule from its mass, without any ranking.

    Args:
        train: Train spectra with TRAIN_COLUMNS, in file order.
        mz_index: _mz_index(train).
        spectra: The molecule's test spectra, with "adduct" and "precursor_mz".

    Returns:
        SMILES of the first TOP_K train molecules, in train order and one per
        InChIKey14, that match any of the spectra; empty if none does.
    """
    rows = np.unique(np.concatenate([
        _matching_rows(mz_index, adduct, mz) for adduct, mz in zip(spectra["adduct"], spectra["precursor_mz"])
    ]))
    return train.loc[rows].drop_duplicates("inchikey14").head(TOP_K)["normalized_smiles"].tolist()


def _random_molecules(molecules: pd.Series, rng: np.random.Generator) -> list[str]:
    """Draws TOP_K distinct SMILES from `molecules`, the train SMILES one per InChIKey14."""
    return molecules.sample(TOP_K, random_state=rng).tolist()


# ---- Submission ----

def _submission(guesses: dict[str, list[str]]) -> pd.DataFrame:
    """One row per molecule_id with its guesses joined by semicolons, best first."""
    return pd.DataFrame({"molecule_id": list(guesses), "smiles": [";".join(smiles) for smiles in guesses.values()]})


def main() -> None:
    """Writes SUBMISSION_PATH with every test molecule's guesses."""
    data_dir = _data_dir()
    console.log(f"Reading data from {data_dir}")
    train = pd.read_parquet(data_dir / "train.parquet", columns=TRAIN_COLUMNS, read_dictionary=CATEGORICAL_COLUMNS)
    test = pd.read_parquet(data_dir / "test.parquet", columns=TEST_COLUMNS)
    console.log(f"Read {len(train):,} train and {len(test):,} test spectra")

    mz_index = _mz_index(train)
    molecules = train.drop_duplicates("inchikey14")["normalized_smiles"]
    rng = np.random.default_rng(SEED)
    guesses, fallbacks = {}, 0
    by_molecule = test.groupby("molecule_id", sort=False)
    for molecule_id, spectra in track(by_molecule, description="Shortlisting", console=console):
        shortlist = _shortlist(train, mz_index, spectra)
        fallbacks += not shortlist
        guesses[molecule_id] = shortlist or _random_molecules(molecules, rng)
    console.log(f"Shortlisted {len(guesses):,} molecules, {fallbacks:,} of them by random fallback")

    _submission(guesses).to_csv(SUBMISSION_PATH, index=False)
    console.log(f"Wrote {SUBMISSION_PATH.resolve()}")


if __name__ == "__main__":
    main()
