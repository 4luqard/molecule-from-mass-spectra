#!/usr/bin/env python3
"""What the development molecules look like against the test's kind: each one's nearest train relative (Morgan Tanimoto
to a train structure 1-200 Da off, itself left out), as scripts/validation/compare_test_like.py reads it, beside a draw of
COCONUT-only structures, the reference for natural products no library holds. Runs on Kaggle
(scripts/kaggle/job_on_kaggle.py); the table lands in /kaggle/working/job/dev_profile.parquet.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from casmi26 import pipeline as main  # noqa: E402

OUTPUT = Path("/kaggle/working/job")
SEED = 13
REFERENCE = 1500  # COCONUT-only structures drawn
SHIFT = (1.0, 200.0)


def fingerprints(smiles: list[str], generator) -> tuple[np.ndarray, np.ndarray]:
    """Packed Morgan fingerprints (as 32 words each) of the SMILES RDKit reads, and which those are"""
    packed, good = [], np.zeros(len(smiles), bool)
    for index, text in enumerate(smiles):
        molecule = Chem.MolFromSmiles(text)
        if molecule is not None:
            packed.append(np.packbits(generator.GetFingerprintAsNumPy(molecule)))
            good[index] = True
    return np.stack(packed).view(np.uint64).reshape(len(packed), -1), good


def coverage(meta: pd.DataFrame) -> None:
    """What each registered set reads of each molecule, as main._validate chooses it: its spectra, whether any is one the
    simulators cover, and its mass and documentation; dev_coverage.parquet."""
    data_dir = main._data_dir()
    columns = ["inchikey14", "adduct", "ionization_mode", "collision_energy_orig_units", "ingest_lib"]
    train = pd.read_parquet(data_dir / "train.parquet", columns=columns)
    sources = np.load(ROOT / "data" / "cache" / "train_sources" / "packed.npy")
    keys, adducts = train["inchikey14"].astype(str).to_numpy(), train["adduct"].astype(str).to_numpy()
    test_like = main._test_like(sources, train["ingest_lib"].astype(str).to_numpy())
    panel = set(keys[np.isin(sources, test_like)])
    units = train["collision_energy_orig_units"].astype(str).to_numpy()
    positive = train["ionization_mode"].astype(str).to_numpy() == "positive"
    covered = positive & np.isin(adducts, main.SIMULATED_ADDUCTS)
    sets = {name: spec for name, spec in main._registry()["sets"].items() if not spec.get("built_in") and not spec.get("file")}
    sets["panel"] = {"molecules": "@panel", "from": "@panel", "spectra": 1000}
    masses = meta.drop_duplicates("key").set_index("key")["mass"]
    prior = main._pubchem_dir()
    documentation = pd.Series(np.load(prior / "pool_lsid.npy").astype(float) + np.load(prior / "pool_lpmid.npy").astype(float),
                              index=meta["key"].astype(str).to_numpy()).groupby(level=0).max()
    rows = []
    for name, spec in sets.items():
        passed = test_like if spec.get("skip") == "@panel" else np.setdiff1d(sources, test_like) \
            if spec.get("from") == "@panel" else None
        chosen, only = main._set_sources(keys, sources, adducts, main._set_molecules(spec["molecules"], panel), passed,
                                         spec.get("spectra", 16),
                                         np.isin(units, main.KNOWN_ENERGY) if spec.get("energy_known") else None)
        frame = pd.DataFrame({"key": keys[only], "covered": covered[only]}).groupby("key")["covered"].agg(["size", "max"])
        for key, (spectra, any_covered) in frame.iterrows():
            rows.append((name, key, int(spectra), bool(any_covered), float(masses.get(key, np.nan)),
                         float(documentation.get(key, np.nan))))
    table = pd.DataFrame(rows, columns=["set", "key", "spectra", "covered", "mass", "documentation"])
    table.to_parquet(OUTPUT / "dev_coverage.parquet", index=False)
    print(table.groupby("set").agg(molecules=("key", "size"), covered=("covered", "mean"), mass=("mass", "median"),
                                   documentation=("documentation", "median")).round(3).to_string(), flush=True)


def main_() -> int:
    RDLogger.DisableLog("rdApp.*")
    started = time.time()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_parquet(main._dataset_dir(*main.FPNET_POOL) / "pool_meta.parquet",
                           columns=["key", "smiles", "mass", "src", "train_sid"])
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    train = meta[meta["train_sid"] >= 0].sort_values("mass", kind="stable")
    words, good = fingerprints(train["smiles"].astype(str).tolist(), generator)
    keys, masses = train["key"].astype(str).to_numpy()[good], train["mass"].to_numpy()[good]
    print(f"[{time.time() - started:.0f} s] {len(keys):,} train structures", flush=True)
    first = meta.drop_duplicates("key")
    registered = set()
    for spec in main._registry()["sets"].values():
        if spec.get("molecules", "@panel") != "@panel":
            registered |= set((ROOT / main.VERIFICATION_SETS / spec["molecules"]).read_text().split())
    development = first[first["key"].astype(str).isin(registered)]
    coconut = first[(first["src"] == 2) & first["mass"].between(150, 1200)].sample(REFERENCE, random_state=SEED)
    rows = []
    for group, frame in (("dev", development), ("coconut", coconut)):
        queries, kept = fingerprints(frame["smiles"].astype(str).tolist(), generator)
        for query, key, mass in zip(queries, frame["key"].astype(str).to_numpy()[kept], frame["mass"].to_numpy()[kept]):
            start, stop = np.searchsorted(masses, mass - SHIFT[1]), np.searchsorted(masses, mass + SHIFT[1], side="right")
            window = words[start:stop]
            shared = np.bitwise_count(window & query).sum(axis=1, dtype=np.int64)
            either = np.bitwise_count(window | query).sum(axis=1, dtype=np.int64)
            keep = (np.abs(masses[start:stop] - mass) >= SHIFT[0]) & (keys[start:stop] != key)
            rows.append((group, key, float(mass), float((shared[keep] / np.maximum(either[keep], 1)).max())
                         if keep.any() else 0.0))
    table = pd.DataFrame(rows, columns=["group", "key", "mass", "relative"])
    table.to_parquet(OUTPUT / "dev_profile.parquet", index=False)
    for group, frame in table.groupby("group"):
        relative = frame["relative"]
        print(group, len(frame), "median", round(relative.median(), 3), "shares < 0.5, 0.5-0.7, >= 0.7",
              round((relative < 0.5).mean(), 3), round(relative.between(0.5, 0.7, inclusive="left").mean(), 3),
              round((relative >= 0.7).mean(), 3), flush=True)
    coverage(meta)
    print(f"[{time.time() - started:.0f} s] done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main_())
