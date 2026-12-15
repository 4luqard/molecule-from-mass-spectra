#!/usr/bin/env python3
"""Builds an external spectral library for main.EXTERNAL_LIBRARY from the FragHub novel references
(arsen123/casmi26-fraghub-novel-refs: FragHub's March 2026 release less every structure train holds), in the format
main._external_library reads (ext_meta.parquet, ext_mz.npy, ext_in.npy, one zero-padded row per spectrum).

Kept: every source but MetaboAnalyst's (290,074 spectra of 198,484 structures, median 6 peaks and lipid-heavy: not
experimental-scale), that is GNPS's spectra of structures train lacks (91,843; likely its propagated and multiplexed
synthesis annotations, which the data page names and train left out for their inferred labels), MoNA's, MassBank's and
the newer MSnLib batches. Each structure is its largest fragment, neutral formula and InChIKey14 from RDKit; each
spectrum's adduct is the test adduct of its ionization mode whose ion lies within EXTERNAL_PPM of its precursor
(main's _molecule_mass and _formula_mass), else it is dropped; a spectrum keeps its 128 most intense peaks and needs 5
(the data page's minimum peak count). Conflicts are dropped as scripts/build/external_conflicts.py defines them: a spectrum
whose cosine to a train spectrum of its adduct and precursor (10 ppm) is 0.95 or more under another identity (none of
these structures has a train spectrum of its own).

Usage (a Kaggle job): python3 scripts/build/build_extlib_fraghub.py
"""
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

STARTED = time.time()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = (Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else ROOT / "build" / "job-output") / "extlib"
PEAKS = 128
LEAST = 5
PPM = 20.0
COPY = 0.95
EXCLUDED_SOURCES = ("Metaboanalyst_POS.csv", "Metaboanalyst_NEG.csv")
POSITIVE = ("[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+")
NEGATIVE = ("[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-")


def log(message: str) -> None:
    print(f"[{time.time() - STARTED:7.1f} s] {message}", flush=True)


def structure(smiles: str):
    """(SMILES, InChIKey14, formula) of a SMILES' largest fragment, neutral; None if RDKit cannot read it"""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    molecule = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if molecule is None:
        return None
    try:
        molecule = rdMolStandardize.LargestFragmentChooser().choose(molecule)
        molecule = rdMolStandardize.Uncharger().uncharge(molecule)
        key = Chem.MolToInchiKey(molecule)
    except Exception:
        return None
    if not key:
        return None
    return Chem.MolToSmiles(molecule), key[:14], rdMolDescriptors.CalcMolFormula(molecule)


def main_() -> int:
    from casmi26 import pipeline as main
    OUT.mkdir(parents=True, exist_ok=True)
    source = Path(sorted(glob.glob("/kaggle/input/**/peaks.npz", recursive=True))[0]).parent
    meta = pd.read_parquet(source / "meta.parquet")
    peaks = np.load(source / "peaks.npz")
    flat_mz, flat_it, offsets = peaks["flat_mz"], peaks["flat_it"], peaks["offsets"]
    log(f"{len(meta):,} FragHub novel spectra of {meta['inchikey14'].nunique():,} structures")
    report = {"read": len(meta)}
    keep = ~meta["source"].isin(EXCLUDED_SOURCES).to_numpy()
    report["kept_by_source"] = int(keep.sum())
    rows = np.flatnonzero(keep)
    unique = pd.unique(meta["smiles"].to_numpy()[rows])
    parsed = {smiles: structure(smiles) for smiles in unique}
    log(f"{len(rows):,} spectra kept by source; {len(unique):,} SMILES, {sum(v is None for v in parsed.values())} unread")
    records = []
    train_keys = set(pq.read_table(ROOT / "data" / "raw" / "train.parquet", columns=["inchikey14"]).column(0).to_pylist())
    for row in rows:
        found = parsed.get(meta["smiles"].iat[row])
        if found is None:
            continue
        smiles, key, formula = found
        if key in train_keys or not formula.isalnum():
            continue
        a, b = offsets[row], offsets[row + 1]
        mz, it = flat_mz[a:b].astype(np.float64), flat_it[a:b].astype(np.float64)
        held = (mz > 0) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
        mz, it = mz[held], it[held]
        if len(mz) < LEAST:
            continue
        precursor = float(meta["precursor_mz"].iat[row])
        mode = str(meta["ionmode"].iat[row])
        try:
            mass = main._formula_mass(formula)
        except Exception:
            continue
        best = None
        for adduct in (POSITIVE if mode == "positive" else NEGATIVE):
            try:
                ppm = abs(main._molecule_mass(adduct, precursor) - mass) / mass * 1e6
            except Exception:
                continue
            if ppm <= PPM and (best is None or ppm < best[1]):
                best = (adduct, ppm)
        if best is None:
            continue
        top = np.argsort(-it, kind="stable")[:PEAKS]
        top = top[np.argsort(mz[top], kind="stable")]
        records.append((row, smiles, key, formula, best[0], precursor, mode, str(meta["source"].iat[row]),
                        mz[top], it[top] / it[top].max()))
    log(f"{len(records):,} spectra with a test adduct within {PPM} ppm, at least {LEAST} peaks, outside train")
    report["explained"] = len(records)

    # conflicts: a cosine of COPY or more to a train spectrum of the adduct within 10 ppm, under another identity
    train = pq.read_table(ROOT / "data" / "raw" / "train.parquet",
                          columns=["inchikey14", "adduct", "precursor_mz"]).to_pandas()
    train["adduct"] = train["adduct"].astype("category")
    matcher = main._precursor_mz_matcher(train)
    shortlists = [matcher(adduct, precursor) for _, _, _, _, adduct, precursor, *_ in records]
    union = np.unique(np.concatenate([s for s in shortlists if len(s)] or [np.zeros(0, np.int64)]))
    log(f"conflict check: {len(union):,} train spectra shortlisted")
    vectors = main._streamed_vectors(ROOT / "data" / "raw", union) if len(union) else None
    external = main._vectors(pa.table({"ms2_mzs": [r[8].tolist() for r in records],
                                       "ms2_normalized_intensities": [r[9].tolist() for r in records]}))
    train_keys_rows = train["inchikey14"].astype(str).to_numpy()
    conflicted = np.zeros(len(records), dtype=bool)
    for index, shortlist in enumerate(shortlists):
        if not len(shortlist):
            continue
        cosines = np.asarray((vectors[np.searchsorted(union, shortlist)] @ external[index].T).todense()).ravel()
        copies = shortlist[cosines >= COPY]
        if len(copies) and (train_keys_rows[copies] != records[index][2]).any():
            conflicted[index] = True
    log(f"{int(conflicted.sum()):,} conflicts dropped")
    report["conflicts"] = int(conflicted.sum())
    kept = [record for record, out in zip(records, conflicted) if not out]
    frame = pd.DataFrame({
        "inchikey14": [r[2] for r in kept], "normalized_smiles": [r[1] for r in kept], "formula": [r[3] for r in kept],
        "adduct": [r[4] for r in kept], "precursor_mz": [r[5] for r in kept], "ionization_mode": [r[6] for r in kept],
        "instrument_type": "", "source": [r[7] for r in kept], "fraghub_row": [int(r[0]) for r in kept]})
    mz = np.zeros((len(kept), PEAKS), dtype=np.float32)
    it = np.zeros((len(kept), PEAKS), dtype=np.float32)
    for index, record in enumerate(kept):
        mz[index, :len(record[8])], it[index, :len(record[9])] = record[8], record[9]
    frame.to_parquet(OUT / "ext_meta.parquet", index=False)
    np.save(OUT / "ext_mz.npy", mz)
    np.save(OUT / "ext_in.npy", it)
    report |= {"spectra": len(kept), "structures": int(frame["inchikey14"].nunique()),
               "by_source": frame["source"].value_counts().to_dict(), "by_adduct": frame["adduct"].value_counts().to_dict(),
               "structures_by_source": frame.groupby("source")["inchikey14"].nunique().to_dict()}
    (OUT / "build_report.json").write_text(json.dumps(report, indent=1))
    log(f"written {len(kept):,} spectra of {report['structures']:,} structures to {OUT}: {json.dumps(report['by_source'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main_())
