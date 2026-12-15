#!/usr/bin/env python3
"""Pool molecules no network saw: public spectra (main.EXTERNAL_LIBRARY, takumuhata/casmi26-extlib, with its mass
check and conflict list) of structures the v2 pool holds by the metric's key and train does not, written as a
registered set's own spectra file (train.parquet's columns, main._with_external reads it).

The v2 pool is train and COCONUT, and train holds none of these structures (by InChIKey14 or the metric's key, the
identity the folds' structures carry), so they are the test's pool class by definition: molecules with no train
spectrum that the pool holds. No model trained on train saw them (v4b's networks, full1, Engine 2's FP models,
sanpier's model, the fold-safe FPNets), so a change resting on those models can be judged on them fairly
(docs/own-beams.md, 10 Nov 09:20, set xpool). The simulators trained on MassSpecGym, which may hold them: the summary
counts them, and the registered set leaves them out.

Kept: neutral single-component structures RDKit reads, in the pool by the metric's key or InChIKey14, in no train
structure's identity; spectra of a test adduct whose precursor lies within 10 ppm of the structure's mass.

Usage (on Kaggle): python3 scripts/kaggle/job_on_kaggle.py --dataset takumuhata/casmi26-extlib
                   --dataset turhantas/casmi26-external-conflicts --only '*.py' scripts/build/natural_pool.py
Writes job/natural_pool.parquet and job/natural_pool.json (what was kept, and why the rest was not).
"""
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from casmi26 import pipeline as main  # noqa: E402

OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output")
PPM = 10.0


def _keys(smiles: str) -> tuple:
    """A structure's InChIKey14 and the metric's key (its canonical tautomer's), None where RDKit cannot read it"""
    try:
        return main._inchikey14(smiles), main.canonical_key(smiles)
    except Exception:  # noqa: BLE001 - an unreadable structure is counted, not fatal
        return None, None


def main_() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    external = main._external_library()
    print(f"{len(external):,} external spectra of {external['normalized_smiles'].nunique():,} structures", flush=True)
    pool = pd.read_parquet(main._dataset_dir(*main.FPNET_POOL) / "pool_meta.parquet", columns=["key", "src"])
    row_of = {key: row for row, key in enumerate(pool["key"].astype(str))}
    prior = main._pubchem_dir()
    documentation = (np.load(prior / "pool_lsid.npy").astype(np.float32)
                     + np.load(prior / "pool_lpmid.npy").astype(np.float32))
    structures = pd.read_parquet(main._dataset_dir(*main.FPNET_FOLDS[:2]) / main.FPNET_FOLDS[2],
                                 columns=["inchikey14", "scorer_key"])
    trained = set(structures["inchikey14"].astype(str)) | set(structures["scorer_key"].astype(str))
    why, molecules = Counter(), {}
    from rdkit.Chem import Descriptors, rdMolDescriptors
    structures_read = external["normalized_smiles"].dropna().unique()
    listed = dict(zip(external["normalized_smiles"].astype(str), external["inchikey14"].astype(str)))  # the library's own
    near = [smiles for smiles in structures_read  # the metric's tautomer key is the slow part: only structures the pool
            if listed.get(smiles) in row_of and listed.get(smiles) not in trained]  # may hold and train may not, by the
    why["not in the pool, or in train, by the library's own key"] += len(structures_read) - len(near)  # library's key
    with Pool(os.cpu_count()) as workers:
        keys = dict(zip(near, workers.map(_keys, near, chunksize=16)))
    print(f"keyed {len(keys):,} of {len(structures_read):,} structures", flush=True)
    for smiles in near:
        molecule = main.Chem.MolFromSmiles(smiles)
        if molecule is None:
            why["unreadable"] += 1
            continue
        if "." in smiles or main.Chem.GetFormalCharge(molecule) != 0:
            why["charged or several components"] += 1
            continue
        plain, key = keys[smiles]
        if key is None:
            why["no metric key"] += 1
            continue
        if {plain, key} & trained:
            why["in train"] += 1
            continue
        row = row_of.get(key, row_of.get(plain))
        if row is None:
            why["not in the pool"] += 1
            continue
        molecules[smiles] = dict(key=key, plain=plain, mass=float(Descriptors.ExactMolWt(molecule)),
                                 formula=rdMolDescriptors.CalcMolFormula(molecule),
                                 inchikey=main.Chem.MolToInchiKey(molecule), pool_row=int(row),
                                 source=int(pool["src"].iat[row]), documentation=float(documentation[row]))
    rows = []
    for index, spectrum in external.iterrows():
        found = molecules.get(spectrum["normalized_smiles"])
        if found is None:
            continue
        adduct = str(spectrum["adduct"])
        error = (main._molecule_mass(adduct, float(spectrum["precursor_mz"])) - found["mass"]) / found["mass"] * 1e6
        if not abs(error) <= PPM:
            why["spectrum: precursor off its structure"] += 1
            continue
        rows.append({
            "ingest_lib": "extpool", "normalized_smiles": spectrum["normalized_smiles"], "inchikey": found["inchikey"],
            "inchikey14": found["key"], "molecular_formula": found["formula"],
            "ionization_mode": spectrum["ionization_mode"], "instrument_type": spectrum["instrument_type"],
            "adduct": adduct, "adduct_orig": adduct, "precursor_mz": float(spectrum["precursor_mz"]),
            "precursor_error_ppm": float(error), "ms2_mzs": list(spectrum["ms2_mzs"]),
            "ms2_normalized_intensities": list(spectrum["ms2_normalized_intensities"]),
            "num_peaks": int(len(spectrum["ms2_mzs"])), "base_peak_intensity": 1.0, "collision_energy_ev": [],
            "collision_energy_orig": "", "collision_energy_orig_units": "unknown",
            "spectrum_id": f"extpool-{int(spectrum['external_row'])}", "external_row": int(spectrum["external_row"]),
            "pool_source": found["source"], "documentation": found["documentation"]})
    table = pd.DataFrame(rows)
    table.to_parquet(OUT / "natural_pool.parquet", index=False)
    kept = table.drop_duplicates("inchikey14")
    summary = {
        "structures_read": int(external["normalized_smiles"].nunique()), "why_not": dict(why),
        "molecules": int(len(kept)), "spectra": int(len(table)),
        "pool_sources": kept["pool_source"].value_counts().to_dict(),
        "instruments": table["instrument_type"].value_counts().head(8).to_dict(),
        "by_adduct": table["adduct"].value_counts().to_dict(),
        "spectra_per_molecule": table.groupby("inchikey14").size().quantile([0.5, 0.9, 1.0]).tolist(),
        "ppm_quantiles": table["precursor_error_ppm"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(2).tolist(),
        "documentation_shares": np.histogram(kept["documentation"], [-1, 2.5, 4, 7, 99])[0].tolist(),
        "mass_quantiles": kept["molecular_formula"].map(main._formula_mass).quantile([0.1, 0.5, 0.9]).round(1).tolist(),
    }
    (OUT / "natural_pool.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main_())
