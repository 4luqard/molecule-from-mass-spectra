#!/usr/bin/env python3
"""PubChem-only molecules no network saw: public spectra (main.EXTERNAL_LIBRARY, takumuhata/casmi26-extlib, with its
mass check and conflict list) of structures neither train nor the v2 pool holds and PubChem does, written as a
registered set's own spectra file (train.parquet's columns, main._with_external reads it): set xout, xpool's twin for
the PubChem-only class (docs/own-beams.md, 11 Nov).

Kept: structures outside train and the pool by the library's own InChIKey14 and then by the metric's key, in PubChem
by key within 10 ppm of their formula's mass, neutral and single-component; spectra of a test adduct whose precursor
lies within 10 ppm of the structure's mass. Drawn by a hash of the key, at most MOLECULES, those PubChem flags as
natural products (its np bits: COCONUT, LOTUS, NPAtlas) first; the flag and the structure's documentation are kept as
columns. MassSpecGym's molecules (the simulators' training) are left out afterwards, as for xpool.

Usage (on Kaggle): python3 scripts/kaggle/job_on_kaggle.py --dataset takumuhata/casmi26-extlib
                   --dataset turhantas/casmi26-external-conflicts --only pipeline.py ... scripts/build/natural_outside.py
Writes job/natural_outside.parquet and job/natural_outside.json.
"""
import json
import os
import sys
import zlib
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from casmi26 import pipeline as main  # noqa: E402

OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output")
PPM = 10.0
DRAWN = 40_000  # candidate structures looked up in PubChem, in hash order
MOLECULES = 1_200  # molecules kept, natural products first


def _keys(smiles: str) -> tuple:
    """A structure's InChIKey14, the metric's key and its exact mass, Nones where RDKit cannot read it"""
    try:
        from rdkit.Chem import Descriptors
        molecule = main.Chem.MolFromSmiles(smiles)
        if molecule is None or "." in smiles or main.Chem.GetFormalCharge(molecule) != 0:
            return None, None, None
        return main._inchikey14(smiles), main.canonical_key(smiles), float(Descriptors.ExactMolWt(molecule))
    except Exception:  # noqa: BLE001 - an unreadable structure is counted, not fatal
        return None, None, None


def pubchem_hit(parts: list, mass: float, key: bytes) -> tuple:
    """(documentation, np bits) of the PubChem structure within PPM of `mass` whose InChIKey14 is `key`, or None"""
    for part in parts:
        lo = np.searchsorted(part["mass"], mass * (1 - PPM * 1e-6))
        hi = np.searchsorted(part["mass"], mass * (1 + PPM * 1e-6))
        if hi > lo:
            found = np.flatnonzero(part["ik14"][lo:hi] == key)
            if len(found):
                row = lo + int(found[0])
                return float(part["lsid"][row]) + float(part["lpmid"][row]), int(part["np"][row])
    return None


def main_() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    external = main._external_library()
    print(f"{len(external):,} external spectra of {external['normalized_smiles'].nunique():,} structures", flush=True)
    pool = set(pd.read_parquet(main._dataset_dir(*main.FPNET_POOL) / "pool_meta.parquet", columns=["key"])["key"]
               .astype(str))
    structures = pd.read_parquet(main._dataset_dir(*main.FPNET_FOLDS[:2]) / main.FPNET_FOLDS[2],
                                 columns=["inchikey14", "scorer_key"])
    trained = set(structures["inchikey14"].astype(str)) | set(structures["scorer_key"].astype(str))
    why = Counter()
    first = external.drop_duplicates("normalized_smiles")
    first = first[~first["inchikey14"].astype(str).isin(pool | trained)]
    why["in the pool or train by the library's key"] = int(external["normalized_smiles"].nunique() - len(first))
    first = first.assign(hash=first["inchikey14"].astype(str).map(lambda key: zlib.crc32(key.encode())))
    drawn = first.sort_values("hash").head(DRAWN)
    parts = main._pubchem_parts(main._pubchem_dir())
    for part in parts:  # one sequential read of each key array, in place of a network round trip per window
        part["ik14"] = np.asarray(part["ik14"])
    sample = parts[0]["ik14"][0] if parts and len(parts[0]["ik14"]) else ""
    as_bytes = parts[0]["ik14"].dtype.kind == "S" or isinstance(sample, bytes)
    print(f"PubChem keys read: {sum(len(part['ik14']) for part in parts):,} ({parts[0]['ik14'].dtype})", flush=True)
    found = []
    for row in drawn.itertuples(index=False):
        mass = main._formula_mass(str(row.molecular_formula))
        if not np.isfinite(mass):
            why["formula not weighable"] += 1
            continue
        key = str(row.inchikey14)
        hit = pubchem_hit(parts, mass, key.encode() if as_bytes else key)
        if hit is None:
            why["not in PubChem by the library's key (class 3, or a tautomer)"] += 1
            continue
        found.append((row.normalized_smiles, key, hit[0], hit[1]))
    print(f"{len(found):,} of {len(drawn):,} drawn structures in PubChem", flush=True)
    found.sort(key=lambda item: (item[3] == 0, zlib.crc32(item[1].encode())))  # natural products first, then by hash
    picked = found[:int(MOLECULES * 1.3)]  # a margin for those the metric's key moves into the pool or train
    with Pool(os.cpu_count()) as workers:
        keyed = workers.map(_keys, [smiles for smiles, *_ in picked], chunksize=8)
    molecules = {}
    for (smiles, listed, documentation, np_bits), (plain, key, exact) in zip(picked, keyed):
        if key is None:
            why["unreadable, charged or several components"] += 1
            continue
        if {plain, key} & (pool | trained):
            why["in the pool or train by the metric's key"] += 1
            continue
        if len(molecules) < MOLECULES:
            molecules[smiles] = dict(key=key, mass=exact, documentation=documentation, np=np_bits,
                                     inchikey=main.Chem.MolToInchiKey(main.Chem.MolFromSmiles(smiles)))
    rows = []
    for spectrum in external[external["normalized_smiles"].isin(molecules)].itertuples(index=False):
        molecule = molecules[spectrum.normalized_smiles]
        adduct = str(spectrum.adduct)
        error = (main._molecule_mass(adduct, float(spectrum.precursor_mz)) - molecule["mass"]) / molecule["mass"] * 1e6
        if not abs(error) <= PPM:
            why["spectrum: precursor off its structure"] += 1
            continue
        rows.append({
            "ingest_lib": "extout", "normalized_smiles": spectrum.normalized_smiles, "inchikey": molecule["inchikey"],
            "inchikey14": molecule["key"], "molecular_formula": spectrum.molecular_formula,
            "ionization_mode": spectrum.ionization_mode, "instrument_type": spectrum.instrument_type,
            "adduct": adduct, "adduct_orig": adduct, "precursor_mz": float(spectrum.precursor_mz),
            "precursor_error_ppm": float(error), "ms2_mzs": list(spectrum.ms2_mzs),
            "ms2_normalized_intensities": list(spectrum.ms2_normalized_intensities),
            "num_peaks": int(len(spectrum.ms2_mzs)), "base_peak_intensity": 1.0, "collision_energy_ev": [],
            "collision_energy_orig": "", "collision_energy_orig_units": "unknown",
            "spectrum_id": f"extout-{int(spectrum.external_row)}", "external_row": int(spectrum.external_row),
            "np_bits": molecule["np"], "documentation": molecule["documentation"]})
    table = pd.DataFrame(rows)
    table.to_parquet(OUT / "natural_outside.parquet", index=False)
    kept = table.drop_duplicates("inchikey14")
    summary = {
        "structures_read": int(external["normalized_smiles"].nunique()), "drawn": int(len(drawn)),
        "in_pubchem": len(found), "in_pubchem_natural": int(sum(item[3] > 0 for item in found)),
        "why_not": dict(why), "molecules": int(len(kept)), "natural_products": int((kept["np_bits"] > 0).sum()),
        "spectra": int(len(table)), "instruments": table["instrument_type"].value_counts().head(6).to_dict(),
        "by_adduct": table["adduct"].value_counts().to_dict(),
        "documentation_shares": np.histogram(kept["documentation"], [-1, 2.5, 4, 7, 99])[0].tolist(),
        "mass_quantiles": kept["molecular_formula"].map(main._formula_mass).quantile([0.1, 0.5, 0.9]).round(1).tolist(),
    }
    (OUT / "natural_outside.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main_())
