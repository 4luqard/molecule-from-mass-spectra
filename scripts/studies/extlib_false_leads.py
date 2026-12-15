#!/usr/bin/env python3
"""How often an external library would lead a timsTOF query's guesses wrongly (main.EXTERNAL_FIRST: a structure
only the external library holds leads when its best cosine reaches 0.9), on scripts/studies/curation_library.py's sets, whose
answers are train structures that neither external library below holds as its own (FragHub's novel references hold
no train structure at all): every lead there is a false one.

Libraries: turhantas/casmi26-extlib-fraghub (the candidate) and takumuhata/casmi26-extlib (main's, read flat on the
board as ext5), loaded by main._external_library and matched as main matches them (precursor of the adduct within
10 ppm or formula mass of any adduct, the best cosine over the molecule's spectra, main's _vectors).

Usage (a Kaggle job): python3 scripts/studies/extlib_false_leads.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import curation_library as cl  # noqa: E402

STARTED = time.time()
ROOT = Path(__file__).resolve().parents[2]
OUT = cl.OUT
LIBRARIES = {"fraghub": ("turhantas", "casmi26-extlib-fraghub"), "takumuhata": ("takumuhata", "casmi26-extlib")}


def log(message: str) -> None:
    print(f"[{time.time() - STARTED:7.1f} s] {message}", flush=True)


def main_() -> int:
    from casmi26 import pipeline as main
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pq.read_table(cl.TRAIN, columns=["inchikey14", "ingest_lib", "adduct", "precursor_mz", "molecular_formula",
                                            "ionization_mode"]).to_pandas()
    sets = cl.sets_of(meta)
    queries_rows = np.unique(np.concatenate([q for molecules in sets.values() for _, q, _ in molecules]))
    table = main._query_peaks(cl.TRAIN, queries_rows, ["ms2_mzs", "ms2_normalized_intensities"])
    queries = main._vectors(pa.Table.from_pandas(table, preserve_index=False))
    position = {row: index for index, row in enumerate(queries_rows)}
    train_keys = set(meta["inchikey14"].astype(str))  # main never lets an external structure train holds lead
    report = {}
    for name, dataset in LIBRARIES.items():
        main.EXTERNAL_LIBRARY = (dataset,)
        external = main._external_library().reset_index(drop=True)
        external["adduct"] = external["adduct"].astype("category")
        external["molecular_formula"] = external["molecular_formula"].astype("category")
        vectors = main._vectors(pa.Table.from_pandas(external[["ms2_mzs", "ms2_normalized_intensities"]],
                                                     preserve_index=False))
        matchers = [main._precursor_mz_matcher(external), main._molecule_mass_matcher(main._molecule_masses(external))]
        keys = external["inchikey14"].astype(str).to_numpy()
        log(f"{name}: {len(external):,} external spectra of {len(set(keys)):,} structures")
        report[name] = {"spectra": len(external), "structures": len(set(keys))}
        for set_name, molecules in sets.items():
            best, leads, own_held = [], 0, 0
            for key, query, _ in molecules:
                spectra = meta.loc[query, ["adduct", "precursor_mz"]].astype({"adduct": str})
                shortlist = main._shortlist(matchers, spectra)
                if not len(shortlist):
                    best.append(0.0)
                    continue
                own = keys[shortlist] == key
                own_held += bool(own.any())
                own |= np.array([k in train_keys for k in keys[shortlist]], dtype=bool)  # no lead from these
                scores = np.asarray((vectors[shortlist] @ queries[[position[row] for row in query]].T)
                                    .max(axis=1).todense()).ravel()
                others = scores[~own]
                top = float(others.max()) if len(others) else 0.0
                best.append(top)
                leads += top >= 0.9
            best = np.array(best)
            reading = {"molecules": len(molecules), "false_leads_at_0.9": int(leads),
                       "share": float(leads / max(len(molecules), 1)), "answer_held_by_library": int(own_held),
                       "best_other_cosine_quantiles": {str(q): float(np.quantile(best, q)) for q in (0.5, 0.9, 0.99)}}
            report[name][set_name] = reading
            log(f"{name} on {set_name}: false leads at 0.9 {leads} of {len(molecules)} ({reading['share']:.3f}); answer "
                f"held by the library for {own_held}; best other cosine quantiles {reading['best_other_cosine_quantiles']}")
        (OUT / "extlib_false_leads.json").write_text(json.dumps(report, indent=1))
    log(f"written {OUT / 'extlib_false_leads.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main_())
