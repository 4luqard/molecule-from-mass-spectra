#!/usr/bin/env python3
"""External library spectra that copy a train spectrum under another structure, for main.EXTERNAL_CONFLICTS.

For each spectrum main._external_library reads (EXTERNAL_PPM's check on, the list itself off), the train spectra whose
structure's formula mass lies within 10 ppm of its own are compared by cosine (main._vectors, as library matching
compares them). A spectrum is listed when its best cosine with a train spectrum of another identity (FPNET_FOLDS'
identity group, which the metric's tautomer canonicalization reads as one structure) reaches COPY and beats its best
cosine with a train spectrum of its own: one of the two labels is wrong, or the two structures cannot be told apart by
their spectra, and either way leaving the copy out keeps the reading train alone gives. stardjyeah's extlib had such a
copy for 94 of its 154 natural PubChem-only molecules.

Usage (on Kaggle): python3 scripts/kaggle/job_on_kaggle.py --dataset takumuhata/casmi26-extlib scripts/build/external_conflicts.py
Writes job/external_conflicts.parquet (dataset, external_row, inchikey14, conflict, conflict_key, own) and a summary.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from casmi26 import pipeline as main  # noqa: E402

OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output")
LIBRARY = ("takumuhata", "casmi26-extlib")
COPY = 0.95
PPM = 10.0


def main_() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    data_dir = Path("data/raw") if (Path("data/raw") / "train.parquet").is_file() else main._data_dir()
    train = pd.read_parquet(data_dir / "train.parquet", columns=main.TRAIN_COLUMNS,
                            read_dictionary=main.CATEGORICAL_COLUMNS)
    main.EXTERNAL_LIBRARY, main.EXTERNAL_CONFLICTS = (LIBRARY,), None
    external = main._external_library().reset_index(drop=True)
    print(f"{len(external):,} external spectra", flush=True)
    structures = pd.read_parquet(main._dataset_dir(*main.FPNET_FOLDS[:2]) / main.FPNET_FOLDS[2],
                                 columns=["inchikey14", "scorer_key", "identity_group"])
    group = dict(zip(structures["inchikey14"].astype(str), structures["identity_group"]))
    group.update(zip(structures["scorer_key"].astype(str), structures["identity_group"]))
    train_keys = train["inchikey14"].astype(str).to_numpy()
    train_identity = np.array([group.get(key, -1) for key in train_keys], dtype=np.int64)
    masses, order = main._molecule_masses(train)  # sorted formula masses, and the train rows in that order
    row_vectors = main._train_vectors(data_dir)
    vectors = main._vectors(pa.Table.from_pandas(external[main.PEAK_COLUMNS], preserve_index=False))
    external_mass = external["molecular_formula"].map(main._formula_mass).to_numpy()
    external_identity = np.array([group.get(key, -2 - index) for index, key in
                                  enumerate(external["inchikey14"].astype(str))], dtype=np.int64)
    conflict = np.zeros(len(external), np.float32)
    own = np.zeros(len(external), np.float32)
    conflict_key = np.full(len(external), "", dtype=object)
    for formula, rows in external.groupby("molecular_formula", sort=False).indices.items():
        mass = external_mass[rows[0]]
        start = np.searchsorted(masses, mass * (1 - PPM * 1e-6), "left")
        stop = np.searchsorted(masses, mass * (1 + PPM * 1e-6), "right")
        if start == stop:
            continue
        candidates = np.sort(np.asarray(order[start:stop]))
        cosines = (vectors[rows] @ row_vectors(candidates).T).toarray()  # rows x candidates
        for position, row in enumerate(rows):
            same = train_identity[candidates] == external_identity[row]
            other = cosines[position][~same]
            if len(other):
                best = int(np.argmax(other))
                conflict[row] = other[best]
                conflict_key[row] = train_keys[candidates[~same][best]]
            if same.any():
                own[row] = cosines[position][same].max()
    listed = (conflict >= COPY) & (conflict > own)
    table = pd.DataFrame({"dataset": LIBRARY[1], "external_row": external["external_row"].to_numpy()[listed],
                          "inchikey14": external["inchikey14"].astype(str).to_numpy()[listed],
                          "conflict": conflict[listed], "conflict_key": conflict_key[listed], "own": own[listed]})
    table.to_parquet(OUT / "external_conflicts.parquet", index=False)
    summary = {"external_spectra": int(len(external)), "listed": int(listed.sum()),
               "listed_structures": int(table["inchikey14"].nunique()),
               "with_any_train_copy": int((np.maximum(conflict, own) >= COPY).sum()),
               "copies_of_their_own_structure": int(((own >= COPY) & (own >= conflict)).sum())}
    (OUT / "external_conflicts.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main_())
