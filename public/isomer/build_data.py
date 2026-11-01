"""Builds labelled isomer groups for the reranker: each molecule's spectra against its answer and same-formula decoys.

Sets: train (identity folds 0-3), fold4 (identity fold 4, held out), panel (Enveda's 250 timsTOF natural products,
their enveda-np-examples spectra; held out of every fold used for training). Decoys: pool structures of the answer's
formula, the 15 most Morgan-similar and 15 more at random (seed 13), as the pipeline's lists hold close isomers.

Usage: python3 build_data.py TRAIN_PARQUET POOL_META FOLDS_STRUCTURES REPLAY_LABELS OUT_PARQUET [N_TRAIN] [N_FOLD4]
"""
from __future__ import annotations

import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import features as F  # noqa: E402

RDLogger.DisableLog("rdApp.*")
SEED, SIMILAR, RANDOM = 13, 15, 15
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fingerprint(smiles):
    m = Chem.MolFromSmiles(smiles)
    return None if m is None else GEN.GetFingerprint(m)


def choose(task):
    key, smiles, formula, iso_keys, iso_smiles, spectra, seed = task
    rng = np.random.default_rng(seed)
    keep = [i for i, k in enumerate(iso_keys) if k != key]
    if len(keep) < 3:
        return None
    fa = fingerprint(smiles)
    if fa is None:
        return None
    if len(keep) > 400:
        keep = list(rng.choice(keep, 400, replace=False))
    fps = [fingerprint(iso_smiles[i]) for i in keep]
    ok = [(i, f) for i, f in zip(keep, fps) if f is not None]
    if len(ok) < 3:
        return None
    sims = np.array(DataStructs.BulkTanimotoSimilarity(fa, [f for _, f in ok]))
    order = np.argsort(-sims)
    similar = [ok[j][0] for j in order[:SIMILAR]]
    rest = [ok[j][0] for j in order[SIMILAR:]]
    extra = list(rng.choice(rest, min(RANDOM, len(rest)), replace=False)) if rest else []
    cands = [(key, smiles, 1)] + [(iso_keys[i], iso_smiles[i], 0) for i in similar + extra]
    cands = [cands[i] for i in rng.permutation(len(cands))]  # the answer's place in its group carries nothing
    q = F.Query(spectra)
    vals, rows = [], []
    for k, s, label in cands:
        v = q.explain(s)
        if v is None:
            continue
        vals.append(v)
        rows.append((k, s, label))
    if len(rows) < 3 or sum(r[2] for r in rows) != 1:
        return None
    g = F.group_features(np.array(vals))
    frame = pd.DataFrame(g, columns=F.GROUP_FEATURES)
    frame.insert(0, "label", [r[2] for r in rows])
    frame.insert(0, "candidate", [r[0] for r in rows])
    frame.insert(0, "molecule", key)
    return frame


def main():
    train_path, pool_path, folds_path, replay_path, out = sys.argv[1:6]
    n_train = int(sys.argv[6]) if len(sys.argv) > 6 else 6000
    n_fold4 = int(sys.argv[7]) if len(sys.argv) > 7 else 1000
    rng = np.random.default_rng(SEED)
    meta = pq.read_table(train_path, columns=["inchikey14", "normalized_smiles", "molecular_formula", "adduct",
                                              "ionization_mode", "instrument_type", "ingest_lib"]).to_pandas()
    meta["row"] = np.arange(len(meta))
    folds = pd.read_parquet(folds_path, columns=["inchikey14", "fold_identity"])
    fold_of = dict(zip(folds.inchikey14, folds.fold_identity))
    replay = set(pd.read_parquet(replay_path).true_key)
    panel = set(meta.loc[meta.ingest_lib == "enveda-np-examples", "inchikey14"])
    pool = pd.read_parquet(pool_path, columns=["key", "smiles", "formula"])
    by_formula = {f: (g.key.tolist(), g.smiles.tolist()) for f, g in pool.groupby("formula")}
    ident = meta.groupby("inchikey14", observed=True).agg(smiles=("normalized_smiles", "first"),
                                                          formula=("molecular_formula", "first"),
                                                          tims=("instrument_type", lambda s: (s == "timsTOF").any()),
                                                          libs=("ingest_lib", lambda s: ",".join(sorted(set(map(str, s))))))
    ident["fold"] = ident.index.map(lambda k: fold_of.get(k, -1))
    ident["n_iso"] = ident.formula.map(lambda f: len(by_formula.get(f, ([],))[0]))
    usable = ident[(ident.n_iso >= 4) & ~ident.index.isin(replay)]
    pan = usable[usable.index.isin(panel)]
    rest = usable[~usable.index.isin(panel)]
    tr = rest[rest.fold.isin([0, 1, 2, 3])]
    tims = tr[tr.tims]
    other = tr[~tr.tims]
    pick = list(rng.choice(tims.index, min(n_train // 2, len(tims)), replace=False)) + \
        list(rng.choice(other.index, min(n_train - n_train // 2, len(other)), replace=False))
    f4 = rest[rest.fold == 4]
    pick4 = list(rng.choice(f4.index, min(n_fold4, len(f4)), replace=False))
    sets = {**{k: "train" for k in pick}, **{k: "fold4" for k in pick4}, **{k: "panel" for k in pan.index}}
    print("molecules", pd.Series(sets).value_counts().to_dict(), flush=True)
    # spectra of the chosen identities: panel ones from enveda-np-examples only
    chosen = meta[meta.inchikey14.isin(list(sets))]
    chosen = chosen[(~chosen.inchikey14.isin(panel)) | (chosen.ingest_lib == "enveda-np-examples")]
    pos = chosen.adduct.isin(["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+"])
    chosen = chosen[pos]
    chosen = chosen.sample(frac=1.0, random_state=SEED).groupby("inchikey14", observed=True).head(F.SPECTRA)
    rows = np.sort(chosen.row.to_numpy())
    pf = pq.ParquetFile(train_path)
    peaks, start = {}, 0
    for gi in range(pf.num_row_groups):
        n = pf.metadata.row_group(gi).num_rows
        sel = rows[(rows >= start) & (rows < start + n)] - start
        if len(sel):
            t = pf.read_row_group(gi, columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"]).take(pa.array(sel))
            for r, mz, it, pm in zip(sel + start, t.column(0).to_pylist(), t.column(1).to_pylist(), t.column(2).to_pylist()):
                peaks[r] = (np.array(mz), np.array(it), pm)
        start += n
    tasks = []
    for key, g in chosen.groupby("inchikey14", observed=True):
        spectra = [(peaks[r][0], peaks[r][1], a, m, peaks[r][2]) for r, a, m in zip(g.row, g.adduct.astype(str), g.ionization_mode.astype(str))]
        info = ident.loc[key]
        iso = by_formula[info.formula]
        tasks.append((key, info.smiles, info.formula, iso[0], iso[1], spectra, int(rng.integers(1 << 30))))
    print("tasks", len(tasks), flush=True)
    with Pool(4) as p:
        frames = [f for f in p.imap_unordered(choose, tasks, chunksize=8) if f is not None]
    data = pd.concat(frames, ignore_index=True)
    data["set"] = data.molecule.map(sets)
    data.to_parquet(out)
    print("rows", len(data), "groups", data.molecule.nunique(), data.groupby("set").molecule.nunique().to_dict())


if __name__ == "__main__":
    main()
