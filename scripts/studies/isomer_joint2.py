#!/usr/bin/env python3
"""Offline, every class: a within-formula combiner fit over all the window dumps, groups weighed as the test's classes
(library 0.193, pool 0.404, PubChem only 0.257) with half of each class's weight on its poorly documented splits, f.z and
documentation apart from the fused score. Read leaving one set family out, per split, as reciprocal rank within the
formula's slots. Usage: scripts/studies/isomer_joint2.py POOL_META RUN..."""
import sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.optimize import minimize

pool_keys = set(pq.read_table(sys.argv[1], columns=["key"]).column(0).to_pandas().astype(str))
runs = sys.argv[2:]
rec = pd.concat([pd.read_parquet(f"{r}/molecules.parquet") for r in runs]).drop_duplicates(["split", "molecule"], keep="last")
rec["molecule"] = rec["molecule"].astype(str)
parts = []
for run in runs:  # one dump at a time, and of the pool's and the tier's rows only those of window members
    path = f"{run}/candidates.parquet"
    w = pq.read_table(path, filters=[("source", "=", "window")], columns=["split", "molecule_id", "key", "place", "fused", "formula",
                                                                          "reranked", "sim0", "sim1"]).to_pandas()
    w["molecule_id"] = w["molecule_id"].astype(str)
    wanted = set(zip(w["split"], w["molecule_id"], w["key"]))
    for source, columns, renames in (("pool", ["fz", "documentation"], {"fz": "fz_pool"}), ("pubchem_fp", ["fz", "cited"], {"fz": "fz_tier"})):
        t = pq.read_table(path, filters=[("source", "=", source)], columns=["split", "molecule_id", "key", *columns]).to_pandas()
        t["molecule_id"] = t["molecule_id"].astype(str)
        t = t[[row in wanted for row in zip(t["split"], t["molecule_id"], t["key"])]].drop_duplicates(["split", "molecule_id", "key"])
        w = w.merge(t.rename(columns=renames), on=["split", "molecule_id", "key"], how="left")
        del t
    parts.append(w)
win = pd.concat(parts, ignore_index=True)
win["fz_any"] = win["fz_pool"].fillna(win["fz_tier"])
win["doc_any"] = win["documentation"].fillna(win["cited"])
win["tier"] = [0.0 if key in pool_keys else 1.0 for key in win["key"].astype(str)]
answers = rec.set_index(["split", "molecule"])["inchikey14"]; finals = rec.set_index(["split", "molecule"])["reciprocal_rank"]
FAMILY = {"dnovel": "dev", "doutside": "dev", "drecord": "dev", "enovel": "devce", "eoutside": "devce",
          "fnovel": "fresh", "foutside": "fresh", "frecord": "fresh", "novel": "panel", "outside": "panel", "np": "panel",
          "lowdoc": "panel", "nplow": "panel", "pother": "panel", "srecord": "seen", "snovel": "seen", "lrecord": "seen"}
CLASS = {"dnovel": "pool", "enovel": "pool", "fnovel": "pool", "novel": "pool", "pother": "pool", "snovel": "pool", "lowdoc": "pool_low",
         "doutside": "pubchem", "eoutside": "pubchem", "foutside": "pubchem", "outside": "pubchem",
         "drecord": "library", "frecord": "library", "np": "library", "srecord": "library", "lrecord": "library_low", "nplow": "library_low"}
SHARE = {"pool": 0.404 / 2, "pool_low": 0.404 / 2, "pubchem": 0.257, "library": 0.193 / 2, "library_low": 0.193 / 2}
z = lambda v: (v - v.mean()) / v.std() if len(v) > 1 and v.std() > 0 else v * 0.0
def zmissing(v):
    have = np.isfinite(v)
    return np.where(have, z(np.where(have, v, np.nanmean(v) if have.any() else 0.0)), 0.0), have
groups = []
for (split, mid), w in win.groupby(["split", "molecule_id"]):
    answer = answers.get((split, mid))
    if answer is None or answer not in set(w["key"]) or split not in FAMILY:
        continue
    formula = w.loc[w["key"] == answer, "formula"].iat[0]
    g = w[w["formula"] == formula]
    if len(g) < 2:
        continue
    tier = g["tier"].to_numpy(float)
    if "outside" in split:
        tier = np.where((g["key"] == answer).to_numpy(), 1.0, tier)
    both = g["sim0"].notna().to_numpy() & g["sim1"].notna().to_numpy()
    zi = np.where(both, zmissing(g["sim0"].to_numpy(float))[0], 0.0)
    zg = np.where(both, zmissing(g["sim1"].to_numpy(float))[0], 0.0)
    zfz, _ = zmissing(g["fz_any"].to_numpy(float)); zdoc, _ = zmissing(g["doc_any"].to_numpy(float))
    zf = z(g["fused"].to_numpy(float))
    x = np.column_stack([zf, zi, zg, -np.log(g["place"].to_numpy(float)), tier, tier * zf, tier * zi, tier * zg])
    # f.z and documentation from the dumps are left out: an outside split's pool dump still holds its answer's row,
    # so they carry the split's construction, not the molecule (zfz, zdoc kept for reading only)
    groups.append(dict(split=split, family=FAMILY[split], cls=CLASS[split], x=x, y=(g["key"] == answer).to_numpy(),
                       reranked=g["reranked"].to_numpy(float), slots=np.sort(g["reranked"].dropna().to_numpy(float))))
counts = pd.Series([g["split"] for g in groups]).value_counts()
for g in groups:
    g["weight"] = SHARE[g["cls"]] / sum(counts[s] for s in counts.index if CLASS[s] == g["cls"])
print("groups", len(groups), counts.to_dict())
NAMES = "fused ice gl place tier tier*fused tier*ice tier*gl".split()
def loss(w, data):
    total = 0.0
    for g in data:
        s = g["x"] @ w; s = s - s.max()
        total -= g["weight"] * (s[g["y"]].sum() - np.log(np.exp(s).sum()))
    return total / sum(g["weight"] for g in data) + 1e-3 * (w @ w)
def read(scores, g):
    if not len(g["slots"]): return np.nan
    place = int(np.nonzero(g["y"][np.argsort(-scores, kind="stable")])[0][0])
    slot = g["slots"][place] if place < len(g["slots"]) else 99
    return 1.0 / slot if slot <= 25 else 0.0
current = lambda g: -np.where(np.isfinite(g["reranked"]), g["reranked"], 1e9)
w0 = np.zeros(len(NAMES)); w0[0] = 1.0; w0[1] = w0[2] = 1.0
rows = []
for held in ("dev", "devce", "fresh", "panel", "seen"):
    train = [g for g in groups if g["family"] != held]; test = [g for g in groups if g["family"] == held]
    w = minimize(loss, w0, args=(train,), method="L-BFGS-B").x
    for split in sorted({g["split"] for g in test}):
        part = [g for g in test if g["split"] == split]
        now = np.nanmean([read(current(g), g) for g in part]); new = np.nanmean([read(g["x"] @ w, g) for g in part])
        rows.append((split, held, len(part), now, new))
        print(f"held {held:6s} {split:9s} n {len(part):4d}  RR within slots {now:.4f} -> {new:.4f} ({new - now:+.4f})", flush=True)
    print("        weights", dict(zip(NAMES, np.round(w, 2))), flush=True)
w_all = minimize(loss, w0, args=(groups,), method="L-BFGS-B").x
print("fit on every family:", tuple(round(float(v), 4) for v in w_all))
