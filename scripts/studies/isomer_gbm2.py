#!/usr/bin/env python3
"""Offline A/B on the same window dumps and folds: the shipped ranker's sixteen features against the same plus each
member's fragment score (standardized within the formula, its rank and gap, whether RDKit read it), leaving one set
family out. Usage: scripts/studies/isomer_gbm2.py POOL_META RUN..."""
import sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
import lightgbm as lgb

pool_keys = set(pq.read_table(sys.argv[1], columns=["key"]).column(0).to_pandas().astype(str))
runs = sys.argv[2:]
rec = pd.concat([pd.read_parquet(f"{r}/molecules.parquet") for r in runs]).drop_duplicates(["split", "molecule"], keep="last")
rec["molecule"] = rec["molecule"].astype(str)
win = pd.concat([pq.read_table(f"{r}/candidates.parquet", filters=[("source", "=", "window")],
                               columns=["split", "molecule_id", "key", "place", "fused", "formula", "reranked", "sim0", "sim1", "fragment"]).to_pandas()
                 for r in runs], ignore_index=True)
win["molecule_id"] = win["molecule_id"].astype(str)
win["tier"] = [0.0 if key in pool_keys else 1.0 for key in win["key"].astype(str)]
answers = rec.set_index(["split", "molecule"])["inchikey14"]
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
    g = w[w["formula"] == w.loc[w["key"] == answer, "formula"].iat[0]]
    if len(g) < 2:
        continue
    tier = g["tier"].to_numpy(float)
    if "outside" in split:
        tier = np.where((g["key"] == answer).to_numpy(), 1.0, tier)
    both = g["sim0"].notna().to_numpy() & g["sim1"].notna().to_numpy()
    zi = np.where(both, zmissing(g["sim0"].to_numpy(float))[0], 0.0); zg = np.where(both, zmissing(g["sim1"].to_numpy(float))[0], 0.0)
    zf = z(g["fused"].to_numpy(float))
    x = np.column_stack([zf, zi, zg, -np.log(g["place"].to_numpy(float)), tier, tier * zf, tier * zi, tier * zg])
    n = len(x); rank = lambda v: (np.argsort(np.argsort(-v)) + 1) / n
    base = np.column_stack([x, rank(x[:, 0]), rank(x[:, 1]), rank(x[:, 2]), x[:, 0] - x[:, 0].max(), x[:, 1] - x[:, 1].max(),
                            x[:, 2] - x[:, 2].max(), np.full(n, np.log(n)), (x[:, 1] != 0).astype(float)])
    zfr, have = zmissing(g["fragment"].to_numpy(float))
    frag = np.column_stack([zfr, rank(zfr), zfr - zfr.max(), have.astype(float)])
    groups.append(dict(split=split, family=FAMILY[split], cls=CLASS[split], base=base, plus=np.column_stack([base, frag]),
                       y=(g["key"] == answer).to_numpy(), slots=np.sort(g["reranked"].dropna().to_numpy(float))))
counts = pd.Series([g["split"] for g in groups]).value_counts()
for g in groups:
    g["weight"] = SHARE[g["cls"]] / sum(counts[s] for s in counts.index if CLASS[s] == g["cls"])
print("groups", len(groups), flush=True)
params = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[1], num_leaves=7, min_data_in_leaf=40, learning_rate=0.05,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=13)
def fit(data, key):
    X = np.vstack([g[key] for g in data]); y = np.concatenate([g["y"].astype(int) for g in data])
    w = np.concatenate([np.full(len(g["y"]), g["weight"]) for g in data]) * len(data) / sum(g["weight"] for g in data)
    return lgb.train(params, lgb.Dataset(X, y, weight=w, group=[len(g["y"]) for g in data]), num_boost_round=200)
def read(scores, g):
    if not len(g["slots"]): return np.nan
    place = int(np.nonzero(g["y"][np.argsort(-scores, kind="stable")])[0][0])
    slot = g["slots"][place] if place < len(g["slots"]) else 99
    return 1.0 / slot if slot <= 25 else 0.0
total = {"base": [], "plus": []}
for held in ("dev", "devce", "fresh", "panel", "seen"):
    train = [g for g in groups if g["family"] != held]; test = [g for g in groups if g["family"] == held]
    models = {key: fit(train, key) for key in ("base", "plus")}
    for split in sorted({g["split"] for g in test}):
        part = [g for g in test if g["split"] == split]
        a = np.nanmean([read(models["base"].predict(g["base"]), g) for g in part]); b = np.nanmean([read(models["plus"].predict(g["plus"]), g) for g in part])
        total["base"].append((CLASS[split], len(part), a)); total["plus"].append((CLASS[split], len(part), b))
        print(f"held {held:6s} {split:9s} n {len(part):4d}  ranker {a:.4f}  with fragments {b:.4f} ({b - a:+.4f})", flush=True)
for key in ("base", "plus"):
    by = pd.DataFrame(total[key], columns=["cls", "n", "rr"]).groupby("cls").apply(lambda d: np.average(d["rr"], weights=d["n"]))
    print(key, "weighed as the test:", round(float(sum(SHARE[c] * by[c] for c in by.index)), 4))
