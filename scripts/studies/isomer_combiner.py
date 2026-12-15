#!/usr/bin/env python3
"""Offline: does a combination learned over a formula's members beat the fused order at putting the answer first?
Conditional logit (softmax within each answer's formula group) over the members' fused score and simulator scores,
standardized within the group, fit on every split but one and read on that one. Usage: scripts/studies/isomer_combiner.py RUN..."""
import sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.optimize import minimize

runs = sys.argv[1:]
rec = pd.concat([pd.read_parquet(f"{r}/molecules.parquet") for r in runs]).drop_duplicates(["split", "molecule"], keep="last")
rec["molecule"] = rec["molecule"].astype(str)
win = pd.concat([pq.read_table(f"{r}/candidates.parquet", filters=[("source", "=", "window")],
                               columns=["split", "molecule_id", "key", "place", "fused", "formula", "reranked", "sim0", "sim1"]).to_pandas() for r in runs])
win["molecule_id"] = win["molecule_id"].astype(str)
answers = rec.set_index(["split", "molecule"])["inchikey14"]
groups = []
for (split, mid), w in win.groupby(["split", "molecule_id"]):
    answer = answers.get((split, mid))
    if answer is None or answer not in set(w["key"]):
        continue
    formula = w.loc[w["key"] == answer, "formula"].iat[0]
    g = w[w["formula"] == formula]
    if len(g) < 2:
        continue
    z = lambda v: (v - v.mean()) / v.std() if v.std() > 0 else v * 0.0
    have = g["sim0"].notna() & g["sim1"].notna()
    x = np.column_stack([z(g["fused"].to_numpy(float)),
                         np.where(have, z(g["sim0"].fillna(g["sim0"].mean()).to_numpy(float)), 0.0),
                         np.where(have, z(g["sim1"].fillna(g["sim1"].mean()).to_numpy(float)), 0.0),
                         -np.log(g["place"].to_numpy(float))])
    groups.append((split, x, (g["key"] == answer).to_numpy(), g["reranked"].to_numpy(float)))
print("groups", len(groups), "by split", pd.Series([s for s, *_ in groups]).value_counts().to_dict())

def loss(w, data):
    total = 0.0
    for _, x, y, _ in data:
        s = x @ w; s = s - s.max()
        total -= s[y].sum() - np.log(np.exp(s).sum())
    return total / len(data) + 1e-3 * (w @ w)

def first(w, data):
    return np.mean([y[np.argmax(x @ w)] for _, x, y, _ in data])

splits = sorted({s for s, *_ in groups})
for held in splits:
    train = [g for g in groups if g[0] != held]; test = [g for g in groups if g[0] == held]
    w = minimize(loss, np.array([1.0, 0.0, 0.0, 0.0]), args=(train,), method="L-BFGS-B").x
    fused_first = np.mean([y[np.argmax(x[:, 0])] for _, x, y, _ in test])
    actual_first = np.mean([y[np.nanargmin(r)] if np.isfinite(r).any() else y[np.argmax(x[:, 0])] for _, x, y, r in test])
    print(f"{held:7s} n {len(test):4d} first within formula: fused {fused_first:.3f}, current re-rank {actual_first:.3f}, learned {first(w, test):.3f}   weights fused/ice/gl/place {np.round(w, 2)}")
