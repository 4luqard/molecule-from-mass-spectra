#!/usr/bin/env python3
"""Offline: one within-formula combiner for both classes, a member's source (in the pool or the PubChem tier alone)
beside its fused and simulator scores. Conditional logit over the answer's formula group, groups weighed by the test's
class shares, fit on three set families and read on the fourth; MRR read by moving the members within the formula's
own slots of the final list. Usage: scripts/studies/isomer_joint.py POOL_META RUN..."""
import sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.optimize import minimize

pool_keys = set(pq.read_table(sys.argv[1], columns=["key"]).column(0).to_pandas().astype(str))
runs = sys.argv[2:]
rec = pd.concat([pd.read_parquet(f"{r}/molecules.parquet") for r in runs]).drop_duplicates(["split", "molecule"], keep="last")
rec["molecule"] = rec["molecule"].astype(str)
win = pd.concat([pq.read_table(f"{r}/candidates.parquet", filters=[("source", "=", "window")],
                               columns=["split", "molecule_id", "key", "place", "fused", "formula", "reranked", "sim0", "sim1"]).to_pandas() for r in runs])
win["molecule_id"] = win["molecule_id"].astype(str)
win["tier"] = (~win["key"].isin(pool_keys)).astype(float)  # once: a set of 710,701 keys per group is slow
answers = rec.set_index(["split", "molecule"])["inchikey14"]
finals = rec.set_index(["split", "molecule"])["reciprocal_rank"]
FAMILY = {"dnovel": "dev", "doutside": "dev", "enovel": "devce", "eoutside": "devce", "fnovel": "fresh", "foutside": "fresh",
          "novel": "timsTOF", "outside": "timsTOF"}
SHARE = {"novel": 0.404, "outside": 0.257}
z = lambda v: (v - v.mean()) / v.std() if len(v) > 1 and v.std() > 0 else v * 0.0
groups = []
for (split, mid), w in win.groupby(["split", "molecule_id"]):
    answer = answers.get((split, mid))
    if answer is None or answer not in set(w["key"]) or split not in FAMILY:
        continue
    formula = w.loc[w["key"] == answer, "formula"].iat[0]
    g = w[w["formula"] == formula]
    if len(g) < 2:
        continue
    have = g["sim0"].notna().to_numpy() & g["sim1"].notna().to_numpy()
    tier = g["tier"].to_numpy(float)
    if "outside" in split:  # as _tier_guesses reads it: an outside split's answer is no pool structure
        tier = np.where((g["key"] == answer).to_numpy(), 1.0, tier)
    zf = z(g["fused"].to_numpy(float))
    zi = np.where(have, z(g["sim0"].fillna(g["sim0"].mean()).to_numpy(float)), 0.0)
    zg = np.where(have, z(g["sim1"].fillna(g["sim1"].mean()).to_numpy(float)), 0.0)
    lp = -np.log(g["place"].to_numpy(float))
    x = np.column_stack([zf, zi, zg, lp, tier, tier * zf, tier * zi, tier * zg])
    slots = np.sort(g["reranked"].dropna().to_numpy(float))
    kind = "outside" if "outside" in split else "novel"
    groups.append(dict(split=split, family=FAMILY[split], kind=kind, x=x, y=(g["key"] == answer).to_numpy(),
                       reranked=g["reranked"].to_numpy(float), slots=slots, final=finals[(split, mid)], weight=SHARE[kind]))
print("groups", len(groups), pd.Series([g["split"] for g in groups]).value_counts().to_dict())

def loss(w, data):
    total, mass = 0.0, 0.0
    for g in data:
        s = g["x"] @ w; s = s - s.max()
        total -= g["weight"] * (s[g["y"]].sum() - np.log(np.exp(s).sum())); mass += g["weight"]
    return total / mass + 1e-3 * (w @ w)

def read(order_scores, g):
    """the answer's reciprocal rank when the formula's members take its slots in this order"""
    if not len(g["slots"]):
        return g["final"]
    order = np.argsort(-order_scores, kind="stable")
    place = int(np.nonzero(g["y"][order])[0][0])
    slot = g["slots"][place] if place < len(g["slots"]) else 99
    return 1.0 / slot if slot <= 25 else 0.0

def current(g):
    ranks = np.where(np.isfinite(g["reranked"]), g["reranked"], 1e9)
    return -ranks

w0 = np.zeros(8); w0[0] = 1.0
for held in ("dev", "devce", "fresh", "timsTOF"):
    train = [g for g in groups if g["family"] != held]; test = [g for g in groups if g["family"] == held]
    w = minimize(loss, w0, args=(train,), method="L-BFGS-B").x
    for kind in ("novel", "outside"):
        part = [g for g in test if g["kind"] == kind]
        if not part: continue
        now = np.mean([read(current(g), g) for g in part]); new = np.mean([read(g["x"] @ w, g) for g in part])
        first_now = np.mean([g["y"][np.argmax(current(g))] for g in part]); first_new = np.mean([g["y"][np.argmax(g["x"] @ w)] for g in part])
        print(f"held {held:7s} {kind:7s} n {len(part):4d}  first within formula {first_now:.3f} -> {first_new:.3f}   RR within slots {now:.4f} -> {new:.4f} ({new - now:+.4f})")
    print(f"          weights zf zi zg lp tier tier*zf tier*zi tier*zg {np.round(w, 2)}")

w_all = minimize(loss, w0, args=(groups,), method="L-BFGS-B").x
print("fit on every family: weights zf zi zg lp tier tier*zf tier*zi tier*zg", tuple(round(float(v), 4) for v in w_all))
