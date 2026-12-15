#!/usr/bin/env python3
"""Offline: a small LambdaRank model within formula groups, over the pipeline's own scores (fused, both simulators,
place, the pool flag) and their ranks and gaps within the formula, every class weighed as the test's. Read leaving one
set family out, per split, as reciprocal rank within the formula's slots. Usage: scripts/studies/isomer_gbm.py POOL_META RUN..."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
import lightgbm as lgb

exec(open("scripts/studies/isomer_joint2.py").read().split("counts = pd.Series")[0].split("pool_keys = set(")[0])
pool_keys = set(pq.read_table(sys.argv[1], columns=["key"]).column(0).to_pandas().astype(str))
src = open("scripts/studies/isomer_joint2.py").read()
exec(src[src.index("runs = sys.argv[2:]"):src.index("counts = pd.Series")])
counts = pd.Series([g["split"] for g in groups]).value_counts()
for g in groups:
    g["weight"] = SHARE[g["cls"]] / sum(counts[s] for s in counts.index if CLASS[s] == g["cls"])
def extra(g):
    x = g["x"]; n = len(x)
    rank = lambda v: (np.argsort(np.argsort(-v)) + 1) / n
    return np.column_stack([x, rank(x[:, 0]), rank(x[:, 1]), rank(x[:, 2]), x[:, 0] - x[:, 0].max(), x[:, 1] - x[:, 1].max(),
                            x[:, 2] - x[:, 2].max(), np.full(n, np.log(n)), (x[:, 1] != 0).astype(float)])
def stack(data):
    X = np.vstack([extra(g) for g in data]); y = np.concatenate([g["y"].astype(int) for g in data])
    w = np.concatenate([np.full(len(g["y"]), g["weight"]) for g in data]); sizes = [len(g["y"]) for g in data]
    return X, y, w * len(data) / sum(g["weight"] for g in data), sizes
params = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[1], num_leaves=7, min_data_in_leaf=40, learning_rate=0.05,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=13)
def read_(scores, g):
    """the answer's reciprocal rank when the formula's members take its slots in this order"""
    if not len(g["slots"]): return np.nan
    place = int(np.nonzero(g["y"][np.argsort(-scores, kind="stable")])[0][0])
    slot = g["slots"][place] if place < len(g["slots"]) else 99
    return 1.0 / slot if slot <= 25 else 0.0
current = lambda g: -np.where(np.isfinite(g["reranked"]), g["reranked"], 1e9)
for held in ("dev", "devce", "fresh", "panel", "seen"):
    train = [g for g in groups if g["family"] != held]; test = [g for g in groups if g["family"] == held]
    X, y, w, sizes = stack(train)
    model = lgb.train(params, lgb.Dataset(X, y, weight=w, group=sizes), num_boost_round=200)
    for split in sorted({g["split"] for g in test}):
        part = [g for g in test if g["split"] == split]
        now = np.nanmean([read_(current(g), g) for g in part]); new = np.nanmean([read_(model.predict(extra(g)), g) for g in part])
        print(f"held {held:6s} {split:9s} n {len(part):4d}  RR within slots {now:.4f} -> {new:.4f} ({new - now:+.4f})", flush=True)

X, y, w, sizes = stack(groups)
final = lgb.train(params, lgb.Dataset(X, y, weight=w, group=sizes), num_boost_round=200)
text = final.model_to_string()
Path("build/verify/isomer_ranker.txt").write_text(text)
print("final model on every family:", len(text), "bytes, features", final.num_feature(), "trees", final.num_trees())
