"""Trains the isomer reranker (LightGBM LambdaRank over features.GROUP_FEATURES) and reports MRR on held-out sets.

Usage: python3 train.py DATA_PARQUET MODEL_OUT
Prints, per held-out set (fold4, panel), the MRR of the answer among its group for the model and for single
untrained features (the explained intensity share at depth 2 is the public pipeline's MetFrag-lite score).
"""
from __future__ import annotations

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import features as F  # noqa: E402

SEED = 13


def mrr(frame: pd.DataFrame, score: str) -> float:
    out = []
    for _, g in frame.groupby("molecule", sort=False):
        s = g[score].to_numpy()
        a = s[g.label.to_numpy() == 1][0]
        rank = 1 + (s > a).sum() + 0.5 * ((s == a).sum() - 1)  # ties shared
        out.append(1 / rank)
    return float(np.mean(out))


def main():
    data_path, model_out = sys.argv[1:3]
    data = pd.read_parquet(data_path)
    data = data.sort_values(["set", "molecule"], kind="stable").reset_index(drop=True)
    tr, va = data[data.set == "train"], data[data.set == "fold4"]
    params = dict(objective="lambdarank", metric="map", eval_at=[1, 5], learning_rate=0.05, num_leaves=31,
                  min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  seed=SEED, verbose=-1, num_threads=4)
    dtr = lgb.Dataset(tr[F.GROUP_FEATURES], tr.label, group=tr.groupby("molecule", sort=False).size().to_numpy())
    dva = lgb.Dataset(va[F.GROUP_FEATURES], va.label, group=va.groupby("molecule", sort=False).size().to_numpy())
    model = lgb.train(params, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    print("best iteration", model.best_iteration)
    model.save_model(model_out, num_iteration=model.best_iteration)
    data["ltr"] = model.predict(data[F.GROUP_FEATURES], num_iteration=model.best_iteration)
    rng = np.random.default_rng(SEED)
    data["random"] = rng.random(len(data))
    for name in ("fold4", "panel", "train"):
        part = data[data.set == name]
        if part.empty:
            continue
        line = {s: round(mrr(part, s), 4) for s in ("ltr", "ex2", "ex1", "ex2_low", "top3", "heavy2", "random")}
        print(name, part.molecule.nunique(), "groups, mean size", round(part.groupby("molecule").size().mean(), 1), line)
    imp = pd.Series(model.feature_importance("gain"), index=F.GROUP_FEATURES).sort_values(ascending=False)
    print((imp / imp.sum()).head(15).round(3).to_string())


if __name__ == "__main__":
    main()
