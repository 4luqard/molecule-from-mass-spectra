#!/usr/bin/env python3
"""Learns the pool list's score from a validation run's candidate dump, and replays main's whole guess assembly with it.

main ranks a molecule's pool structures by f.z + FPNET_POP * documentation before fusing them with its PubChem list
and placing both after confident library matches. Here a linear score of POOL_FEATURES replaces that pool score: its
weights maximise the likelihood of the answer among the pool candidates (softmax), molecules weighted as
compare_mixture weighs their splits. Only the pool list is learned because only there are validation and test alike:
a validation answer is always a pool structure, so features telling pool from PubChem-only structures, or natural
products (rare among CV answers, the test's whole kind) from the rest, would learn the validation's make-up rather
than the spectra. The report is cross-fitted: the molecules split in two by a seeded draw, each half replayed with the
weights learned on the other.

Usage: python3 scripts/validation/learn_pool.py RUN_DIR [--l2 L2] [--gbm OUT [--natural DUMP ...]] [NAME=VALUE ...]
(tune_fusion Settings for the assembly; --natural adds fresh natural products' dumps to the GBM's training as one
scope weighing as much as RUN_DIR's scopes together, as pool_ranker_np.txt was learned)
"""
import argparse
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tune_fusion as tf  # noqa: E402
from compare_mixture import SCOPES, WEIGHTS  # noqa: E402

POOL_FEATURES = ["fz_z", "fz_rank", "documentation", "seen", "cosine", "held", "library_rank", "confident",
                 "close", "first"]  # as main._pool_features, in order
GBM_FEATURES = POOL_FEATURES + ["documentation_rank", "window"]  # what --gbm's ranker reads, as main._pool_features
GBM = dict(objective="lambdarank", n_estimators=150, learning_rate=0.05, num_leaves=5, min_child_samples=3000,
           reg_lambda=10.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, lambdarank_truncation_level=25,
           random_state=13, verbose=-1)  # LightGBM's ranker settings: the regularized ones that held on 1,200 fresh
# natural products (+0.0124 over the linear score, round 18); 300 trees of 15 leaves had memorized molecules
SEED = 13
TOP = 60  # best f.z standardizing a molecule's f.z, as main's FPNET_STANDARDIZED would


def pool_features(molecule: tf.Molecule) -> np.ndarray:
    """The molecule's pool candidates' POOL_FEATURES, row for row with molecule.pool"""
    pool, library = molecule.pool, molecule.library
    fz = pool["fz"]
    best = np.sort(fz)[-TOP:]
    rank = np.empty(len(fz))
    rank[np.argsort(-fz, kind="stable")] = np.arange(1, len(fz) + 1)
    cosine, held, library_rank = np.zeros(len(fz)), np.zeros(len(fz)), np.full(len(fz), np.log(26))
    if library is not None:
        where = {key: index for index, key in enumerate(library["key"])}
        for row, key in enumerate(pool["key"]):
            index = where.get(key)
            if index is not None:
                cosine[row], held[row] = library["cosine"][index], library["held"][index]
                library_rank[row] = np.log(library["rank"][index])
    return np.column_stack([(fz - best.mean()) / max(best.std(), 1e-6), np.log(rank), pool["documentation"],
                            pool["seen"], cosine, held, library_rank, held * (cosine >= 0.7), held * (cosine >= 0.9),
                            held * (library_rank == 0)])


def gbm_features(molecule: tf.Molecule) -> np.ndarray:
    """pool_features, then each candidate's log rank by documentation in the window and the log of the window's size"""
    documentation = molecule.pool["documentation"]
    rank = np.empty(len(documentation))
    rank[np.argsort(-documentation, kind="stable")] = np.arange(1, len(documentation) + 1)
    return np.column_stack([pool_features(molecule), np.log(rank),
                            np.full(len(documentation), np.log(len(documentation)))])


def fit_gbm(groups: list):
    """A LightGBM lambdarank model of the answers among the pool candidates, molecules weighted as in fit"""
    import lightgbm
    features = np.vstack([x for x, _, _ in groups])
    labels = np.concatenate([np.isin(np.arange(len(x)), answer).astype(int) for x, answer, _ in groups])
    weights = np.concatenate([np.full(len(x), weight * 1e4) for x, _, weight in groups])
    return lightgbm.LGBMRanker(**GBM).fit(features, labels, group=[len(x) for x, _, _ in groups],
                                          sample_weight=weights)


def natural_groups(molecules: list[tf.Molecule], weight: float) -> list:
    """fit_gbm's groups of fresh natural products' dumps, one scope weighing `weight`: each molecule whose answer is
    among its pool candidates weighs weight / their number"""
    groups = []
    for molecule in molecules:
        if molecule.pool is None:
            continue
        answer = np.flatnonzero(np.isin(molecule.pool["key"], list(molecule.answers)))
        if len(answer):
            groups.append((gbm_features(molecule), answer))
    return [(features, answer, weight / len(groups)) for features, answer in groups]


def fit(groups: list, l2: float) -> np.ndarray:
    """Weights maximising the weighted log-likelihood of the answers among the pool candidates, less l2 |w|^2"""
    scale = sum(weight for _, _, weight in groups)

    def loss(w):
        total, gradient = l2 * w @ w, 2 * l2 * w
        for x, answer, weight in groups:
            scores = x @ w
            scores -= scores.max()
            p = np.exp(scores)
            p /= p.sum()
            hit = p[answer].sum()
            total -= weight / scale * np.log(max(hit, 1e-300))
            gradient -= weight / scale * ((p[answer] / max(hit, 1e-300)) @ x[answer] - p @ x)
        return total, gradient

    return minimize(loss, np.zeros(groups[0][0].shape[1]), jac=True, method="L-BFGS-B").x


def learned(molecules: list[tf.Molecule], x: dict, w: np.ndarray | None) -> list[tf.Molecule]:
    """The molecules with their pool f.z replaced by the learned score (x's features weighted by w, or x itself
    when w is None), FPNET_POP and the rest to be set to zero"""
    out = []
    for molecule in molecules:
        if molecule.pool is None:
            out.append(molecule)
            continue
        features = x[(molecule.split, molecule.molecule)]
        out.append(replace(molecule, pool=dict(molecule.pool, fz=features if w is None else features @ w)))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--gbm", type=Path, help="learn a LightGBM ranker instead, saved (text) to this path")
    parser.add_argument("--natural", type=Path, action="append", default=[],
                        help="with --gbm, a fresh natural products' dump to learn from as well (repeatable)")
    parser.add_argument("settings", nargs="*", help="NAME=VALUE overrides of tune_fusion.Settings")
    args = parser.parse_args(argv)
    molecules, records = _molecules(args.run)
    natural = natural_groups([m for run in args.natural for m in _molecules(run)[0]], sum(WEIGHTS.values()))
    overrides = dict(setting.split("=", 1) for setting in args.settings)
    base = tf.Settings()
    settings = replace(base, **{name: type(getattr(base, name))(value) for name, value in overrides.items()})
    pooled = replace(settings, FPNET_POP=0.0, FPNET_STANDARDIZED=0, FPNET_SEEN_PENALTY=0.0, FPNET_NATURAL=0.0)
    counts = records.groupby("split").size()
    scope_of = {split: scope for scope, splits in SCOPES.items() for split in splits}
    scope_size = {scope: sum(counts.get(split, 0) for split in splits) for scope, splits in SCOPES.items()}
    x, groups = {}, {}
    for molecule in molecules:
        if molecule.pool is None:
            continue
        features = gbm_features(molecule) if args.gbm else pool_features(molecule)
        x[(molecule.split, molecule.molecule)] = features
        answer = np.flatnonzero(np.isin(molecule.pool["key"], list(molecule.answers)))
        if len(answer):
            scope = scope_of[molecule.split]
            groups[(molecule.split, molecule.molecule)] = (features, answer, WEIGHTS[scope] / scope_size[scope])
    ids = sorted({key[1] for key in x})  # a molecule's np and novel copies share a side
    side_of = dict(zip(ids, np.random.default_rng(SEED).random(len(ids)) < 0.5))
    half = {key: side_of[key[1]] for key in x}
    ranks = []
    for side in (False, True):
        chosen = [group for key, group in groups.items() if half[key] == side] + natural
        held_out = [m for m in molecules if half.get((m.split, m.molecule), False) != side]
        if args.gbm:
            model = fit_gbm(chosen)
            scored = {key: model.predict(features) for key, features in x.items()}
            ranks.append(tf.replay(learned(held_out, scored, None), pooled))
        else:
            ranks.append(tf.replay(learned(held_out, x, fit(chosen, args.l2)), pooled))
    print(tf.summary("base (main's pool score)", tf.replay(molecules, settings)))
    print(tf.summary("cross-fitted learned pool score", pd.concat(ranks)))
    if args.gbm:
        model = fit_gbm(list(groups.values()) + natural)
        model.booster_.save_model(str(args.gbm))
        scored = {key: model.predict(features) for key, features in x.items()}
        print(tf.summary("in-sample learned pool score", tf.replay(learned(molecules, scored, None), pooled)))
        return 0
    w = fit(list(groups.values()), args.l2)
    print("weights on every molecule: " + ", ".join(f"{name} {value:+.4f}" for name, value in zip(POOL_FEATURES, w)))
    print(tf.summary("in-sample learned pool score", tf.replay(learned(molecules, x, w), pooled)))
    return 0


def _molecules(run: Path) -> tuple[list[tf.Molecule], pd.DataFrame]:
    """The run's prepared molecules and records, from the scratchpad's pickle when an earlier call left one"""
    cache = Path("/tmp/claude-1000/-workspace/f7758ee7-3ff7-450b-811a-6b59ca6e37db/scratchpad/work") \
        / f"{run.name}.molecules.pickle"
    if cache.is_file():
        return pickle.loads(cache.read_bytes())
    candidates, records = tf.load(run)
    return tf.prepare(candidates, records), records


if __name__ == "__main__":
    raise SystemExit(main())
