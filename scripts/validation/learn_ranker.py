#!/usr/bin/env python3
"""Learns a linear score of each candidate's features from a validation run's candidate dump, and reports it honestly.

Each molecule's candidates (the union of its library matches, best-documented PubChem structures and pool structures,
by InChIKey14) get one feature row (FEATURES); a weight vector scores them, and the answer's softmax probability among
them is the likelihood maximised, molecules weighted as compare_mixture weighs their splits. The report is cross-fitted:
the molecules are split in two by a seeded draw, each half scored by weights learned on the other, so every replayed
reciprocal rank comes from weights that never saw the molecule. A molecule's guesses are its candidates by score, the
library matches confident under PUBCHEM_BELOW first as main places them unless --free.

Usage: python3 scripts/validation/learn_ranker.py RUN_DIR [--below 0.7] [--free] [--l2 1.0]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_mixture import SCOPES, WEIGHTS  # noqa: E402
from tune_fusion import TOP_K, aliases, load  # noqa: E402

FEATURES = ["fz_z", "fz_missing", "fz_rank", "cited", "pool_documentation", "natural", "pubchem_seen", "pool_seen",
            "pubchem_rank", "pubchem_missing", "cosine", "held", "library_rank", "library_missing", "confident"]
SEED = 13


def features(candidates: pd.DataFrame) -> pd.DataFrame:
    """One row per (split, molecule, key): FEATURES merged over the candidate's sources; a missing source's features
    take neutral values and its *_missing flag"""
    keys = ["split", "molecule_id", "key"]
    pool = candidates[candidates["source"] == "pool"].copy()
    by_molecule = pool.groupby(["split", "molecule_id"])["fz"]
    top = by_molecule.transform(lambda fz: np.sort(fz.to_numpy())[-60:].mean())
    spread = by_molecule.transform(lambda fz: max(np.sort(fz.to_numpy())[-60:].std(), 1e-6))
    pool["fz_z"] = (pool["fz"] - top) / spread
    pool["fz_rank"] = np.log(by_molecule.rank(ascending=False, method="first"))
    pool = pool.rename(columns={"documentation": "pool_documentation", "seen": "pool_seen", "natural": "pool_natural"})
    pubchem = candidates[candidates["source"] == "pubchem"].rename(
        columns={"seen": "pubchem_seen", "natural": "pubchem_natural", "rank": "pubchem_rank"})
    pubchem["pubchem_rank"] = np.log(pubchem["pubchem_rank"])
    library = candidates[candidates["source"] == "library"].sort_values("rank").drop_duplicates(keys)
    library = library.assign(library_rank=np.log(library["rank"]))
    merged = pool[keys + ["fz_z", "fz_rank", "pool_documentation", "pool_natural", "pool_seen"]].merge(
        pubchem[keys + ["cited", "pubchem_natural", "pubchem_seen", "pubchem_rank"]], on=keys, how="outer").merge(
        library[keys + ["cosine", "held", "library_rank"]], on=keys, how="outer")
    merged["fz_missing"] = merged["fz_z"].isna().astype(float)
    merged["pubchem_missing"] = merged["pubchem_rank"].isna().astype(float)
    merged["library_missing"] = merged["cosine"].isna().astype(float)
    merged["natural"] = (merged["pool_natural"].fillna(False).astype(bool)
                         | merged["pubchem_natural"].fillna(False).astype(bool)).astype(float)
    fills = {"fz_z": -3.0, "fz_rank": np.log(301), "pool_documentation": 0.0, "pool_seen": 0.0, "cited": 0.0,
             "pubchem_seen": 0.0, "pubchem_rank": np.log(301), "cosine": 0.0, "held": 0.0, "library_rank": np.log(26)}
    merged = merged.fillna(fills)
    merged["cited"] = np.maximum(merged["cited"], merged["pool_documentation"])  # the pool's is the same prior
    for column in ("pool_seen", "pubchem_seen", "held"):
        merged[column] = merged[column].astype(float)
    merged["confident"] = merged["held"] * (merged["cosine"] >= 0.7)
    return merged


def _groups(table: pd.DataFrame, records: pd.DataFrame):
    """Per molecule: its (split, molecule), feature matrix, keys, the answer's index (-1 if absent) and weight"""
    answers = records.set_index(["split", "molecule"])["inchikey14"]
    identities = aliases()
    counts = records.groupby("split").size()
    scope_of = {split: scope for scope, splits in SCOPES.items() for split in splits}
    scope_size = {scope: sum(counts.get(split, 0) for split in splits) for scope, splits in SCOPES.items()}
    for (split, molecule), rows in table.groupby(["split", "molecule_id"], sort=False):
        keys = rows["key"].to_numpy()
        answer = answers.get((split, molecule))
        found = np.flatnonzero(np.isin(keys, list(identities.get(answer, {answer}))))
        scope = scope_of[split]
        yield ((split, molecule), rows[FEATURES].to_numpy(float), keys, found, WEIGHTS[scope] / scope_size[scope])


def fit(groups: list, l2: float) -> np.ndarray:
    """The weights maximising the weighted log-likelihood of the answers less l2 times their squared norm"""
    usable = [(x, answer, weight) for _, x, _, answer, weight in groups if len(answer)]
    scale = sum(weight for _, _, weight in usable)

    def loss(w):
        total, gradient = l2 * w @ w, 2 * l2 * w
        for x, answer, weight in usable:
            scores = x @ w
            scores -= scores.max()
            p = np.exp(scores)
            p /= p.sum()
            hit = p[answer].sum()
            total -= weight / scale * np.log(max(hit, 1e-300))
            gradient -= weight / scale * ((p[answer] / max(hit, 1e-300)) @ x[answer] - p @ x)
        return total, gradient

    return minimize(loss, np.zeros(len(FEATURES)), jac=True, method="L-BFGS-B").x


def reciprocal_rank(x: np.ndarray, keys: np.ndarray, answer: np.ndarray, w: np.ndarray, below: float | None
                    ) -> float:
    """The answer's reciprocal rank among the molecule's TOP_K guesses by score, confident library matches first"""
    order = np.argsort(-(x @ w), kind="stable")
    if below is not None:
        cosine, held = x[:, FEATURES.index("cosine")], x[:, FEATURES.index("held")]
        library_rank = x[:, FEATURES.index("library_rank")]
        confident = np.flatnonzero((held > 0) & (cosine >= below))
        lead = confident[np.argsort(library_rank[confident], kind="stable")]
        order = np.concatenate([lead, order[~np.isin(order, lead)]])
    ranked = list(dict.fromkeys(keys[order]))[:TOP_K]
    hits = [rank for rank, key in enumerate(ranked, 1) if key in set(keys[answer])]
    return 1.0 / hits[0] if hits else 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--below", type=float, default=0.7, help="main.PUBCHEM_BELOW for the confident lead")
    parser.add_argument("--free", action="store_true", help="no confident lead: the score orders everything")
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--drop", default="", help="comma-separated FEATURES left out")
    args = parser.parse_args(argv)
    dropped = [name for name in args.drop.split(",") if name]
    if dropped:
        keep = [index for index, name in enumerate(FEATURES) if name not in dropped]
    candidates, records = load(args.run)
    groups = list(_groups(features(candidates), records))
    if dropped:
        FEATURES[:] = [FEATURES[index] for index in keep]
        groups = [(molecule, x[:, keep], keys, answer, weight) for molecule, x, keys, answer, weight in groups]
    half = np.random.default_rng(SEED).random(len(groups)) < 0.5
    below = None if args.free else args.below
    ranks = {}
    for side in (False, True):
        w = fit([group for group, chosen in zip(groups, half) if chosen == side], args.l2)
        for (molecule, x, keys, answer, _), chosen in zip(groups, half):
            if chosen != side:
                ranks[molecule] = reciprocal_rank(x, keys, answer, w, below)
    ranks = pd.Series(ranks).reindex(records.set_index(["split", "molecule"]).index, fill_value=0.0)
    by_split = ranks.groupby(level=0).mean()
    splits = ranks.index.get_level_values(0)
    mixture = sum(weight * ranks[np.isin(splits, SCOPES[scope])].mean() for scope, weight in WEIGHTS.items())
    print(f"cross-fitted: mixture {mixture:.4f}  " + "  ".join(f"{s} {v:.4f}" for s, v in by_split.items()))
    w = fit(groups, args.l2)
    print("weights on every molecule: " + ", ".join(f"{name} {value:+.3f}" for name, value in zip(FEATURES, w)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
