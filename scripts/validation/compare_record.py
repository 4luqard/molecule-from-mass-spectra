#!/usr/bin/env python3
"""Tests a candidate run against a baseline on fresh natural products, split by whether the answer has a record.

A record is another train source of the answer's identity (stored or scorer InChIKey14, as tune_fusion.aliases)
that the split's library holds: outside the molecule's CV fold (natural<fold> is scored against a library without
that fold), the holdout and the np panel. On the 1,200 natural products of nat3dump and nat4dump, every molecule
whose answer is among its library matches has one (567) and 613 of the other 633 have none. Half of the fresh
natural products have a record, while the 0.154-LB library-only pipeline puts 12-17% of the public test there, so
a learned model must also leave the no-record molecules not WORSE (docs/verification.md, 2026-10-29 15:01).

Usage: python3 scripts/validation/compare_record.py BASELINE_RUN CANDIDATE_RUN [--tried K]  (from the repository root)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_runs  # noqa: E402  (beside this script, as scripts/ is not a package)

REPO_ROOT = Path(__file__).resolve().parents[2]


def with_record(molecules: pd.DataFrame, keys: pd.Series, alias: dict, fold_of: dict, apart: set) -> np.ndarray:
    """Whether each natural-split molecule's answer has a record its split's library holds.

    Args:
        molecules: Records with "split" (natural<fold>) and "molecule" (the train source scored).
        keys: Each train source's InChIKey14, indexed by source.
        alias: Each InChIKey14's identity keys (tune_fusion.aliases); a key it lacks is its own identity.
        fold_of: Each CV source's fold, from 1.
        apart: The holdout's and the np panel's sources, in no split's library.
    """
    sources_of = {}
    for source, key in keys.items():
        for identity in alias.get(key, {key}):
            sources_of.setdefault(identity, set()).add(int(source))
    found = []
    for split, molecule in zip(molecules["split"], molecules["molecule"]):
        fold, key = int(str(split).removeprefix("natural")), keys[molecule]
        others = set().union(*(sources_of.get(identity, set()) for identity in alias.get(key, {key})))
        found.append(any(source != molecule and source not in apart and fold_of.get(source) != fold
                         for source in others))
    return np.array(found, dtype=bool)


def context() -> tuple[pd.Series, dict, dict, set]:
    """with_record's train facts, as main._validate draws its splits: each source's InChIKey14, the aliases, each
    CV source's fold and the holdout's and np panel's sources.

    The sources are a cached copy of train's length in data/cache/train_sources (its key follows train.parquet's
    modification time, which differs between machines, so main._cached_train_sources would rebuild them for ~10
    minutes); main builds them only when none is there."""
    sys.path.insert(0, str(REPO_ROOT))
    from casmi26 import pipeline
    import tune_fusion
    data_dir = REPO_ROOT / "data" / "raw"
    train = pd.read_parquet(data_dir / "train.parquet", columns=["inchikey14", "ingest_lib"],
                            read_dictionary=["ingest_lib"])
    cached = (np.load(path) for path in sorted((data_dir.parent / "cache" / "train_sources").glob("*.npy"),
                                               key=lambda path: -path.stat().st_mtime))
    sources = next((found for found in cached if len(found) == len(train)), None)
    if sources is None:
        sources = pipeline._cached_train_sources(data_dir, train)
    test_like = pipeline._test_like(sources, train["ingest_lib"].to_numpy())
    holdout, folds = pipeline._splits(sources, np.random.default_rng(pipeline.SEED), apart=test_like)
    keys = pd.Series(train["inchikey14"].astype(str).to_numpy()).groupby(sources).first()
    fold_of = {int(source): fold for fold, fold_sources in enumerate(folds, 1) for source in fold_sources}
    return keys, tune_fusion.aliases(), fold_of, set(np.concatenate([holdout, test_like]).tolist())


def main(argv: list[str] | None = None, recorded: dict | None = None) -> int:
    """Prints the no-record and record verdicts on the runs' natural splits, then whether the no-record one refuses.

    Args:
        argv: The command line's arguments.
        recorded: Whether each (split, molecule) has a record; with_record over context() when None.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--tried", type=int, default=1, help="candidates tried against this baseline")
    args = parser.parse_args(argv)
    baseline, _ = compare_runs.load_run(args.baseline)
    candidate, _ = compare_runs.load_run(args.candidate)
    pairs = compare_runs.paired(baseline, candidate)
    pairs = pairs[pairs["split"].str.startswith("natural")].reset_index(drop=True)
    if recorded is None:
        mask = with_record(pairs, *context())
    else:
        mask = np.array([recorded[(split, molecule)] for split, molecule in zip(pairs["split"], pairs["molecule"])])
    alpha = compare_runs.ALPHA / args.tried
    verdicts = {}
    for scope, chosen in (("no record", pairs[~mask]), ("record", pairs[mask])):
        result = compare_runs.compare(chosen, scope, alpha=alpha)
        verdicts[scope] = result.verdict
        print(compare_runs._row(result))
    print("REFUSED: no record WORSE" if verdicts["no record"] == "WORSE" else "no record not WORSE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
