#!/usr/bin/env python3
"""Predicts the public leaderboard change of a candidate run against a baseline from its validation splits' changes.

The five leaderboard scores so far (0.154, 0.162, 0.193, 0.254, 0.276) fit
    LB = 0.1375 * np + 0.0747 * novel + 0.2244 * unseen
to within 0.008 (the first four alone gave 0.133, 0.066, 0.276, overpredicting the fifth by 0.021), where np and novel are those splits' MRR@25 and unseen is the MRR@25 of the CV and holdout molecules
FPNet never saw (fold 0 of its checkpoint then, all of them since validation ranks each with the fold-safe model that
never saw it). The test thus behaves like ~14% np (molecules a library holds), ~7% novel (well-documented natural
products) and ~22% like unseen train molecules, the rest found by none of the runs. A candidate is PROMOTABLE when
the predicted change's paired-bootstrap interval (molecules resampled within each split) lies above zero, and
REFUSED when np, the library-findable share, loses more than NP_GUARD however the rest gains.

Usage: python3 scripts/validation/compare_mixture.py BASELINE_RUN CANDIDATE_RUN [--tried K] [--unseen SPLIT_PARQUET]
--unseen restricts the CV and holdout to fold 0's molecules, for comparing with runs that ranked them all with the
fold-0 checkpoint, which saw the rest.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_runs  # noqa: E402  (beside this script, as scripts/ is not a package)

WEIGHTS = {"np": 0.1375, "novel": 0.0747, "cv": 0.2244}  # the leaderboard fit's weight of each scope's MRR@25
SCOPES = {"np": ("np",), "novel": ("novel",), "cv": ("fold1", "fold2", "fold3", "holdout")}  # each scope's splits
NP_GUARD = 0.1  # mean np loss from which a candidate is refused: a library match lost is a sure point lost


def _scoped(pairs: pd.DataFrame) -> dict[str, np.ndarray]:
    """Each scope's per-molecule changes"""
    return {scope: pairs.loc[pairs["split"].isin(splits), "change"].to_numpy(float) for scope, splits in SCOPES.items()}


def predicted_change(pairs: pd.DataFrame) -> float:
    """The leaderboard change WEIGHTS predict from compare_runs.paired's per-molecule changes"""
    return sum(WEIGHTS[scope] * (changes.mean() if len(changes) else 0.0)
               for scope, changes in _scoped(pairs).items())


def interval(pairs: pd.DataFrame, alpha: float, resamples: int = compare_runs.RESAMPLES) -> tuple[float, float]:
    """The predicted change's two-sided 1 - alpha paired-bootstrap interval, molecules resampled within each scope"""
    rng = np.random.default_rng(compare_runs.SEED)
    total = np.zeros(resamples)
    for scope, changes in _scoped(pairs).items():
        for start in range(0, resamples, compare_runs.CHUNK):
            count = min(compare_runs.CHUNK, resamples - start)
            if len(changes):
                drawn = rng.integers(0, len(changes), (count, len(changes)))
                total[start:start + count] += WEIGHTS[scope] * changes[drawn].mean(axis=1)
    return float(np.quantile(total, alpha / 2)), float(np.quantile(total, 1 - alpha / 2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--tried", type=int, default=1, help="candidates tried against this baseline")
    parser.add_argument("--unseen", type=Path, help="FPNet's split.parquet: score only fold 0 of the CV and holdout")
    args = parser.parse_args(argv)
    baseline, _ = compare_runs.load_run(args.baseline)
    candidate, _ = compare_runs.load_run(args.candidate)
    pairs = compare_runs.paired(baseline, candidate).merge(
        baseline[["split", "molecule", "inchikey14"]], on=["split", "molecule"], how="left")
    if args.unseen is not None:
        left_out = set(pd.read_parquet(args.unseen).query("fold == 'hold'")["inchikey14"])
        pairs = pairs[~pairs["split"].isin(SCOPES["cv"]) | pairs["inchikey14"].isin(left_out)]
    alpha = compare_runs.ALPHA / args.tried
    for scope, changes in _scoped(pairs).items():
        print(f"{scope:<6} {len(changes):5d} molecules  mean change {changes.mean():+.4f}  weight {WEIGHTS[scope]}  "
              f"{(changes > 0).sum()} up {(changes < 0).sum()} down")
    change, (low, high) = predicted_change(pairs), interval(pairs, alpha)
    np_change = _scoped(pairs)["np"].mean()
    verdict = ("REFUSED: np" if np_change < -NP_GUARD else "PROMOTABLE" if low > 0 else "WORSE" if high < 0
               else "NOT PROVEN")
    print(f"Predicted leaderboard change {change:+.4f} ({compare_runs._width(alpha)} interval {low:+.4f} to "
          f"{high:+.4f}): {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
