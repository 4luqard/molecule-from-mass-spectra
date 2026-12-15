#!/usr/bin/env python3
"""Tests whether a run beats another on the CV and holdout molecules FPNet's checkpoint was never trained on.

main.FPNET_CHECKPOINT (casmi26-fold-safe-fpnet's fpnet_fold0.pt) was trained without its authors' fold 0 and
without the 250 enveda-np-examples molecules. The np and novel splits are those 250, so they score an FPNet change
fairly; the rest of the CV and holdout was mostly in its training set, so their verdicts lean FPNet's way. The
molecules of the CV and holdout that its split.parquet lists in fold 0 ("hold") are the exception: never seen by the
model and, unlike novel's famous natural products, poorly ranked by documentation, as most test molecules are. This
runs compare_runs' paired test on them, and on the seen rest for reading.

split.parquet comes with the checkpoint:
    kaggle datasets download dmitriigluzdov/casmi26-fold-safe-fpnet -f split.parquet -p data/external/casmi26-fold-safe-fpnet

Usage: python3 scripts/validation/compare_unseen.py BASELINE_RUN CANDIDATE_RUN [--tried K] [--split PATH]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_runs  # noqa: E402  (beside this script, as scripts/ is not a package)

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLIT = REPO_ROOT / "data" / "external" / "casmi26-fold-safe-fpnet" / "split.parquet"  # the checkpoint's left-out keys
SCORED = ("fold1", "fold2", "fold3", "holdout")  # the splits of molecules FPNet may have been trained on


def unseen_pairs(baseline_run: Path, candidate_run: Path, split: Path = SPLIT) -> pd.DataFrame:
    """compare_runs.paired of the runs' CV and holdout molecules, with "unseen": whether the checkpoint left their
    answer out (fold 0)."""
    left_out = set(pd.read_parquet(split).query("fold == 'hold'")["inchikey14"])
    baseline, _ = compare_runs.load_run(baseline_run)
    candidate, _ = compare_runs.load_run(candidate_run)
    pairs = compare_runs.paired(baseline, candidate).merge(
        baseline[["split", "molecule", "inchikey14"]], on=["split", "molecule"], how="left")
    pairs = pairs[pairs["split"].isin(SCORED)]
    return pairs.assign(unseen=pairs["inchikey14"].isin(left_out))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--tried", type=int, default=1, help="candidates tried against this baseline")
    parser.add_argument("--split", type=Path, default=SPLIT, help="the checkpoint's split.parquet")
    args = parser.parse_args(argv)
    pairs = unseen_pairs(args.baseline, args.candidate, args.split)
    alpha = compare_runs.ALPHA / args.tried
    for scope, chosen in (("CV + holdout, unseen by FPNet", pairs[pairs["unseen"]]),
                          ("CV + holdout, seen by FPNet", pairs[~pairs["unseen"]])):
        print(compare_runs._row(compare_runs.compare(chosen, scope, alpha=alpha)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
