#!/usr/bin/env python3
"""Tests a candidate run against a baseline on the natural-product splits, which decide (docs/verification.md).

The test is natural products (the competition's overview). The splits most like it are np (natural products a
library holds), novel (the same with none of their spectra in train) and the CV and holdout molecules whose answers
are natural products (in COCONUT: the v2 pool's src 2 or 3). A candidate is PROMOTABLE when none of those three is
WORSE and at least one IMPROVED by compare_runs' paired test, and the other CV and holdout molecules are not WORSE;
REFUSED when any of the four is WORSE.

Usage: python3 scripts/validation/compare_natural.py BASELINE_RUN CANDIDATE_RUN [--tried K] [--natural KEYS_PARQUET]
KEYS_PARQUET has a "key" column of natural-product InChIKey14s; by default the pool's COCONUT structures.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_runs  # noqa: E402  (beside this script, as scripts/ is not a package)

REPO_ROOT = Path(__file__).resolve().parents[2]
POOL_META = REPO_ROOT / "data" / "external" / "casmi26-v2-pool" / "pool_meta.parquet"
CV = ("fold1", "fold2", "fold3", "holdout")


def natural_keys(path: Path | None = None) -> set:
    """The natural products' InChIKey14s: the given parquet's "key" column, else the pool's COCONUT structures"""
    if path is not None:
        return set(pd.read_parquet(path)["key"])
    meta = pq.read_table(POOL_META, columns=["key", "src"]).to_pandas()
    return set(meta.loc[meta["src"].isin([2, 3]), "key"])


def scopes(pairs: pd.DataFrame, natural: set) -> dict[str, pd.DataFrame]:
    """compare_runs.paired's pairs (with "inchikey14") by scope: np, novel, cv natural, cv other"""
    cv = pairs["split"].isin(CV)
    found = pairs["inchikey14"].isin(natural)
    found_scopes = {"np": pairs[pairs["split"] == "np"], "novel": pairs[pairs["split"] == "novel"],
                    "cv natural": pairs[cv & found], "cv other": pairs[cv & ~found]}
    fresh = pairs["split"].str.startswith("natural")
    if fresh.any():  # main's NATURAL_MOLECULES splits: further natural products of the CV folds
        found_scopes["natural new"] = pairs[fresh]
    return found_scopes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--tried", type=int, default=1, help="candidates tried against this baseline")
    parser.add_argument("--natural", type=Path, help="parquet of natural-product keys (default: the pool's COCONUT)")
    args = parser.parse_args(argv)
    baseline, _ = compare_runs.load_run(args.baseline)
    candidate, _ = compare_runs.load_run(args.candidate)
    pairs = compare_runs.paired(baseline, candidate).merge(
        baseline[["split", "molecule", "inchikey14"]], on=["split", "molecule"], how="left")
    alpha = compare_runs.ALPHA / args.tried
    verdicts = {}
    for scope, chosen in scopes(pairs, natural_keys(args.natural)).items():
        result = compare_runs.compare(chosen, scope, alpha=alpha)
        verdicts[scope] = result.verdict
        print(compare_runs._row(result))
    worse = [scope for scope, verdict in verdicts.items() if verdict == "WORSE"]
    improved = [scope for scope in ("np", "novel", "cv natural", "natural new") if verdicts.get(scope) == "IMPROVED"]
    print(f"REFUSED: {worse[0]} WORSE" if worse else "PROMOTABLE" if improved else "NOT PROVEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
