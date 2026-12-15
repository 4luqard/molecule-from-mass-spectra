#!/usr/bin/env python3
"""Compares a candidate run with a baseline as the test is made, on the runs' fresh natural products.

Two corrections to the plain comparison (docs/verification.md, 2026-10-30 07:40):
- records: answers with a library record weigh 0.15 and the rest 0.85 (compare_record.with_record), as the
  library-only 0.154 submission puts 12-17% of the public test among answers with a record;
- relatives: fresh natural products are train molecules, which come in compound series, so 58% of their answers have
  a train structure of Morgan Tanimoto >= 0.7 within 1-200 Da, against 21% of natural products train does not hold
  (COCONUT-only pool structures); molecules are reweighted so the shares of their answers' nearest train relative in
  BUCKETS match REFERENCE, the COCONUT-only shares. A change that only pays where the library holds a relative of the
  answer (as cross-mass analog support does) is not credited beyond the test's like.

Usage: python3 scripts/validation/compare_test_like.py BASELINE_RUN[,RUN...] CANDIDATE_RUN[,RUN...]  (from the repository root)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_record  # noqa: E402
import compare_runs  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
POOL_META = REPO_ROOT / "data" / "external" / "casmi26-v2-pool" / "pool_meta.parquet"
CACHE = REPO_ROOT / "data" / "cache" / "train_morgan.npz"
BUCKETS = (0.5, 0.7)  # nearest-relative Tanimoto edges: below 0.5, 0.5 to 0.7, from 0.7
REFERENCE = (0.465, 0.330, 0.205)  # COCONUT-only natural products' shares per bucket (800 drawn with seed 13,
# masses 150-1200 Da; median nearest relative 0.513)
RECORD_SHARE = 0.15
SHIFT = (1.0, 200.0)  # Da between a structure and the train relatives searched
DRAWS = 4000


def bucket_of(value: float) -> int:
    """The BUCKETS bucket of a nearest-relative Tanimoto"""
    return int(np.searchsorted(BUCKETS, value, side="right"))


def _morgan(smiles: str) -> np.ndarray | None:
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return np.packbits(rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprintAsNumPy(molecule))


def _train_structures(meta: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every train pool structure's key, mass and packed Morgan fingerprint (radius 2, 2048 bits), by mass, cached"""
    if CACHE.is_file():
        stored = np.load(CACHE, allow_pickle=False)
        if int(stored["rows"]) == len(meta):
            return stored["keys"].astype(str), stored["masses"], stored["fingerprints"]
    rows = np.flatnonzero(meta["train_sid"].to_numpy() >= 0)
    keys, masses, fingerprints = [], [], []
    for row in rows:
        packed = _morgan(str(meta["smiles"].iat[row]))
        if packed is not None:
            keys.append(str(meta["key"].iat[row])), masses.append(float(meta["mass"].iat[row])), fingerprints.append(packed)
    order = np.argsort(masses, kind="stable")
    keys, masses, fingerprints = np.array(keys)[order], np.array(masses)[order], np.stack(fingerprints)[order]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, rows=len(meta), keys=keys, masses=masses, fingerprints=fingerprints)
    return keys, masses, fingerprints


def own_key(answer: str, identity: set, held) -> str | None:
    """The key whose pool structure stands for an answer: its own if the pool holds it, else the first of its identity
    keys the pool holds, in sorted order (a set's order varies between processes); None if it holds none"""
    if answer in held:
        return answer
    return next((key for key in sorted(identity) if key in held), None)


def nearest_relatives(answers: list[str]) -> np.ndarray:
    """Each answer's Morgan Tanimoto to its nearest train structure SHIFT Da off, other than its own identity keys;
    NaN for an answer the pool lacks"""
    import tune_fusion
    meta = pd.read_parquet(POOL_META, columns=["key", "smiles", "mass", "train_sid"])
    keys, masses, fingerprints = _train_structures(meta)
    first = meta.drop_duplicates("key").set_index("key")
    alias = tune_fusion.aliases()
    out = np.full(len(answers), np.nan)
    for index, answer in enumerate(answers):
        identity = alias.get(answer, {answer})
        own = own_key(answer, identity, first.index)
        if own is None:
            continue
        packed = _morgan(str(first.at[own, "smiles"]))
        if packed is None:
            continue
        mass = float(first.at[own, "mass"])
        start, stop = np.searchsorted(masses, mass - SHIFT[1]), np.searchsorted(masses, mass + SHIFT[1], side="right")
        window, query = fingerprints[start:stop].view(np.uint64), packed.view(np.uint64)  # 32 words a structure
        shared = np.bitwise_count(window & query).sum(axis=1, dtype=np.int64)
        either = np.bitwise_count(window | query).sum(axis=1, dtype=np.int64)
        keep = (np.abs(masses[start:stop] - mass) >= SHIFT[0]) & ~np.isin(keys[start:stop], list(identity))
        out[index] = float((shared[keep] / np.maximum(either[keep], 1)).max()) if keep.any() else 0.0
    return out


def weighed_change(change: np.ndarray, recorded: np.ndarray, buckets: np.ndarray, draws: int = DRAWS,
                     reference: tuple = REFERENCE, seed: int = 13) -> tuple[float, float, float]:
    """The change weighed as the test is made, with its 95% bootstrap interval: within no record and record, each
    molecule weighs its bucket's REFERENCE share over the bucket's share here; the two then mix RECORD_SHARE."""
    reference = np.asarray(reference, float)

    def statistic(chosen: np.ndarray) -> float:
        share = np.bincount(buckets[chosen], minlength=len(reference)) / len(chosen)
        weight = np.where(share[buckets[chosen]] > 0, reference[buckets[chosen]] / np.maximum(share[buckets[chosen]],
                                                                                             1e-12), 0.0)
        parts, shares = [], []
        for scope, mix in ((~recorded[chosen], 1 - RECORD_SHARE), (recorded[chosen], RECORD_SHARE)):
            if scope.any() and weight[scope].sum() > 0:  # a scope with no molecules leaves the other alone
                parts.append(np.average(change[chosen][scope], weights=weight[scope]))
                shares.append(mix)
        return float(np.dot(parts, shares) / sum(shares)) if parts else 0.0

    everything = np.arange(len(change))
    rng = np.random.default_rng(seed)
    boots = [statistic(rng.integers(0, len(change), len(change))) for _ in range(draws)]
    low, high = np.percentile(boots, [2.5, 97.5])
    return statistic(everything), float(low), float(high)


def load_runs(runs: str) -> pd.DataFrame:
    """The records of a run, or of several runs joined by commas (each 75 molecules or so, as Kaggle allows), as one"""
    return pd.concat([compare_runs.load_run(Path(run))[0] for run in runs.split(",")], ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("baseline", help="a run directory, or several joined by commas")
    parser.add_argument("candidate", help="the candidate's runs of the same molecules, likewise")
    args = parser.parse_args(argv)
    baseline, candidate = load_runs(args.baseline), load_runs(args.candidate)
    pairs = compare_runs.paired(baseline, candidate)
    natural = pairs["split"].str.startswith("natural").to_numpy()
    pairs = pairs[natural].reset_index(drop=True)
    answers = baseline.set_index(["split", "molecule"])["inchikey14"]
    keys = [str(answers[(split, molecule)]) for split, molecule in zip(pairs["split"], pairs["molecule"])]
    recorded = compare_record.with_record(pairs, *compare_record.context())
    relatives = nearest_relatives(keys)
    present = np.isfinite(relatives)
    buckets = np.array([bucket_of(value) for value in np.where(present, relatives, 0.0)])
    change = pairs["change"].to_numpy()
    plain = (1 - RECORD_SHARE) * change[~recorded].mean() + RECORD_SHARE * change[recorded].mean()
    point, low, high = weighed_change(change[present], recorded[present], buckets[present])
    verdict = "IMPROVED" if low > 0 else "WORSE" if high < 0 else "NOT PROVEN"
    shares = np.bincount(buckets[present], minlength=len(REFERENCE)) / present.sum()
    print(f"{len(pairs)} fresh natural products ({int((~recorded).sum())} without a record); nearest train relative "
          f"shares {np.round(shares, 3).tolist()} against the test-like {list(REFERENCE)}")
    print(f"records 0.85 / 0.15: {plain:+.4f}; and relatives as the test's: {point:+.4f} [{low:+.4f}, {high:+.4f}] "
          f"{verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
