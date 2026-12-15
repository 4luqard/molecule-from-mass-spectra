#!/usr/bin/env python3
"""Tests whether one validation run of pipeline.py beats another beyond chance, molecule by molecule.

main._validate saves every scored molecule's reciprocal rank (runs/<run>/molecules.parquet). Two versions scored on
the same molecules differ only where a molecule's rank changed, so they are compared molecule by molecule:
- a paired bootstrap, resampling the molecules within each split, gives the 95% interval of the change in MRR@25;
- a paired sign-flip test gives its p-value: were the change chance, each molecule's change would as likely have
  had the other sign.
A scope is IMPROVED (or WORSE) when its interval excludes 0 and its p-value is under ALPHA, NO CHANGE when no
molecule moved, and NOT PROVEN otherwise. The verdict is the test-like split's: TEST_LIKE's molecules, the closest to
the test set, held out of every library as the holdout is; from their changes comes how far a leaderboard of
LB_MOLECULES molecules would spread such a change by chance alone. The de novo verdict is the same molecules', every
spectrum of theirs in any library kept out of train, so that only de novo guesses can find them. The overall verdict is the CV's, which the
holdout, read once a version is chosen, can only object to (CONFLICT).
A candidate chosen as the best of several tried against one baseline must clear ALPHA divided by their number
(--tried), as the best of several chance changes looks better than any one of them.

Usage: python3 scripts/validation/compare_runs.py BASELINE_RUN CANDIDATE_RUN [--tried K] [--lb-molecules N]
The report is printed and saved in the candidate's run directory as vs-<baseline run>.txt.
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ALPHA = 0.05  # chance of calling a change that is chance IMPROVED or WORSE: two-sided, 2.5% each way
RESAMPLES = 10_000  # bootstrap resamples of the molecules
FLIPS = 20_000  # random sign flips when too many molecules moved to enumerate every flip
EXACT_FLIPS = 16  # most molecules moved for which all 2^n sign flips are enumerated
CHUNK = 1_000  # resamples or flips drawn at once, bounding their memory
TOLERANCE = 1e-9  # reciprocal-rank sums that differ by less are equal: they differ only in summation order
SEED = 0  # draws every scope's resamples and flips, so a report repeats exactly
LB_MOLECULES = 400  # hidden test molecules; the public leaderboard scores a share of them, its size unpublished
TEST_LIKE = "enveda-np-examples"  # main.TEST_LIKE: "the closest library to the test set" (the data page)
TEST_LIKE_SPLIT = "np"  # main.TEST_LIKE_SPLIT, the split of its molecules
NOVEL_SPLIT = "novel"  # main.TEST_LIKE_NOVEL_SPLIT: its molecules again, every spectrum of theirs out of train


@dataclass(frozen=True)
class Comparison:
    """A scope's MRR@25 in the baseline and candidate runs, and whether chance explains their difference."""
    scope: str
    molecules: int
    baseline: float
    candidate: float
    low: float  # 1 - alpha interval of the change, from the paired bootstrap
    high: float
    p: float  # two-sided p-value of the paired sign-flip test
    up: int  # molecules the candidate ranks better
    down: int  # molecules it ranks worse
    alpha: float = ALPHA  # the p-value under which, and the interval outside which, a change is proven

    @property
    def change(self) -> float:
        return self.candidate - self.baseline

    @property
    def verdict(self) -> str:
        if not self.up and not self.down:
            return "NO CHANGE"
        if self.p < self.alpha and self.low > 0:
            return "IMPROVED"
        if self.p < self.alpha and self.high < 0:
            return "WORSE"
        return "NOT PROVEN"


def load_run(path: Path) -> tuple[pd.DataFrame, dict]:
    """A run's _molecule_records and its run.json (empty if missing), from its directory or molecules.parquet."""
    directory = path if path.is_dir() else path.parent
    summary = directory / "run.json"
    return (pd.read_parquet(directory / "molecules.parquet"),
            json.loads(summary.read_text()) if summary.is_file() else {})


def paired(baseline: pd.DataFrame, candidate: pd.DataFrame) -> pd.DataFrame:
    """Each molecule's reciprocal ranks in both runs, in the baseline's order.

    Returns:
        Columns "split", "molecule", "library", "baseline", "candidate" and
        "change", the candidate's reciprocal rank less the baseline's.

    Raises:
        ValueError: If the runs scored other molecules, or gave a molecule
            other answers: runs of other splits or train sources.
    """
    keys = ["split", "molecule"]
    merged = baseline.merge(candidate, on=keys, how="outer", suffixes=("_baseline", "_candidate"), indicator=True)
    unmatched = merged["_merge"].value_counts()
    if unmatched["left_only"] or unmatched["right_only"]:
        raise ValueError(f"The runs scored other molecules: {unmatched['left_only']} only in the baseline, "
                         f"{unmatched['right_only']} only in the candidate. Compare runs of one SEED, N_FOLDS, "
                         f"VALIDATION_MOLECULES and train sources.")
    answers = merged["inchikey14_baseline"] != merged["inchikey14_candidate"]
    if answers.any():
        raise ValueError(f"The runs gave {answers.sum()} molecules other answers: other train sources.")
    return pd.DataFrame({
        "split": merged["split"], "molecule": merged["molecule"], "library": merged["library_baseline"],
        "baseline": merged["reciprocal_rank_baseline"], "candidate": merged["reciprocal_rank_candidate"],
        "change": merged["reciprocal_rank_candidate"] - merged["reciprocal_rank_baseline"],
    })


def bootstrap_changes(changes: np.ndarray, strata: np.ndarray, rng: np.random.Generator,
                      resamples: int = RESAMPLES) -> np.ndarray:
    """Mean changes of `resamples` paired bootstrap samples, each drawing every stratum's molecules with replacement.

    Resampling within strata keeps each split's size, as the scores it
    averages keep it.
    """
    totals = np.zeros(resamples)
    for stratum in np.unique(strata):
        values = changes[strata == stratum]
        if not values.any():
            continue
        for start in range(0, resamples, CHUNK):
            draws = rng.integers(0, len(values), size=(min(CHUNK, resamples - start), len(values)))
            totals[start:start + len(draws)] += values[draws].sum(axis=1)
    return totals / len(changes)


def sign_flip_p(changes: np.ndarray, rng: np.random.Generator, flips: int = FLIPS) -> float:
    """Two-sided p-value of the paired sign-flip test of the changes' mean.

    The share of sign flips of the molecules' changes whose sum is at least
    as far from 0 as theirs: of all 2^n flips when n <= EXACT_FLIPS
    molecules moved, else of `flips` drawn ones, counting their own.
    """
    moved = changes[changes != 0]
    if not len(moved):
        return 1.0
    observed = abs(moved.sum()) - TOLERANCE
    if len(moved) <= EXACT_FLIPS:
        signs = 1 - 2 * ((np.arange(2 ** len(moved))[:, None] >> np.arange(len(moved))) & 1)
        return float(np.mean(np.abs(signs @ moved) >= observed))
    extreme = 0
    for start in range(0, flips, CHUNK):
        signs = 1 - 2 * rng.integers(0, 2, size=(min(CHUNK, flips - start), len(moved)))
        extreme += int(np.sum(np.abs(signs @ moved) >= observed))
    return (extreme + 1) / (flips + 1)


def compare(pairs: pd.DataFrame, scope: str, *, alpha: float = ALPHA, resamples: int = RESAMPLES,
            flips: int = FLIPS) -> Comparison:
    """The Comparison of the molecules of `pairs`, resampled within their splits, its interval 1 - alpha wide."""
    changes = pairs["change"].to_numpy()
    rng = np.random.default_rng(SEED)
    low, high = np.percentile(bootstrap_changes(changes, pairs["split"].to_numpy(), rng, resamples),
                              [50 * alpha, 100 - 50 * alpha])
    return Comparison(scope, len(pairs), pairs["baseline"].mean(), pairs["candidate"].mean(), float(low), float(high),
                      sign_flip_p(changes, rng, flips), int(np.sum(changes > 0)), int(np.sum(changes < 0)), alpha)


def verdict(cv: Comparison | None, holdout: Comparison | None) -> str:
    """The CV's verdict, the holdout's if there is no CV, and CONFLICT if the holdout proves the opposite."""
    decisive = cv or holdout
    opposite = {"IMPROVED": "WORSE", "WORSE": "IMPROVED"}.get(decisive.verdict)
    if cv and holdout and holdout.verdict == opposite:
        return "CONFLICT"
    return decisive.verdict


def lb_interval(changes: np.ndarray, molecules: int = LB_MOLECULES, resamples: int = RESAMPLES
                ) -> tuple[float, float]:
    """The 95% range of the change in MRR@25 of `molecules` test molecules that each change as one of these did.

    Drawn by resampling the changes, as a few molecules' changes are too
    skewed for a normal approximation.
    """
    rng, totals = np.random.default_rng(SEED), np.zeros(resamples)
    if changes.any():
        for start in range(0, resamples, CHUNK):
            draws = rng.integers(0, len(changes), size=(min(CHUNK, resamples - start), molecules))
            totals[start:start + len(draws)] = changes[draws].sum(axis=1)
    low, high = np.percentile(totals / molecules, [2.5, 97.5])
    return float(low), float(high)


def _p(p: float) -> str:
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def _width(alpha: float) -> str:
    """An interval's coverage, as "95%"."""
    return f"{100 * (1 - alpha):.3g}%"


def _row(result: Comparison, indent: int = 0) -> str:
    interval = f"[{result.low:+.4f}, {result.high:+.4f}]"
    return (f"{' ' * indent + result.scope:<30}{result.molecules:>9}  {result.baseline:8.4f}  {result.candidate:9.4f}"
            f"  {result.change:+.4f}  {interval:<20}  {_p(result.p):>7}  {result.up:>4}  {result.down:>4}"
            f"  {result.verdict}")


def _changes(baseline: dict, candidate: dict) -> list[str]:
    """What differs between two run.json summaries: the settings both runs read, and their code."""
    before, after = baseline.get("settings", {}), candidate.get("settings", {})
    changed = [f"{name} {before[name]} -> {after[name]}"
               for name in sorted(before.keys() & after.keys()) if before[name] != after[name]]
    commits = baseline.get("commit"), candidate.get("commit")
    clean_and_same = commits[0] and commits[0] == commits[1] and not commits[0].endswith("-dirty")
    if not clean_and_same and baseline.get("code") != candidate.get("code"):
        changed.append(f"code {commits[0] or '?'} -> {commits[1] or '?'}")
    return changed


def _origin(summary: dict) -> str:
    """A run's commit and the settings it overrode, as run.json notes them."""
    parts = [summary.get("commit", ""), ", ".join(f"{name}={value}"
                                                 for name, value in summary.get("overrides", {}).items())]
    return f"  ({'; '.join(part for part in parts if part)})" if any(parts) else ""


def _describe(result: Comparison) -> str:
    """A scope's change, its interval and p-value, and the molecules that moved."""
    return (f"{result.change:+.4f} ({_width(result.alpha)} interval {result.low:+.4f} to {result.high:+.4f}, "
            f"p {_p(result.p)}; "
            f"{result.up} molecules up, {result.down} down)")


def report(baseline_run: Path, candidate_run: Path, lb_molecules: int = LB_MOLECULES, tried: int = 1) -> str:
    """The comparison of two runs: every scope's change, the verdicts, and how far the leaderboard spreads it.

    The candidate was the best of `tried` tried against the baseline, so
    its every scope must clear ALPHA / tried.
    """
    alpha = ALPHA / tried
    (baseline, baseline_summary), (candidate, candidate_summary) = load_run(baseline_run), load_run(candidate_run)
    pairs = paired(baseline, candidate)
    sizes = pairs.groupby("split", sort=False).size()
    lines = [f"Baseline   {baseline_run}{_origin(baseline_summary)}",
             f"Candidate  {candidate_run}{_origin(candidate_summary)}"]
    changed = _changes(baseline_summary, candidate_summary)
    lines += [f"Changed    {'; '.join(changed) if changed else 'nothing recorded'}",
              f"Both runs scored the same {len(pairs):,} molecules with the same answers: "
              + ", ".join(f"{split} {size}" for split, size in sizes.items())]
    if tried > 1:
        lines.append(f"Tried      {tried} candidates against this baseline, so each scope must clear p < {alpha:.4g}")
    lines += ["", f"{'scope':<30}{'molecules':>9}  baseline  candidate   change  {_width(alpha) + ' interval':<20}"
                  f"        p    up  down  verdict"]
    folds = pairs["split"].str.startswith("fold")
    scopes = {"CV": pairs[folds], "holdout": pairs[pairs["split"] == "holdout"],
              f"{TEST_LIKE_SPLIT} ({TEST_LIKE})": pairs[pairs["split"] == TEST_LIKE_SPLIT],
              f"{NOVEL_SPLIT} (np, none in train)": pairs[pairs["split"] == NOVEL_SPLIT]}
    results = {}
    for name, scope in scopes.items():
        if len(scope):
            results[name] = compare(scope, name, alpha=alpha)
            lines.append(_row(results[name]))
            if name == "CV":
                lines += [_row(compare(part, split, alpha=alpha), indent=2)
                          for split, part in scope.groupby("split", sort=False)]
    cv, holdout = results.get("CV"), results.get("holdout")
    test_like = results.get(f"{TEST_LIKE_SPLIT} ({TEST_LIKE})")
    novel = results.get(f"{NOVEL_SPLIT} (np, none in train)")
    overall = verdict(cv, holdout) if cv or holdout else None
    lines.append("")
    if test_like:
        lines.append(f"Verdict: {test_like.verdict} on the {test_like.molecules:,} molecules of {TEST_LIKE}, the "
                     f"closest to the test set: {_describe(test_like)}.")
    if novel:
        lines.append(f"De novo: {novel.verdict} on the same {novel.molecules:,} molecules with no spectrum of theirs in "
                     f"train: {_describe(novel)}.")
    if overall:
        decisive = cv or holdout
        lines.append(f"{'Overall' if test_like else 'Verdict'}: {overall}. {'The CV' if cv else 'The holdout'} changes "
                     f"{_describe(decisive)}.")
    if cv and holdout:
        holdout_says = {"IMPROVED": "proves a gain", "WORSE": "proves a loss", "NO CHANGE": "changes nothing"}.get(
            holdout.verdict, "proves nothing alone")
        lines.append(f"The holdout {holdout_says}: {_describe(holdout)}.")
    if test_like and not test_like.up and not test_like.down:
        lines.append(f"Leaderboard: no molecule of {TEST_LIKE} moved, so its test molecules found in public "
                     f"libraries should not move either.")
    elif test_like:
        low, high = lb_interval(scopes[test_like.scope]["change"].to_numpy(), lb_molecules)
        outlook = ("expect it higher" if low > 0 else "expect it lower" if high < 0
                   else "so a flat or lower score would not mean the change is not real")
        lines.append(f"Leaderboard: were {lb_molecules} test molecules to change as these did, it would move by "
                     f"{low:+.4f} to {high:+.4f} (95%): {outlook}. It shows 3 decimals, and its public part scores "
                     f"only a share of the molecules.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("baseline", type=Path, help="baseline run directory (or its molecules.parquet)")
    parser.add_argument("candidate", type=Path, help="candidate run directory (or its molecules.parquet)")
    parser.add_argument("--tried", type=int, default=1,
                        help="candidates tried against this baseline before choosing this one (default 1)")
    parser.add_argument("--lb-molecules", type=int, default=LB_MOLECULES, help="test molecules the leaderboard scores")
    args = parser.parse_args(argv)
    if args.tried < 1:
        parser.error("--tried counts the candidates tried, at least 1")
    text = report(args.baseline, args.candidate, args.lb_molecules, args.tried)
    print(text)
    candidate_dir = args.candidate if args.candidate.is_dir() else args.candidate.parent
    baseline_dir = args.baseline if args.baseline.is_dir() else args.baseline.parent
    (candidate_dir / f"vs-{baseline_dir.name}.txt").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
