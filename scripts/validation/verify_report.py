#!/usr/bin/env python3
"""The verdict on configurations of the harness: each class's MRR@25, the mixture that stands for the hidden test, a
change's estimate with its paired-bootstrap range, and the grade against every earlier version's board reading.

Everything the report reads comes from casmi26/verification_sets/registry.json and scripts/validation/board_ledger.py, so a dataset is
added or removed there and nothing here changes:
- A class of the test is the molecules of its registered splits, pooled. A new set's split joins a class by being listed
  under it; a set removed from the registry, or a molecule removed from a set's file, leaves every estimate at once.
- A version's records are the newest of each (split, molecule) over all its runs with its settings, so running only a
  new set's splits extends a version's record without running the old ones again.

The mixture is M = sum of w_class * class score; class 3 (not in PubChem) scores 0 everywhere and takes the rest. Its
weights are the non-negative least squares of the board readings. The grade walks forward: each version is predicted
from the readings made before it, as it would have been then.

Usage: python3 scripts/validation/verify_report.py [--grade] [--base LABEL] [--classes A,B,C] [--weights W,W,W] [LABEL ...]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board_ledger as ledger  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
SETS = ROOT / "casmi26" / "verification_sets"
REGISTRY = json.loads((SETS / "registry.json").read_text())
CLASSES = {name: tuple(spec["splits"]) for name, spec in REGISTRY["classes"].items()}
SPLITS = tuple(split for spec in REGISTRY["sets"].values() for split in spec["splits"])
WEIGHT_CLIP = 8.0  # largest weight of a molecule against the mean, and the smallest's inverse
UNCOMPARED = ("VALIDATION_SPLITS", "VALIDATION_PROCESSES", "SIMULATOR_BUDGET_SCALE", "SIMULATOR_CACHE_FILE",
              "SIMULATOR_CACHED_ONLY")  # settings
# that do not change a ranking
DRAWS = 4000
SEED = 13
TRADE_MARGIN = 0.005  # a class's change from which it counts as moved
BOARD_SD = 0.009  # one reading's change against the population: SD of a typical change over 125 molecules
CHANGE_WEIGHT = 2.0  # a change is read about twice as finely as a level, its 125 molecules' composition cancelling
CACHE_LINE = re.compile(r"(\[[^\]]*\] Simulator cache: ([\d,]+) isomers known, ([\d,]+) missing)")
SAVED_RUN = re.compile(r"reciprocal rank to\s+runs/(\S+)")
_RECORDS: dict[str, pd.DataFrame] = {}


def members() -> dict[str, set]:
    """Each registered split's molecules that a file names: a molecule taken off a set leaves the estimates"""
    found = {}
    for spec in REGISTRY["sets"].values():
        if spec.get("molecules", "@panel") != "@panel":
            keys = set((SETS / spec["molecules"]).read_text().split())
            found |= {split: keys for split in spec["splits"]}
    return found


def fitted_weights(frame: pd.DataFrame, columns: list[str], population: dict, clip: float = WEIGHT_CLIP) -> np.ndarray:
    """Weights of `frame`'s molecules turning their shares over the `population` buckets of `columns` into the reference's,
    by iterative proportional fitting. Clipped, as a bucket a set hardly holds must not rest on a molecule or two."""
    weights = np.ones(len(frame))
    buckets = {column: np.searchsorted(population["columns"][column]["edges"], frame[column].astype(float).to_numpy(),
                                       side="right") for column in columns}
    for _ in range(50):
        for column in columns:
            reference = np.array(population["columns"][column]["reference"])
            shares = np.bincount(buckets[column], weights=weights, minlength=len(reference)) / weights.sum()
            weights *= (reference / np.where(shares > 0, shares, 1.0))[buckets[column]]
        weights = np.clip(weights / weights.mean(), 1 / clip, clip)
    return weights


def population_weights() -> dict[str, pd.Series]:
    """Each split's molecule weights where its set names the columns to weigh, so that a stand-in reads the test's kind of
    molecule (fitted_weights)."""
    found = {}
    population = REGISTRY.get("population")
    if not population or not (SETS / population["table"]).is_file():
        return found
    table = pd.read_csv(SETS / population["table"])
    for name, spec in REGISTRY["sets"].items():
        columns = spec.get("weigh")
        mine = table[table["set"] == name].drop_duplicates("key").set_index("key")
        if not columns or not len(mine):
            continue
        weights = fitted_weights(mine, columns, population)
        series = pd.Series(weights, index=mine.index)
        found |= {split: series for split, condition in spec["splits"].items() if condition != "record"}
        print(f"Set {name} weighed to {', '.join(columns)}: {len(weights)} molecules count as "
              f"{weights.sum() ** 2 / (weights ** 2).sum():.0f}", file=sys.stderr)
    return found


MEMBERS, WEIGHTS = members(), population_weights()


def normalized(settings: dict) -> str:
    """Settings as compared between a run and the ledger. A setting at its value before ilv3 shipped reads as unset, as the
    runs read on those defaults did not name it"""
    return json.dumps({name: value for name, value in sorted((settings or {}).items()) if name not in UNCOMPARED
                       and not (name in ledger.PRE_ILV3 and value == ledger.PRE_ILV3[name])
                       and not (name in ledger.PRE_MBAND and value == ledger.PRE_MBAND[name])
                       and not (name in ledger.PRE_ISOR and value == ledger.PRE_ISOR[name])
                       and not (name in ledger.PRE_LOT and value == ledger.PRE_LOT[name])
                       and not (name in ledger.PRE_EXT and value == ledger.PRE_EXT[name])}, sort_keys=True)


def runs_of(label: str) -> list[Path]:
    """The label's run directories with the ledger's settings, oldest first; every one if the ledger lacks it"""
    found = sorted(path for path in RUNS.glob(f"*-{label}") if (path / "molecules.parquet").is_file())
    if label not in ledger.SETTINGS:
        return found[-1:]
    expected = normalized(ledger.SETTINGS[label])
    return [path for path in found if normalized(json.loads((path / "run.json").read_text()).get("overrides")) == expected]


def _current(table: pd.DataFrame, stamp: str) -> pd.DataFrame:
    """A run's records of the splits whose definition has not changed since it ran (the registry's revisions)"""
    stale = {split for revision in REGISTRY.get("revisions", []) if stamp < revision["at"] for split in revision["splits"]}
    return table[~table["split"].isin(stale)]


def records(label: str) -> pd.DataFrame:
    """A version's molecules: the newest record of each (split, molecule), those still registered, with their weights"""
    if label not in _RECORDS:
        runs = runs_of(label)
        if not runs:
            raise SystemExit(f"No run of {label} with its settings")
        table = pd.concat(_current(pd.read_parquet(run / "molecules.parquet", columns=[
            "split", "molecule", "inchikey14", "reciprocal_rank"]), run.name[:16]) for run in runs)
        table = table.drop_duplicates(["split", "molecule"], keep="last").reset_index(drop=True)
        table = table[table["split"].isin(SPLITS)]
        keep = np.ones(len(table), bool)
        for split, keys in MEMBERS.items():
            mine = (table["split"] == split).to_numpy()
            keep[mine] = table.loc[mine, "inchikey14"].isin(keys).to_numpy()
        table = table[keep].copy()
        table["weight"] = 1.0
        for split, weights in WEIGHTS.items():
            mine = table["split"] == split
            if mine.any():
                table.loc[mine, "weight"] = table.loc[mine, "inchikey14"].map(weights).fillna(1.0).to_numpy()
        _RECORDS[label] = table
    return _RECORDS[label]


def _printed(log: Path) -> str:
    """What a kernel printed, from its saved log, one JSON object a line"""
    entries = (line.strip().lstrip("[,").rstrip("]") for line in log.read_text(errors="ignore").splitlines())
    return "".join(json.loads(entry).get("data", "") for entry in entries if entry.startswith("{"))


def simulator_coverage(label: str, splits) -> tuple[int, int]:
    """Of the isomers a version's runs on `splits` asked the simulators for, how many went unscored, and how many it
    asked for. A kernel's log holds every label it ran, in turn, each closed by the line saving its record, and prints
    a stage line twice. A run counts only for splits no newer run read again, as records() keeps the newest."""
    lacked = asked = 0
    left = set(splits)
    for run in reversed(runs_of(label)):
        ran = (json.loads((run / "run.json").read_text()).get("overrides") or {}).get("VALIDATION_SPLITS")
        read = set(ran.split("|")) if ran else set(left)
        if not (run / "kaggle.log").is_file() or not read & left:
            continue
        left -= read
        printed = _printed(run / "kaggle.log")
        start = 0
        for saved in SAVED_RUN.finditer(printed):
            if saved[1] == label:
                for _, known, missing in dict.fromkeys(CACHE_LINE.findall(printed[start:saved.start()])):
                    lacked += int(missing.replace(",", ""))
                    asked += int(known.replace(",", "")) + int(missing.replace(",", ""))
            start = saved.end()
    return lacked, asked


def missing_splits(label: str, splits: list[str]) -> list[str]:
    """The splits a version has no record of yet"""
    return [split for split in splits if not runs_of(label) or split not in set(records(label)["split"])]


def score(label: str, name: str) -> float:
    """A version's MRR@25 on a class (its splits' molecules pooled) or on one split"""
    table = records(label)
    table = table[table["split"].isin(CLASSES.get(name, (name,)))]
    return float(np.average(table["reciprocal_rank"], weights=table["weight"])) if len(table) else float("nan")


def fit(rows: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Non-negative weights of the columns reproducing the targets (their sum is free: class 3 takes the rest)"""
    return nnls(rows, targets)[0]


def grade(columns: tuple[str, ...], shown: bool = True) -> tuple[np.ndarray, float, float, float]:
    """Grades a mixture of `columns` (classes or splits) against every version the harness has run.

    Returns:
        The weights on every reading, and the walk forward's rms errors on levels, on steps between versions and on
        changes.
    """
    versions = [version for version in ledger.VERSIONS + ledger.PROBES if runs_of(version[0])
                and all(np.isfinite(score(version[0], name)) for name in columns)]
    labels = [version[0] for version in versions]
    level_targets = np.array([version[3] for version in versions])
    levels = np.array([[score(label, name) for name in columns] for label in labels])
    pairs = [pair for pair in ledger.CHANGES if runs_of(pair[0]) and runs_of(pair[1])
             and all(np.isfinite(score(pair[0], name) - score(pair[1], name)) for name in columns)]
    changes = np.array([[score(candidate, name) - score(base, name) for name in columns]
                        for candidate, base, _, _ in pairs]).reshape(-1, len(columns))
    change_targets = np.array([pair[2] for pair in pairs])
    rows, targets = np.vstack([levels, changes]), np.concatenate([level_targets, change_targets])
    scale = np.concatenate([np.ones(len(labels)), np.full(len(pairs), CHANGE_WEIGHT)])
    weights = fit(rows * scale[:, None], targets * scale)
    tags = [f"level {label}" for label in labels] + [f"change {c} on {b} ({n.split(',')[-1].strip()})"
                                                      for c, b, _, n in pairs]
    forward, left_out = [], []
    for index in range(len(tags)):
        kept = np.arange(len(tags)) != index
        left_out.append(rows[index] @ fit(rows[kept] * scale[kept, None], targets[kept] * scale[kept]))
        forward.append(rows[index] @ fit(rows[:index] * scale[:index, None], targets[:index] * scale[:index])
                       if index >= len(columns) else np.nan)
    forward, left_out = np.array(forward), np.array(left_out)
    levels_forward = forward[:len(labels)] - level_targets
    steps = (np.diff(forward[:len(labels)]) - np.diff(level_targets))
    changes_forward = forward[len(labels):] - change_targets
    rms = lambda values: float(np.sqrt(np.nanmean(values ** 2))) if np.isfinite(values).any() else float("nan")
    if shown:
        print("mixture of", columns, "weights", dict(zip(columns, weights.round(3))),
              "the rest (class 3)", round(1 - weights.sum(), 3))
        print(f"{'reading':52s} {'board':>7s} {'fit':>7s} {'left out':>9s} {'forward':>8s}")
        for index, tag in enumerate(tags):
            print(f"{tag:52s} {targets[index]:+7.3f} {rows[index] @ weights:+7.3f} {left_out[index]:+9.3f} "
                  f"{forward[index]:+8.3f}")
        print(f"walk forward rms: levels {rms(levels_forward):.4f}, steps between versions {rms(steps):.4f}, changes "
              f"{rms(changes_forward):.4f}; left out rms: levels {rms(left_out[:len(labels)] - level_targets):.4f}, "
              f"changes {rms(left_out[len(labels):] - change_targets):.4f}; a perfect harness reads about {BOARD_SD} on a "
              f"change")
        big = np.abs(change_targets) >= BOARD_SD
        if big.any():
            right = np.sign(left_out[len(labels):][big]) == np.sign(change_targets[big])
            print(f"changes of {BOARD_SD} or more with the right sign, left out: {int(right.sum())} of {int(big.sum())}")
    return weights, rms(levels_forward), rms(steps), rms(changes_forward)


def measured_shares() -> dict[str, float]:
    """The classes' shares solved from the composition probes' board readings: each reading is the sum over classes of
    the share times that probe's score on the class. No version's reading enters."""
    columns = list(CLASSES)
    matrix = np.array([[score(label, name) for name in columns] for label in ledger.COMPOSITION_READINGS])
    readings = np.array(list(ledger.COMPOSITION_READINGS.values()))
    print("probes by class", pd.DataFrame(matrix, index=list(ledger.COMPOSITION_READINGS), columns=columns).round(3).to_dict("index"))
    return dict(zip(columns, np.linalg.solve(matrix, readings).tolist()))


def share_ranges(draws: int = 400) -> dict[str, tuple[float, float]]:
    """95% ranges of the measured shares: the three probes' scores on each class resampled by molecule"""
    columns, rng, solved = list(CLASSES), np.random.default_rng(SEED), []
    tables = {(label, name): (lambda t: (t["reciprocal_rank"].to_numpy(), t["weight"].to_numpy()))(
        records(label)[records(label)["split"].isin(CLASSES[name])]) for label in ledger.COMPOSITION_READINGS for name in columns}
    readings = np.array(list(ledger.COMPOSITION_READINGS.values()))
    for _ in range(draws):
        matrix = np.zeros((len(readings), len(columns)))
        for row, label in enumerate(ledger.COMPOSITION_READINGS):
            for column, name in enumerate(columns):
                values, weights = tables[label, name]
                picks = rng.integers(0, len(values), len(values))
                matrix[row, column] = np.average(values[picks], weights=weights[picks])
        solved.append(np.linalg.solve(matrix, readings))
    low, high = np.percentile(solved, [2.5, 97.5], axis=0)
    return {name: (float(a), float(b)) for name, a, b in zip(columns, low, high)}


def grade_measured() -> dict[str, float]:
    """The grade with no fit: every board change and level against the shares the probes measured"""
    shares = measured_shares()
    columns, weights = list(shares), np.array(list(shares.values()))
    print("shares", {name: round(value, 3) for name, value in shares.items()}, "class 3", round(1 - weights.sum(), 3))
    print("95% ranges from the stand-ins alone", {name: (round(a, 3), round(b, 3)) for name, (a, b) in share_ranges().items()})
    print(f"{'change':48s} {'board':>7s} {'harness':>8s}")
    errors, right, big = [], 0, 0
    for candidate, base, board, note in ledger.CHANGES:
        predicted = float(weights @ np.array([score(candidate, name) - score(base, name) for name in columns]))
        print(f"{candidate + ' on ' + base + ' (' + note.split(',')[-1].strip() + ')':48s} {board:+7.3f} {predicted:+8.3f}")
        errors.append(predicted - board)
        if abs(board) >= BOARD_SD:
            big, right = big + 1, right + (np.sign(predicted) == np.sign(board))
    print(f"changes rms {np.sqrt(np.mean(np.square(errors))):.4f}; right sign {right} of {big}")
    print(f"{'level':30s} {'board':>7s} {'harness':>8s}")
    for label, _, _, board, _ in ledger.VERSIONS + ledger.PROBES:
        print(f"{label:30s} {board:7.3f} {weights @ np.array([score(label, name) for name in columns]):8.3f}")
    return shares


def paired_range(base: str, other: str, columns: tuple[str, ...], weights: np.ndarray) -> tuple[float, float, float, dict]:
    """The mixture's change from base to other, its 95% paired-bootstrap range, and each column's change"""
    a = records(base).set_index(["split", "molecule"])
    b = records(other).set_index(["split", "molecule"])
    joined = pd.DataFrame({"change": b["reciprocal_rank"] - a["reciprocal_rank"].reindex(b.index),
                           "weight": b["weight"]}).dropna().reset_index()
    parts = {name: joined[joined["split"].isin(CLASSES.get(name, (name,)))] for name in columns}
    by = {name: (part["change"].to_numpy(), part["weight"].to_numpy()) for name, part in parts.items() if len(part)}
    used = [(name, weight) for name, weight in zip(columns, weights) if name in by]

    def mean(name, chosen=None):
        values, weighed = by[name]
        return float(np.average(values, weights=weighed) if chosen is None else
                     np.average(values[chosen], weights=weighed[chosen]))

    rng = np.random.default_rng(SEED)
    point = sum(weight * mean(name) for name, weight in used)
    draws = [sum(weight * mean(name, rng.integers(0, len(by[name][0]), len(by[name][0]))) for name, weight in used)
             for _ in range(DRAWS)]
    shown = {name: (mean(name), int((values > 1e-9).sum()), int((values < -1e-9).sum()), len(values))
             for name, (values, _) in by.items()}
    return float(point), *(float(value) for value in np.percentile(draws, [2.5, 97.5])), shown


def verdict(point: float, low: float, high: float, parts: dict) -> str:
    """A change's verdict: proven only when its 95% range leaves 0, and a change that lifts some classes and lowers others
    is a trade whatever its total, which rests on the classes' shares"""
    moved = [mean for mean, _, _, _ in parts.values() if abs(mean) >= TRADE_MARGIN]
    kind = "a trade" if any(mean > 0 for mean in moved) and any(mean < 0 for mean in moved) else "one-sided"
    word = "IMPROVES" if low > 0 else "WORSENS" if high < 0 else "NOT PROVEN"
    return f"{word}, {kind}: {point:+.4f} [{low:+.4f}, {high:+.4f}] on the test; one public board reading adds about +-0.017"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("labels", nargs="*")
    parser.add_argument("--base", default="sim1w60")
    parser.add_argument("--grade", action="store_true")
    parser.add_argument("--measured", action="store_true", help="grade with the probes' shares, nothing fitted")
    parser.add_argument("--classes", default=",".join(CLASSES), help="the mixture's columns: classes or splits")
    parser.add_argument("--weights", help="a weight per column instead of the fit")
    args = parser.parse_args()
    columns = tuple(args.classes.split(","))
    if args.measured:
        grade_measured()
        return 0
    shown = list(dict.fromkeys([args.base, *args.labels])) if args.labels else []
    if shown:
        print(pd.DataFrame({label: {split: score(label, split) for split in SPLITS} for label in shown}).T
              .round(4).to_string())
    measured = REGISTRY.get("shares", {})  # class shares the probes measured; fitted only while one is missing
    weights = np.array([float(value) for value in args.weights.split(",")]) if args.weights else \
        np.array([measured[name] for name in columns]) if set(columns) <= set(measured) else None
    if args.grade or weights is None:
        fitted = grade(columns, shown=args.grade)[0]
        weights = fitted if weights is None else weights
    for label in shown:
        if label != args.base:
            point, low, high, parts = paired_range(args.base, label, columns, weights)
            text = ", ".join(f"{name} {mean:+.4f} ({up} up {down} down of {count})"
                             for name, (mean, up, down, count) in parts.items())
            print(f"{label} on {args.base}: {verdict(point, low, high, parts)}; {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
