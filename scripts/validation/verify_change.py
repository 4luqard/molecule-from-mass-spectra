#!/usr/bin/env python3
"""Did a change improve the pipeline? A verdict from paired molecules alone: no board reading enters it.

Every class of test molecule has its stand-ins (`VERDICT_CLASSES`, weighed to the test's population as the registry says).
A molecule read by both versions is its own control, so a class's change has a paired bootstrap range; proven means the 99%
range leaves 0, at least LEAST_MOVED molecules moved, and the mean weighed to the test's population has the same sign:
    IMPROVES    no class proven worse, at least one proven better
    WORSENS     no class proven better, at least one proven worse
    TRADE       one proven better, one proven worse: it improves the test only if their shares' ratio passes the break-even
    NOT PROVEN  no class moved beyond its range
Molecules are split by a hash of their InChIKey14 into a development half, which changes are tried on, and a confirmation
half, which a chosen change is judged on once: --half confirm. So the verification sets cannot be overfitted as the public
board can.

The stand-ins of two classes are the test's kind of molecule read from other instruments. Under each verdict stand the
panel's splits, real timsTOF spectra of common molecules the simulators saw: the right instrument and the wrong molecules,
the opposite flaws, so a change that holds on both rests on neither. The instrument line compares the same molecules read
from timsTOF and from other instruments: a range off 0 says the change does not carry between them, as a change resting on
library matches does not, and the verdict then needs the timsTOF reading beside it. The reading line says where a board
reading of the change may fall on 125 molecules if the verdict is right: a status check that decides nothing.

Usage: python3 scripts/validation/verify_change.py [--half develop|confirm|all] BASE OTHER [BASE OTHER ...]
       python3 scripts/validation/verify_change.py --controls
       python3 scripts/validation/verify_change.py --readings
       python3 scripts/validation/verify_change.py --fresh BASE OTHER [BASE OTHER ...]
       python3 scripts/validation/verify_change.py --matched BASE OTHER [BASE OTHER ...]

--fresh reads the classes' `fresh` splits alone, every molecule unless --half says otherwise, molecules no run had read when they were
drawn: a confirmation nothing has shaped, judged only once a change is chosen and its prediction is written down. --matched does so
on molecules drawn towards the test's kind, needing little weight, so its whole-test range is about half as wide; their spectra have
no recorded energy, which weakens the simulators, so it can judge a change to the lists or the fusion and understates one to them.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board_ledger as ledger  # noqa: E402
import verify_report as report  # noqa: E402

VERDICT_CLASSES = {name: tuple(spec["verdict"]) for name, spec in report.REGISTRY["classes"].items()}  # a molecule in two
# splits of a class counts once, as the first split reads it: dnovel over enovel, spec2mol on
FRESH_CLASSES = {name: tuple(spec["fresh"]) for name, spec in report.REGISTRY["classes"].items() if spec.get("fresh")}
MATCHED_CLASSES = {name: tuple(spec["matched"]) for name, spec in report.REGISTRY["classes"].items() if spec.get("matched")}
TIMSTOF_CLASSES = {name: tuple(spec["timstof"]) for name, spec in report.REGISTRY["classes"].items() if spec.get("timstof")}
TRANSFERS = [tuple(pair) for pair in report.REGISTRY.get("transfers", ())]  # (a split read from other instruments, the
# same molecules read from timsTOF)
SPLIT_SALT = report.REGISTRY.get("split_salt", "")  # a new value redraws the two halves: note why in the docs
SHARES = report.REGISTRY.get("shares", {})  # the probes' measured shares, for a trade's sum: public board, so a guide only
MOST_UNSCORED = 0.01  # the share of its isomers a version may leave without simulator scores: past it a fresh reading stays
# shut and any other verdict is provisional, those isomers keeping the fragment order
DRAWS = 10000
SEED = 13
ALPHA = 0.01  # a class's range: calibrated on sign-flipped real changes, with no effect in them, it falsely proves 1.15% of
# the time, inside the 1.67% that three classes allow; the 0.05 / 3 percentile range ran narrow, 2.2%, on these skewed changes
LEAST_MOVED = 10  # molecules that must have moved for a class to count as proven
BOARD_MOLECULES = 125  # the public board's, the sample a reading of a change is
READING_DRAWS = 20000
READING_RANGE = (5, 95)  # percentiles of a reading a verdict allows
CONTROLS = [  # (base, other, verdicts it may reach, why); each answer holds by construction, not by belief about a change
    ("w80", "sim1w60", ("NOT PROVEN",), "no-op: window 60 and 80 rank alike on nearly every molecule"),
    ("sim1w60", "w80", ("NOT PROVEN",), "the same pair reversed"),
    ("lib", "doc", ("IMPROVES",), "candidates added below library matches can only reach molecules with no match"),
    ("doc", "lib", ("WORSENS",), "the same pair reversed"),
    ("sim1w60", "probe1", ("TRADE",), "the pool's list cut away: its classes fall, the PubChem-only list's rises"),
    ("sim1w60", "probeC", ("TRADE", "WORSENS"), "lists without library structures: public spectra must fall"),
]  # ("doc", "as", IMPROVES) failed when first run (5 Nov 07:05): a trade, public spectra -0.097. That expectation was a belief
# about a change, the finding of docs/verification-v2.md, so no control may rest on it


def half_of(key: str) -> str:
    return "develop" if hashlib.sha256((SPLIT_SALT + key).encode()).digest()[0] % 2 else "confirm"


def changes(base: str, other: str, splits: tuple, half: str) -> pd.DataFrame:
    """The paired change of each molecule in `splits`, with its weight; a molecule counts once"""
    parts = []
    for split in splits:
        a, b = (table[table["split"] == split].set_index("molecule") for table in (report.records(base), report.records(other)))
        shared = a.index.intersection(b.index)
        parts.append(pd.DataFrame({"key": b.loc[shared, "inchikey14"].astype(str),
                                   "change": b.loc[shared, "reciprocal_rank"] - a.loc[shared, "reciprocal_rank"],
                                   "weight": b.loc[shared, "weight"]}))
    frame = pd.concat(parts).drop_duplicates("key") if parts else pd.DataFrame(columns=["key", "change", "weight"])
    return frame if half == "all" else frame[frame["key"].map(half_of) == half]


def interval(frame: pd.DataFrame) -> tuple[float, float, float, float]:
    """The plain mean change, its paired bootstrap range, and the mean weighed to the test's population. The range is the
    plain one: heavy weights leave few molecules counting (devce's 549 count as 62), so the weighed mean only has to agree"""
    values, weights = frame["change"].to_numpy(float), frame["weight"].to_numpy(float)
    picks = np.random.default_rng(SEED).integers(0, len(values), (DRAWS, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return float(values.mean()), float(low), float(high), float(np.average(values, weights=weights))


def instrument_gap(base: str, other: str, half: str = "all") -> tuple[float, float, float] | None:
    """Other instruments' change less timsTOF's on the same molecules, with its paired range: 0 when a change carries
    between them, whatever it does. Sign-flipped real gaps leave 0 in 1.4% of these ranges (docs/verification-v2.md)"""
    gaps = []
    for elsewhere, timstof in TRANSFERS:
        there, here = (changes(base, other, (split,), half).set_index("key")["change"] for split in (elsewhere, timstof))
        shared = there.index.intersection(here.index)
        gaps.append((there[shared] - here[shared]).to_numpy(float))
    values = np.concatenate(gaps) if gaps else np.empty(0)
    if not len(values):
        return None
    return interval(pd.DataFrame({"change": values, "weight": 1.0}))[:3]


def _reading(frames: dict[str, pd.DataFrame], shares: np.ndarray, spreads: np.ndarray) -> np.ndarray:
    """Simulated board readings of a change: the public molecules of each class drawn from its stand-ins as the test's
    population weighs them, the classes' sizes from the measured shares and their ranges; class 3 moves nothing"""
    rng = np.random.default_rng(SEED)
    drawn = rng.normal(shares, spreads, (READING_DRAWS, len(shares))).clip(0, 1)
    readings = np.zeros(READING_DRAWS)
    for column, frame in enumerate(frames.values()):
        values, weights = frame["change"].to_numpy(float), frame["weight"].to_numpy(float)
        counts = rng.binomial(BOARD_MOLECULES, drawn[:, column])
        picks = rng.choice(len(values), (READING_DRAWS, int(counts.max())), p=weights / weights.sum())
        readings += (values[picks] * (np.arange(picks.shape[1]) < counts[:, None])).sum(axis=1) / BOARD_MOLECULES
    return readings


def reading(base: str, other: str, classes: dict[str, tuple] = VERDICT_CLASSES) -> np.ndarray:
    """Simulated board readings of a change on `classes`' stand-ins, at the shares the probes measured"""
    ranges = report.share_ranges(100)
    names = [name for name in classes if name in SHARES]
    frames = {name: changes(base, other, classes[name], "all") for name in names}
    return _reading(frames, np.array([SHARES[name] for name in names]),
                    np.array([(ranges[name][1] - ranges[name][0]) / 3.92 for name in names]))


def carries(rows: dict, timstof: dict, gap: tuple[float, float, float] | None) -> bool:
    """False when the same molecules move differently by instrument, or timsTOF proves a class the opposite way"""
    if gap is not None and (gap[1] > 0 or gap[2] < 0):
        return False
    return not any(name in rows and ((rows[name][1] > 0 and high < 0) or (rows[name][2] < 0 and low > 0))
                   for name, (_, low, high) in timstof.items())


def test_effect(base: str, other: str, half: str = "all", classes: dict[str, tuple] | None = None) -> tuple[float, float, float]:
    """How much, where the verdict says whether: each class's mean weighed to the test's population, at the measured shares,
    with the 95% range of resampling the molecules and the shares. Few molecules carry the weights, so this range is wide"""
    ranges, rng = report.share_ranges(100), np.random.default_rng(SEED)
    classes = classes if classes is not None else VERDICT_CLASSES
    names = [name for name in classes if name in SHARES]
    shares = np.array([SHARES[name] for name in names])
    drawn = rng.normal(shares, [(ranges[name][1] - ranges[name][0]) / 3.92 for name in names], (DRAWS, len(names))).clip(0, 1)
    total, point = np.zeros(DRAWS), 0.0
    for column, name in enumerate(names):
        frame = changes(base, other, classes[name], half)
        values, weights = frame["change"].to_numpy(float), frame["weight"].to_numpy(float)
        picks = rng.integers(0, len(values), (DRAWS, len(values)))
        total += drawn[:, column] * (values[picks] * weights[picks]).sum(axis=1) / weights[picks].sum(axis=1)
        point += shares[column] * np.average(values, weights=weights)
    low, high = np.percentile(total, [2.5, 97.5])
    return float(point), float(low), float(high)


def judge(base: str, other: str, half: str = "all", shown: bool = True, classes: dict[str, tuple] | None = None) -> str:
    rows, better, worse = {}, {}, {}
    fresh = classes is not None
    classes = classes if fresh else VERDICT_CLASSES
    every = [split for splits in classes.values() for split in splits]
    covered = {label: report.simulator_coverage(label, every) for label in (base, other)} if shown else {}
    unscored = "; ".join(f"{label} {lacked:,} of {asked:,}" for label, (lacked, asked) in covered.items() if asked)
    if fresh and any(lacked > MOST_UNSCORED * asked for lacked, asked in covered.values()):
        print(f"{other} against {base} (fresh molecules): NOT READ, isomers unscored by the simulators: {unscored}")
        return "NOT READ"
    for name, splits in classes.items():
        frame = changes(base, other, splits, half)
        if not len(frame):
            continue
        mean, low, high, weighed = interval(frame)
        rows[name] = (mean, low, high, weighed, int((frame["change"] > 1e-9).sum()),
                      int((frame["change"] < -1e-9).sum()), len(frame))
        moved = rows[name][4] + rows[name][5] >= LEAST_MOVED
        if moved and low > 0 and weighed > 0:
            better[name] = mean
        if moved and high < 0 and weighed < 0:
            worse[name] = mean
    word = "TRADE" if better and worse else "IMPROVES" if better else "WORSENS" if worse else "NOT PROVEN"
    if shown:
        print(f"{other} against {base} ({'fresh molecules' if fresh else half}): {word}")
        if unscored:
            partial = any(lacked > MOST_UNSCORED * asked for lacked, asked in covered.values())
            print(f"  isomers unscored by the simulators: {unscored}" + (", so this is provisional" if partial else ""))
        for name, (mean, low, high, weighed, up, down, count) in rows.items():
            print(f"  {name:15s} {mean:+.4f} [{low:+.4f}, {high:+.4f}]  as the test {weighed:+.4f}  "
                  f"{up} up, {down} down of {count}")
        for up, gain in better.items():
            for down, loss in worse.items():
                print(f"  of these two classes alone: better only if share({up}) / share({down}) > {-loss / gain:.2f}")
        if SHARES and set(rows) <= set(SHARES):
            plain, weighed = (sum(SHARES[name] * row[index] for name, row in rows.items()) for index in (0, 3))
            print(f"  every class at its point estimate and the measured shares: {plain:+.4f}, as the test {weighed:+.4f}")
            point, low, high = test_effect(base, other, half, classes)
            print(f"  on the whole test, as its population weighs the stand-ins: {point:+.4f} [{low:+.4f}, {high:+.4f}]")
        if fresh:
            return word
        timstof = {name: interval(changes(base, other, splits, half))[:3] for name, splits in TIMSTOF_CLASSES.items()}
        for name, (mean, low, high) in timstof.items():
            print(f"  on timsTOF {name:15s} {mean:+.4f} [{low:+.4f}, {high:+.4f}]  ({', '.join(TIMSTOF_CLASSES[name])})")
        if SHARES and timstof and set(timstof) <= set(SHARES):
            print(f"  on timsTOF at the measured shares: {sum(SHARES[name] * row[0] for name, row in timstof.items()):+.4f}")
        gap = instrument_gap(base, other, half)
        if gap is not None:
            print(f"  other instruments less timsTOF on the same molecules: {gap[0]:+.4f} [{gap[1]:+.4f}, {gap[2]:+.4f}]")
        if timstof:
            print(f"  instrument: {'carries' if carries(rows, timstof, gap) else 'DOES NOT CARRY, read it on timsTOF'}")
        if SHARES:
            for name, classes in (("the stand-ins", VERDICT_CLASSES), ("timsTOF", TIMSTOF_CLASSES)):
                low, high = np.percentile(reading(base, other, classes), READING_RANGE)
                print(f"  a board reading if {name} are right: {low:+.4f} to {high:+.4f} (status, decides nothing)")
    return word


def readings_table() -> None:
    """Status only: every board change against the range the molecules' own changes allow it, on each set of stand-ins"""
    for name, classes in (("the stand-ins", VERDICT_CLASSES), ("timsTOF", TIMSTOF_CLASSES)):
        print(f"{name}:\n  {'change':32s} {'board':>7s} {'mean':>8s} {'sd':>7s} {'z':>6s}  range")
        scores, inside = [], 0
        for candidate, base, board, note in ledger.CHANGES:
            simulated = reading(base, candidate, classes)
            low, high = np.percentile(simulated, READING_RANGE)
            scores.append((board - simulated.mean()) / simulated.std())
            inside += low <= board <= high
            print(f"  {base + ' to ' + candidate:32s} {board:+7.3f} {simulated.mean():+8.4f} {simulated.std():7.4f} "
                  f"{scores[-1]:+6.2f}  {low:+.4f} to {high:+.4f}")
        print(f"  rms z {np.sqrt(np.mean(np.square(scores))):.2f}; inside the range {inside} of {len(scores)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--half", choices=("develop", "confirm", "all"), help="develop, or every molecule with --fresh")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--readings", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--matched", action="store_true")
    parser.add_argument("labels", nargs="*")
    args = parser.parse_args()
    if args.controls:
        failed = 0
        for base, other, expected, why in CONTROLS:
            word = judge(base, other, "all", shown=False)
            failed += word not in expected
            print(f"{'ok  ' if word in expected else 'FAIL'} {other} against {base}: {word}, expected {expected}: {why}")
        return 1 if failed else 0
    if args.readings:
        readings_table()
        return 0
    half = args.half or ("all" if args.fresh or args.matched else "develop")
    classes = FRESH_CLASSES if args.fresh else MATCHED_CLASSES if args.matched else None
    for base, other in zip(args.labels[::2], args.labels[1::2]):
        judge(base, other, half, classes=classes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
