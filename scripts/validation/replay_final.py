#!/usr/bin/env python3
"""Replays each molecule's final guesses from a CANDIDATE_DUMP validation run, without pipeline.py or RDKit, and checks the
replay against the run: the same final list, molecule by molecule, and the same reciprocal rank as molecules.parquet.

The steps replayed are main._legacy_guesses' after the fused window (main._dump_windows records what they read):
  1. main._fragment_reranked: each formula's members reordered within the slots it holds, by the fused score
     standardized over the window plus FRAGMENT_RERANK times the standardized fragment score, and, where a column
     speaks, by that weight's formula-z plus each column's weight times its formula-z (the SIMULATORS' scores, then
     CHAIN_RERANK's -chain, then SPECTRAL_LL_RERANK's summed likelihood, then any `extra` column), rounded to 1e-9; the
     vetoed members (ISOMER_VETOES, ISOMER_VETO_ADDUCTS, SPECTRAL_VETO) below the rest; each formula's margin kept.
  2. main._neighbours_yielded (NEIGHBOUR_YIELDS): across a split's molecules, those leading a formula with the same
     structure, all but the one of the largest margin (the first in the split's order on a tie) move it below the
     formula's other members.
  3. The cut to TOP_K, as validation runs it (VALIDATION_DISTINCT is False there; the test's METRIC_DISTINCT, which
     needs RDKit, is not replayed and a split run with it is refused).
  4. main._mass_banded (MASS_BAND): the guesses whose exact mass lies outside the molecule's band below the rest.
  5. main._documented_placed: the external leads, the confident library guesses, the list above, then the other
     library guesses, each key once, at most TOP_K (the run's POOL_ONLY fallback too).
A molecule's reciprocal rank is 1 / the rank of its first guess the metric reads as its answer ("correct", which the
dump recorded with the metric's own functions), 0 when none is.

Usage: python3 scripts/validation/replay_final.py RUN_DIR [RUN_DIR ...] [--extra NAME=WEIGHT ...] [--columns FILE] [--details]
--extra adds a within-formula column of the window rows (or of --columns' file, a parquet or CSV keyed by split,
molecule_id and key) at that weight, and reports the replay's mean reciprocal rank with it beside the base replay's.
"""
import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SOURCES = ("settings", "window", "placed", "molecule", "final")  # the dump's rows the replay reads
STEPS = ("reranked", "yielded", "kept", "banded")  # the window rows' place after each step, as the run recorded it


@dataclass
class Dump:
    """A CANDIDATE_DUMP run's rows the replay reads, and its per-molecule records"""
    settings: dict  # each split's constants, main._dump_settings
    windows: pd.DataFrame
    placed: pd.DataFrame
    molecules: pd.DataFrame
    final: pd.DataFrame
    records: pd.DataFrame  # molecules.parquet


def from_rows(rows: pd.DataFrame, records: pd.DataFrame) -> Dump:
    """The dump of a frame of CANDIDATES rows, in the run's order, and of its molecules.parquet records"""
    settings = {row.split: json.loads(row.settings) for row in rows[rows["source"] == "settings"].itertuples()}

    def part(source: str) -> pd.DataFrame:  # a split's settings row has no molecule, which makes the ids floats
        frame = rows[rows["source"] == source].reset_index(drop=True)
        ids = frame["molecule_id"]
        if ids.dtype.kind == "f" and ids.notna().all() and (ids % 1 == 0).all():
            frame["molecule_id"] = ids.astype(np.int64)
        return frame

    return Dump(settings, part("window"), part("placed"), part("molecule"), part("final"), records)


def load(run_dir: Path | str) -> Dump:
    """The dump of a run directory (candidates.parquet, molecules.parquet), its rows in the run's order"""
    run_dir = Path(run_dir)
    return from_rows(pd.read_parquet(run_dir / "candidates.parquet", filters=[("source", "in", list(SOURCES))]),
                     pd.read_parquet(run_dir / "molecules.parquet"))


def standard(values: np.ndarray) -> np.ndarray:
    """main._fragment_reranked's standardization over the window: population deviation, at least 1e-9"""
    return (values - values.mean()) / max(float(values.std()), 1e-9)


def formula_z(values: np.ndarray) -> np.ndarray:
    """main._formula_z: standardized over the members that have a value, by the sample deviation; 0 elsewhere"""
    known = np.isfinite(values)
    z = np.zeros(len(values))
    if known.sum() > 1:
        spread = float(np.std(values[known], ddof=1))
        if spread > 0:
            z[known] = (values[known] - values[known].mean()) / spread
    return z


def _formula(value) -> str | None:
    return value if isinstance(value, str) else None


def _key(value) -> str | None:
    return value if isinstance(value, str) and value else None


def rerank(window: pd.DataFrame, settings: dict, extra: dict | None = None, terms: dict | None = None
           ) -> tuple[list[int], dict]:
    """main._fragment_reranked over a molecule's window rows (in their place order): the new order, as row positions,
    and each formula's margin, {formula: (its lead's key, the margin)}, for NEIGHBOUR_YIELDS.

    Args:
        window: The molecule's window rows, with "fused", "fragment", "formula", "key", "sim<n>", "chain",
            "spectral_missing", "spectral_ll", "isomer_veto", "adduct_veto" and every `extra` column.
        settings: The split's constants (main._dump_settings).
        extra: Further within-formula columns and their weights, summed after the run's own in their order.
        terms: Filled, if given, with the replay's "weight" and "score" of each row, as the dump records the run's.
    """
    count = len(window)
    if settings.get("ISOMER_RANKER") is not None:
        raise NotImplementedError("ISOMER_RANKER orders the formulas by a model the dump does not replay")
    if count < 2:  # margins are always asked for, so only a window of one is returned as it is
        return list(range(count)), {}
    weights = settings["SIMULATOR_WEIGHTS"]
    spectral = len(weights) > 0  # main passes a side reading dict per SIMULATORS model, empty or not
    weight = standard(window["fused"].to_numpy(float))
    if settings["FRAGMENT_RERANK"]:
        fragments = window["fragment"].to_numpy(float)
        known = np.isfinite(fragments)
        if known.sum() > 1:
            weight[known] += settings["FRAGMENT_RERANK"] * standard(fragments[known])
    formulas = [_formula(value) for value in window["formula"]]
    keys = window["key"].tolist()
    sims = [window[f"sim{number}"].to_numpy(float) for number in range(len(weights))]
    chain = window["chain"].to_numpy(float)
    missing, likelihood = window["spectral_missing"].to_numpy(float), window["spectral_ll"].to_numpy(float)
    isomer, adduct = window["isomer_veto"].to_numpy(bool), window["adduct_veto"].to_numpy(bool)
    extras = [(window[name].to_numpy(float), value) for name, value in (extra or {}).items()]
    order, margins = list(range(count)), {}
    score_of = np.full(count, np.nan)
    for formula in set(formulas) - {None}:
        slots = [index for index, found in enumerate(formulas) if found == formula]
        rank = dict(zip(slots, weight[slots]))
        columns = [(sim[slots], model_weight) for sim, model_weight in zip(sims, weights)]
        if settings["CHAIN_RERANK"] and len(slots) > 1:
            columns.append((-chain[slots], settings["CHAIN_RERANK"]))
        if settings["SPECTRAL_LL_RERANK"] and len(slots) > 1 and spectral:
            columns.append((likelihood[slots], settings["SPECTRAL_LL_RERANK"]))
        columns += [(column[slots], value) for column, value in extras]
        columns = [(column, value) for column, value in columns if np.isfinite(column).sum() > 1]
        if len(slots) > 1 and columns:
            final = formula_z(weight[slots]) + sum(value * formula_z(column) for column, value in columns)
            rank = dict(zip(slots, np.round(final / 1e-9)))
        score_of[slots] = final if len(slots) > 1 and columns else weight[slots]
        members = sorted(slots, key=lambda index: -rank[index])
        if (settings["ISOMER_VETOES"] or settings["ISOMER_VETO_ADDUCTS"] or settings["SPECTRAL_VETO"]) \
                and len(slots) > 1:
            out_of = np.zeros(len(slots), dtype=bool)
            if settings["ISOMER_VETOES"]:
                out_of |= isomer[slots]
            if settings["ISOMER_VETO_ADDUCTS"]:
                out_of |= adduct[slots]
            if settings["SPECTRAL_VETO"] and spectral:
                lesser = missing[slots]
                if np.isfinite(lesser).sum() > 1:
                    out_of |= np.isfinite(lesser) & (lesser > settings["SPECTRAL_VETO_LIMIT"])
            vetoed = {index for index, out in zip(slots, out_of) if out}
            members = [index for index in members if index not in vetoed] + [index for index in members if index in vetoed]
        if len(slots) > 1:
            score = dict(zip(slots, final if columns else formula_z(weight[slots])))
            others = max(float(score[index]) for index in members[1:])
            margins[formula] = (keys[members[0]], float(score[members[0]]) - others)
        for slot, index in zip(slots, members):
            order[slot] = index
    if terms is not None:
        terms.update(weight=weight, score=score_of)
    return order, margins


def neighbours_yielded(lists: dict, margins: dict, formulas: dict) -> dict:
    """main._neighbours_yielded: `lists` each molecule's (SMILES, key) guesses, `margins` its rerank margins, both in
    the split's molecule order, `formulas` each molecule's formula by key"""
    claims = {}
    for molecule_id, found in margins.items():
        for formula, (key, margin) in found.items():
            claims.setdefault((formula, key), []).append((margin, molecule_id))
    yielded = {}
    for (formula, key), holders in claims.items():
        if len(holders) < 2:
            continue
        best = max(holders, key=lambda holder: holder[0])[1]
        for _, molecule_id in holders:
            if molecule_id != best:
                yielded.setdefault(molecule_id, []).append((formula, key))
    out = dict(lists)
    for molecule_id, pairs in yielded.items():
        guesses = list(out[molecule_id])
        for formula, key in pairs:
            slots = [index for index, (_, found) in enumerate(guesses) if formulas[molecule_id].get(found) == formula]
            members = [guesses[index] for index in slots]
            moved = [entry for entry in members if entry[1] != key] + [entry for entry in members if entry[1] == key]
            for slot, entry in zip(slots, moved):
                guesses[slot] = entry
        out[molecule_id] = guesses
    return out


def mass_banded(found: list, outside: dict) -> list:
    """main._mass_banded of a molecule's guesses, `outside` whether each key's exact mass lies outside its band"""
    return [guess for guess in found if not outside.get(guess[1], False)] + \
        [guess for guess in found if outside.get(guess[1], False)]


def documented_placed(external: list, library: list, documented: list, gate: bool, settings: dict) -> list[str]:
    """main._documented_placed: `external` the leads as (SMILES, key), `library` the molecule's own guesses as (SMILES,
    key or None, confident), `documented` the banded list as (SMILES, key), `gate` whether any library match is
    confident"""
    if settings["PUBCHEM_PLACEMENT"] == "gate":
        lead = library if gate else []
    else:  # "confident"
        lead = [guess for guess in library if guess[2]]
    led = {smiles for smiles, _, _ in lead}
    ordered = list(external) + [(smiles, key) for smiles, key, _ in lead] + list(documented)
    ordered += [(smiles, key) for smiles, key, _ in library if smiles not in led]
    placed, seen = [], set()
    for smiles, key in ordered:
        key = key or smiles
        if key not in seen:
            seen.add(key)
            placed.append(smiles)
    placed = placed[:settings["TOP_K"]]
    return (placed or ["CCO"]) if settings.get("POOL_ONLY") else placed


def replay_split(dump: Dump, split: str, extra: dict | None = None, drift: dict | None = None) -> dict:
    """Each molecule of a split replayed: {molecule_id: {"reranked", "yielded", "kept", "banded": its keys after each
    step, "final": its final SMILES}}, molecules in the split's order; `drift`, if given, filled with the largest
    difference between the replay's window weight and formula score and the run's (the dump's "weight", "score")"""
    settings = dump.settings[split]
    if settings["METRIC_DISTINCT"]:
        raise NotImplementedError(f"{split} ran METRIC_DISTINCT, whose tautomer identities the replay lacks")
    if not settings["PUBCHEM"] or not settings["FPNET"]:
        raise NotImplementedError(f"{split} ran without the fused windows the dump records")
    molecules = dump.molecules[dump.molecules["split"] == split].sort_values("order")
    windows = {molecule_id: frame.sort_values("place").reset_index(drop=True) for molecule_id, frame in
               dump.windows[dump.windows["split"] == split].groupby("molecule_id", sort=False)}
    placed = {molecule_id: frame for molecule_id, frame in
              dump.placed[dump.placed["split"] == split].groupby("molecule_id", sort=False)}
    reranked, margins, formulas = {}, {}, {}
    for molecule_id in molecules["molecule_id"]:
        window = windows.get(molecule_id, pd.DataFrame(columns=["smiles", "key", "formula"]))
        terms = {}
        order, margins[molecule_id] = rerank(window, settings, extra, terms) if len(window) else ([], {})
        if drift is not None and terms and "weight" in window:
            for name in ("weight", "score"):
                gap = np.abs(terms[name] - window[name].to_numpy(float))
                drift[name] = max(drift.get(name, 0.0), float(np.nanmax(gap)) if np.isfinite(gap).any() else 0.0)
        reranked[molecule_id] = [(window["smiles"].iat[index], window["key"].iat[index]) for index in order]
        formulas[molecule_id] = dict(zip(window["key"], map(_formula, window["formula"])))
    yielded = neighbours_yielded(reranked, margins, formulas) if settings["NEIGHBOUR_YIELDS"] else reranked
    kept = {molecule_id: found[:settings["TOP_K"]] for molecule_id, found in yielded.items()}
    out = {}
    for molecule in molecules.itertuples():
        molecule_id, window = molecule.molecule_id, windows.get(molecule.molecule_id)
        outside = {}
        if window is not None and np.isfinite(molecule.band_mass):
            errors = window["band_error"].to_numpy(float)
            outside = {key: bool(np.isfinite(error) and not molecule.band_low <= error <= molecule.band_high)
                       for key, error in zip(window["key"], errors)}
        banded = mass_banded(kept[molecule_id], outside)
        rows = placed.get(molecule_id)
        external, library = [], []
        if rows is not None:
            rows = rows.sort_values("rank")
            external = [(row.smiles, _key(row.key)) for row in rows[rows["part"] == "external"].itertuples()]
            library = [(row.smiles, _key(row.key), bool(row.confident))
                       for row in rows[rows["part"] == "library"].itertuples()]
        out[molecule_id] = {"reranked": [key for _, key in reranked[molecule_id]],
                            "yielded": [key for _, key in yielded[molecule_id]],
                            "kept": [key for _, key in kept[molecule_id]], "banded": [key for _, key in banded],
                            "final": documented_placed(external, library, banded, bool(molecule.gate), settings)}
    return out


def reciprocal_rank(final: list[str], correct: dict) -> float:
    """1 / the rank of the first guess the metric reads as the answer, 0 if none is"""
    return next((1.0 / rank for rank, smiles in enumerate(final, 1) if correct.get(smiles, False)), 0.0)


def _correct(dump: Dump, split: str) -> dict:
    """Each molecule's metric reading of every SMILES the dump holds for it: {molecule_id: {SMILES: correct}}"""
    rows = pd.concat([frame[frame["split"] == split][["molecule_id", "smiles", "correct"]]
                      for frame in (dump.windows, dump.placed, dump.final)])
    return {molecule_id: dict(zip(frame["smiles"], frame["correct"].eq(True)))  # a row without one is not
            for molecule_id, frame in rows.groupby("molecule_id", sort=False)}


def _recorded(dump: Dump, split: str) -> dict:
    """Each molecule's places after each step and final list as the run recorded them"""
    windows = dump.windows[dump.windows["split"] == split]
    out = {}
    for molecule_id, frame in windows.groupby("molecule_id", sort=False):
        out[molecule_id] = {step: frame.dropna(subset=[step]).sort_values(step)["key"].tolist() for step in STEPS}
    for molecule_id, frame in dump.final[dump.final["split"] == split].groupby("molecule_id", sort=False):
        out.setdefault(molecule_id, {step: [] for step in STEPS})["final"] = frame.sort_values("rank")["smiles"].tolist()
    return out


def check(dump: Dump, extra: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The replay against the run, per split, and the molecules where they differ, with the first step that differs.

    Returns:
        Per split: its molecules, how many the replay's final list matches the dumped one for, how many its reciprocal
        rank matches molecules.parquet's for (and the dumped final list's, which checks the dump's metric reading),
        how many molecules molecules.parquet holds and how many of those the dump has no molecule row for,
        the mean reciprocal rank of the replay and of molecules.parquet (with `extra`, the replay with the extra
        columns' mean too), and the largest difference between the replay's window weights and formula scores and the
        run's ("weight_drift", "score_drift"; on the base replay). And per differing molecule: its split, id, first
        differing step and reciprocal ranks.
    """
    summary, differing = [], []
    records = dump.records.set_index(["split", "molecule"])["reciprocal_rank"]
    for split in dump.settings:
        drift = {}
        replayed, recorded, correct = replay_split(dump, split, drift=drift), _recorded(dump, split), _correct(dump, split)
        tried = replay_split(dump, split, extra) if extra else None
        counts = dict(molecules=0, final_match=0, rr_match=0, dumped_rr_match=0)
        totals = dict(replay=0.0, recorded=0.0, extra=0.0)
        for molecule_id, found in replayed.items():
            known = recorded.get(molecule_id, {})
            rr = reciprocal_rank(found["final"], correct.get(molecule_id, {}))
            dumped = reciprocal_rank(known.get("final", []), correct.get(molecule_id, {}))
            truth = float(records.get((split, molecule_id), np.nan))
            counts["molecules"] += 1
            counts["final_match"] += found["final"] == known.get("final")
            counts["rr_match"] += rr == truth
            counts["dumped_rr_match"] += dumped == truth
            totals["replay"] += rr
            totals["recorded"] += truth if np.isfinite(truth) else 0.0
            if tried is not None:
                totals["extra"] += reciprocal_rank(tried[molecule_id]["final"], correct.get(molecule_id, {}))
            if found["final"] != known.get("final") or rr != truth:
                step = next((step for step in (*STEPS, "final") if found[step] != known.get(step)), "none")
                differing.append(dict(split=split, molecule_id=molecule_id, first_step=step, replay_rr=rr,
                                      recorded_rr=truth, dumped_rr=dumped))
        count = max(counts["molecules"], 1)
        listed = set(dump.records.loc[dump.records["split"] == split, "molecule"])
        counts["records"] = len(listed)  # molecules.parquet's molecules of the split, each of which the dump must hold
        counts["unreplayed"] = len(listed - set(replayed))
        summary.append(dict(split=split, **counts, mrr_replay=round(totals["replay"] / count, 6),
                            mrr_recorded=round(totals["recorded"] / count, 6),
                            **({"mrr_extra": round(totals["extra"] / count, 6)} if extra else {}),
                            weight_drift=drift.get("weight", 0.0), score_drift=drift.get("score", 0.0)))
    return pd.DataFrame(summary), pd.DataFrame(differing)


def with_columns(dump: Dump, path: Path) -> Dump:
    """The dump with a file's further window columns (keyed by split, molecule_id and key) joined to its window rows"""
    extra = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    windows = dump.windows.merge(extra, on=["split", "molecule_id", "key"], how="left", validate="one_to_one")
    return Dump(dump.settings, windows, dump.placed, dump.molecules, dump.final, dump.records)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+", type=Path, metavar="RUN_DIR")
    parser.add_argument("--extra", action="append", default=[], metavar="NAME=WEIGHT",
                        help="a within-formula column of the window rows and its weight")
    parser.add_argument("--columns", type=Path, help="a parquet or CSV of further columns, by split, molecule_id, key")
    parser.add_argument("--details", action="store_true", help="list every molecule where the replay differs")
    args = parser.parse_args(argv)
    extra = {name: float(value) for name, _, value in (item.partition("=") for item in args.extra)} or None
    failed = False
    for run in args.runs:
        dump = load(run)
        if args.columns:
            dump = with_columns(dump, args.columns)
        summary, differing = check(dump, extra)
        print(f"== {run}")
        print(summary.to_string(index=False))
        if len(differing):
            failed = True
            print(f"{len(differing)} molecules differ; first differing step:",
                  differing["first_step"].value_counts().to_dict())
            if args.details:
                print(differing.to_string(index=False))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
