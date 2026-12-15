#!/usr/bin/env python3
"""Neutral-loss rules as a filter of a formula's isomers, judged as the formula lists were: how often a rule keeps the
answer against how many of its isomers it removes (the user's goal of 18 Nov: "a benchmark to remove the isomers").

A rule fires on a molecule when its loss leaves the precursor at a relative intensity of at least t in some spectrum
of the rule's ion mode; it then keeps the formula's members that hold the rule's group and demotes the rest. Read:
  on train (structures drawn as isomer_features draws them, the panel's answers and window members left out): the
    rule's precision, P(group | the loss seen at t), and how often it fires, per mode and t;
  on the panel's windows (turhantas/casmi26-simdump): per split, how often it fires, the answer kept when it fires,
    the share of the formula's members it demotes, and main's order replayed with every demoted member moved below
    the kept ones within its formula's slots (alone, and every strong rule together).

Usage (Kaggle, CPU): python3 scripts/kaggle/job_on_kaggle.py --kernel turhantas/casmi26-job-isofilter
    --dataset turhantas/casmi26-simdump --only scripts/studies/isomer_taxonomy.py --only scripts/studies/isomer_features.py
    --only scripts/studies/isomer_rule_filter.py scripts/studies/isomer_rule_filter.py
Writes job/isomer_rule_filter.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isomer_features as feat  # noqa: E402
import isomer_taxonomy as tax  # noqa: E402

OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output/isofilter")
LEVELS = (0.01, 0.05, 0.2, 0.5)
STRONG = ["O-hexoside", "O-deoxyhexoside", "O-pentoside", "O-glucuronide", "hexose-deoxyhexose chain",
          "dihexose chain", "C-glycoside", "carboxylic acid", "aryl methoxy", "alkyl methoxy or methyl ester",
          "acetyl ester", "sulfate", "phosphate", "primary amine", "prenyl", "dimethylamino", "trimethylammonium",
          "S-methyl", "galloyl ester", "caffeoyl ester", "coumaroyl ester", "feruloyl ester"]
RULES = [(r, name, modes, losses) for r, (name, modes, losses) in enumerate(feat.NL_RULES) if name in STRONG]
LOSS_INDEX = {name: i for i, name in enumerate(feat.LOSS_NAMES)}


def stamp(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def loss_intensity(spectra: list) -> np.ndarray:
    """The strongest peak at each LOSSES mass below the precursor, over a mode's spectra"""
    best = np.zeros(len(feat.LOSS_NAMES))
    for mz, intensity, adduct, mode, precursor, *_ in spectra:
        order = np.argsort(mz)
        best = np.maximum(best, feat.observed(precursor - feat.LOSS_MASSES, mz[order], intensity[order]))
    return best


def applies(modes: str, negative: bool) -> bool:
    return modes == "both" or (modes == "negative") == negative


def fired(intensities: dict, losses: list, modes: str, level: float) -> bool:
    return any(applies(modes, negative) and max(values[LOSS_INDEX[l]] for l in losses) >= level
               for negative, values in intensities.items())


def train_precision(meta: pd.DataFrame, excluded: set, report: dict) -> None:
    rng = np.random.default_rng(feat.SEED)
    frame = meta[meta["ingest_lib"].isin(feat.TRAIN_LIBRARIES) & ~meta["inchikey14"].isin(excluded) &
                 meta["adduct"].isin(feat.TEST_ADDUCTS) & meta["normalized_smiles"].notna()]
    chosen = []
    for library, rows in frame.groupby("ingest_lib"):
        keys = rows["inchikey14"].unique()
        rng.shuffle(keys)
        chosen.append(rows[rows["inchikey14"].isin(set(keys[:feat.TRAIN_LIBRARIES[library]]))])
    frame = pd.concat(chosen)
    peaks = tax.read_peaks(frame["row"].to_numpy())
    spectra = feat.spectra_by_key(frame, peaks)
    smiles_of = frame.groupby(["ingest_lib", "inchikey14"])["normalized_smiles"].first().to_dict()
    flags = {s: feat.rule_flags(s) for s in sorted(set(smiles_of.values()))}
    counts = {}
    for (library, key), group in spectra.items():
        flag = flags.get(smiles_of[(library, key)])
        if flag is None:
            continue
        intensities = {negative: loss_intensity(s) for negative, s in feat.mode_groups(group).items()}
        for r, name, modes, losses in RULES:
            if not any(applies(modes, negative) for negative in intensities):
                continue
            for level in LEVELS:
                cell = counts.setdefault((f"{name} -> {'/'.join(losses)} [{modes}]", level), [0, 0, 0])
                cell[0] += 1
                if fired(intensities, losses, modes, level):
                    cell[1] += 1
                    cell[2] += int(flag[0][r])
    report["train"] = [{"rule": rule, "level": level, "groups": n, "fires": round(f / n, 4),
                        "precision": round(k / f, 3) if f else None, "fired": f}
                       for (rule, level), (n, f, k) in sorted(counts.items())]
    stamp(f"train precision: {json.dumps(report['train'])[:3000]}")


def panel(meta: pd.DataFrame, report: dict) -> None:
    run = tax.located("candidates.parquet")
    molecules = pd.read_parquet(run / "molecules.parquet")
    window = pq.read_table(run / "candidates.parquet", filters=[("source", "=", "window")]).to_pandas()
    window = window[window["split"].isin(tax.PANEL_SPLITS)]
    panel_rows = meta[meta["ingest_lib"] == "enveda-np-examples"]
    answers = panel_rows.groupby("inchikey14")["normalized_smiles"].first()
    peaks = tax.read_peaks(panel_rows["row"].to_numpy())
    spectra = {key: s for (library, key), s in feat.spectra_by_key(panel_rows, peaks).items()}
    plans, needed = [], []
    for split in tax.PANEL_SPLITS:
        for molecule, answer_key in zip(molecules.loc[molecules["split"] == split, "molecule"],
                                        molecules.loc[molecules["split"] == split, "inchikey14"]):
            rows = window[(window["split"] == split) & (window["molecule_id"] == molecule)].sort_values("reranked")
            answer = answers.get(answer_key)
            if answer is None or rows.empty:
                continue
            plans.append((split, answer_key, answer, rows.reset_index(drop=True)))
            needed.append(answer)
            needed.extend(rows["smiles"].tolist())
    keys = tax.keyed(needed)
    flags = {s: feat.rule_flags(s) for s in sorted(set(needed))}
    stamp(f"panel: {len(plans)} windows, {len(flags):,} structures flagged")
    summary = {}
    for level in LEVELS:
        for label, rules in [(f"{name} -> {'/'.join(losses)} [{modes}]", [(r, name, modes, losses)])
                             for r, name, modes, losses in RULES] + [("every strong rule", RULES)]:
            per_split = {}
            for split, answer_key, answer, rows in plans:
                target = keys.get(answer)
                is_answer = np.array([keys.get(s) == target for s in rows["smiles"]])
                if not is_answer.any():
                    continue
                formula = rows["formula"].iloc[int(np.flatnonzero(is_answer)[0])]
                mates = (rows["formula"] == formula).to_numpy()
                intensities = {negative: loss_intensity(s) for negative, s in
                               feat.mode_groups(spectra.get(answer_key, [])).items()}
                demoted = np.zeros(len(rows), dtype=bool)
                fires = False
                for r, name, modes, losses in rules:
                    if not fired(intensities, losses, modes, level):
                        continue
                    holds = np.array([flags.get(s) is not None and bool(flags[s][0][r]) for s in rows["smiles"]])
                    if not (holds & mates).any():
                        continue  # no member holds the group: the rule says nothing among these isomers
                    fires = True
                    demoted |= mates & ~holds
                entry = per_split.setdefault(split, {"windows": 0, "fires": 0, "answer_kept": 0, "cut": [],
                                                     "rr_before": [], "rr_after": []})
                entry["windows"] += 1
                first = int(np.flatnonzero(is_answer)[0])
                before = 1.0 / (first + 1) if first < 25 else 0.0
                order = np.arange(len(rows))
                if fires:
                    entry["fires"] += 1
                    entry["answer_kept"] += int(not demoted[is_answer].all())
                    entry["cut"].append(float(demoted[mates].mean()))
                    slots = np.flatnonzero(mates)
                    members = slots[np.argsort(demoted[slots], kind="stable")]  # kept first, each in main's order
                    order = order.copy()
                    order[slots] = members
                flags_in_order = is_answer[order]
                hit = int(np.flatnonzero(flags_in_order)[0])
                entry["rr_before"].append(before)
                entry["rr_after"].append(1.0 / (hit + 1) if hit < 25 else 0.0)
            summary[f"{label} @ {level}"] = {
                split: {"windows": e["windows"], "fires": e["fires"],
                        "answer_kept_when_fired": round(e["answer_kept"] / e["fires"], 3) if e["fires"] else None,
                        "members_cut_when_fired": round(float(np.mean(e["cut"])), 3) if e["cut"] else None,
                        "mrr_change": round(float(np.mean(e["rr_after"]) - np.mean(e["rr_before"])), 4),
                        "up": int(np.sum(np.array(e["rr_after"]) > np.array(e["rr_before"]) + 1e-9)),
                        "down": int(np.sum(np.array(e["rr_after"]) < np.array(e["rr_before"]) - 1e-9))}
                for split, e in per_split.items()}
    report["panel"] = summary
    for label, value in summary.items():
        if label.startswith("every strong rule") or any(v["fires"] for v in value.values()):
            stamp(f"{label}: {json.dumps(value)}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    meta = tax.read_meta()
    run = tax.located("candidates.parquet")
    window = pq.read_table(run / "candidates.parquet", columns=["split", "source", "key"],
                           filters=[("source", "=", "window")]).to_pandas()
    excluded = set(meta.loc[meta["ingest_lib"] == "enveda-np-examples", "inchikey14"]) | set(window["key"].astype(str))
    train_precision(meta, excluded, report)
    (OUT / "isomer_rule_filter.json").write_text(json.dumps(report, indent=1, default=str))
    panel(meta, report)
    (OUT / "isomer_rule_filter.json").write_text(json.dumps(report, indent=1, default=str))
    stamp("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
