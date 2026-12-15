#!/usr/bin/env python3
"""Test-set isomer neighbours as information about isomers (the user's goal of 19 Nov, its second half;
docs/isomer-spectral-veto.md): molecules of one test set that share a formula are different structures (each test
molecule is one compound), so a structure one molecule claims with confidence is likely a wrong isomer for its
isomeric neighbour, however well it fits the neighbour's spectrum.

Read: (1) on the visible test (test.parquet, the placeholder of 400 enveda-180 molecules that the hidden test replaces at
scoring: precursor m/z and adduct only), how many molecules share a neutral mass (within 3 ppm, the median over their spectra) with another; (2) on the panel's splits
(turhantas/casmi26-simdump: its 250 molecules play a test set) and the development splits (turhantas/casmi26-devsim),
how many molecules share their answer's formula with another, how often the neighbour's answer is ranked above the
molecule's own answer in its window (the collisions this rule could fix), and the rule replayed in main's order: where
two molecules of one formula lead with the same structure, the one whose lead is less confident (its within-formula
margin of main's re-rank score: fused z beside the simulators, as main's re-rank) moves it below its formula's
others; molecules up and down and MRR change.

Usage (Kaggle, CPU): python3 scripts/kaggle/job_on_kaggle.py --kernel turhantas/casmi26-job-neighbours
    --dataset turhantas/casmi26-simdump --dataset turhantas/casmi26-devsim --only scripts/studies/isomer_taxonomy.py
    --only scripts/studies/isomer_features.py --only scripts/studies/isomer_class_rules.py --only scripts/studies/isomer_test_neighbours.py
    scripts/studies/isomer_test_neighbours.py
Writes job/isomer_test_neighbours.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isomer_class_rules as rules  # noqa: E402
import isomer_features as feat  # noqa: E402
import isomer_taxonomy as tax  # noqa: E402

RDLogger.DisableLog("rdApp.*")
OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output/neighbours")
TEST = Path("data/raw/test.parquet")
PPM = 3.0
PROTON, H2O = 1.00727646677, 18.0105646863
RULES = {  # which of a neighbour's leads a molecule moves below its formula's other members: claims(neighbour, own)
    "U1 same lead, the less confident yields": lambda o, s: o["lead_key"] == s["lead_key"] and o["margin"] > s["margin"],
    "U2 any lead claimed more confidently": lambda o, s: o["margin"] > s["margin"],
    **{f"U3 any lead claimed at margin {m}": (lambda m: lambda o, s: o["margin"] > m)(m) for m in (0.5, 1.0, 2.0, 3.0)},
}
ADDUCT_SHIFT = {  # the neutral mass is m/z minus this
    "[M+H]+": PROTON, "[M-H2O+H]+": PROTON - H2O, "[M-2H2O+H]+": PROTON - 2 * H2O, "[M+NH4]+": 18.03382555,
    "[M+Na]+": 22.98922072, "[M+K]+": 38.96315790, "[M-H]-": -PROTON, "[M-H2O-H]-": -PROTON - H2O,
    "[M+CH2O2-H]-": 44.99820286, "[M+Cl]-": 34.96940126,
}


def stamp(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def clusters(masses: pd.Series) -> list:
    """Groups of ids whose masses chain within PPM of their neighbour"""
    ordered = masses.sort_values()
    groups, current = [], [ordered.index[0]]
    for previous, (index, mass) in zip(ordered.to_numpy()[:-1], list(ordered.items())[1:]):
        if (mass - previous) / mass * 1e6 <= PPM:
            current.append(index)
        else:
            groups.append(current)
            current = [index]
    groups.append(current)
    return [g for g in groups if len(g) > 1]


def hidden_test(report: dict) -> None:
    if not TEST.exists():
        report["test"] = "no test.parquet"
        return
    test = pq.read_table(TEST, columns=["molecule_id", "precursor_mz", "adduct"]).to_pandas()
    shift = test["adduct"].astype(str).map(ADDUCT_SHIFT)
    test = test[shift.notna()].assign(mass=test["precursor_mz"] - shift[shift.notna()])
    masses = test.groupby("molecule_id")["mass"].median()
    found = clusters(masses)
    sizes = pd.Series([len(g) for g in found]).value_counts().sort_index().to_dict() if found else {}
    report["visible_test"] = {"molecules": int(len(masses)), "in_shared_mass_groups": int(sum(len(g) for g in found)),
                      "groups_by_size": {int(k): int(v) for k, v in sizes.items()}}
    stamp(f"visible test (placeholder): {json.dumps(report['visible_test'])}")


def formula(smiles: str):
    molecule = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return rdMolDescriptors.CalcMolFormula(molecule) if molecule is not None else None


def final_scores(rows: pd.DataFrame, mates: np.ndarray) -> np.ndarray:
    """main's within-formula re-rank score of the formula's members (feat.replay's arithmetic)"""
    weight = feat.z(rows["fused"].to_numpy(float))
    fragments = rows["fragment"].to_numpy(float)
    if np.isfinite(fragments).sum() > 1:
        known = np.isfinite(fragments)
        weight[known] += 0.5 * feat.z(fragments[known])
    slots = np.flatnonzero(mates)
    final = feat.z(weight[slots], ddof=1)
    for column in ("sim0", "sim1"):
        values = rows[column].to_numpy(float)[slots]
        if np.isfinite(values).sum() > 1:
            final = final + feat.z(values, ddof=1)
    return final


def evaluate(meta: pd.DataFrame, name: str, splits: list, panel: bool, report: dict) -> None:
    run = rules.located_run(name)
    molecules = pd.read_parquet(run / "molecules.parquet")
    window = pq.read_table(run / "candidates.parquet", filters=[("source", "=", "window")]).to_pandas()
    window = window[window["split"].isin(splits)]
    groups = {key: rows for key, rows in window.groupby(["split", "molecule_id"])}
    source = meta[meta["ingest_lib"] == "enveda-np-examples"] if panel else meta
    answers = source[source["inchikey14"].isin(set(molecules["inchikey14"]))].groupby("inchikey14")[
        "normalized_smiles"].first().to_dict()
    formula_of = {key: formula(smiles) for key, smiles in answers.items()}
    counted = pd.Series(formula_of).dropna().value_counts()
    sharing = {key for key, form in formula_of.items() if form is not None and counted.get(form, 0) > 1}
    molecule_ids = set(molecules.loc[molecules["inchikey14"].isin(sharing), "molecule"])
    needed = list(answers.values()) + window.loc[window["molecule_id"].isin(molecule_ids), "smiles"].dropna().tolist()
    keys = tax.keyed(needed)
    stamp(f"{name}: {len(sharing)} answers share a formula with another, {len(keys):,} structures keyed")
    answer_metric = {key: keys.get(smiles) for key, smiles in answers.items()}
    summary = {}
    for split in splits:
        chosen = molecules[molecules["split"] == split]
        by_formula = chosen.assign(formula=chosen["inchikey14"].map(formula_of)).dropna(subset=["formula"])
        shared = by_formula[by_formula.groupby("formula")["molecule"].transform("size") > 1]
        state = {}
        for molecule, key, form in zip(shared["molecule"], shared["inchikey14"], shared["formula"]):
            rows = groups.get((split, molecule))
            if rows is None:
                continue
            rows = rows.sort_values("reranked", kind="stable").reset_index(drop=True)
            target = answer_metric.get(key)
            member_keys = np.array([keys.get(s) for s in rows["smiles"]], dtype=object)
            is_answer = member_keys == target
            mates = (rows["formula"] == form).to_numpy()
            if not mates.any():
                continue
            order = np.array(feat.replay(rows, {}))
            lead = next((i for i in order if mates[i]), None)
            final = final_scores(rows, mates)
            ranked = np.sort(final)[::-1]
            margin = float(ranked[0] - ranked[1]) if len(ranked) > 1 else np.inf
            state[molecule] = {"key": key, "formula": form, "rows": rows, "order": order, "is_answer": is_answer,
                               "mates": mates, "member_keys": member_keys, "lead_key": member_keys[lead],
                               "lead": lead, "margin": margin}
        collisions = 0
        by_group = {}
        for molecule, s in state.items():
            by_group.setdefault(s["formula"], []).append(molecule)
        rule_changes = {rule: [] for rule in RULES}
        for form, members in by_group.items():
            for molecule in members:
                s = state[molecule]
                answer_place = min((int(np.flatnonzero(s["order"] == i)[0]) for i in np.flatnonzero(s["is_answer"])),
                                   default=None)
                for other in members:
                    if other == molecule:
                        continue
                    neighbour = answer_metric.get(state[other]["key"])
                    places = [int(np.flatnonzero(s["order"] == i)[0]) for i in np.flatnonzero(s["member_keys"] == neighbour)]
                    if places and answer_place is not None and min(places) < answer_place:
                        collisions += 1
                        break
                for rule, claims in RULES.items():
                    demoted = np.zeros(len(s["rows"]), bool)
                    for other in members:
                        if other != molecule and claims(state[other], s):
                            demoted |= s["member_keys"] == state[other]["lead_key"]
                    demoted &= s["mates"]
                    if demoted.any() and s["is_answer"].any():
                        rule_changes[rule].append(rules.outcome(rules.demote(s["order"], s["mates"], demoted),
                                                                s["is_answer"]) - rules.outcome(s["order"], s["is_answer"]))
                    else:
                        rule_changes[rule].append(0.0)
        summary[split] = {"molecules": int(len(chosen)), "sharing_a_formula": int(len(shared)),
                          "read": int(len(state)), "neighbour_answer_above_own": collisions}
        for rule, changes in rule_changes.items():
            changes = np.array(changes) if changes else np.zeros(1)
            summary[split][rule] = {"mrr_change_over_split": round(float(changes.sum() / max(len(chosen), 1)), 4),
                                    "up": int((changes > 1e-9).sum()), "down": int((changes < -1e-9).sum())}
        stamp(f"{name} {split}: {json.dumps(summary[split])}")
    report[name] = summary


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "ppm": PPM}
    hidden_test(report)
    meta = tax.read_meta()
    for part in (lambda: evaluate(meta, "casmi26-simdump", tax.PANEL_SPLITS, True, report),
                 lambda: evaluate(meta, "casmi26-devsim", ["dnovel", "drecord", "doutside"], False, report)):
        try:
            part()
        except Exception as error:  # a failed part is reported, and the other still runs
            import traceback
            traceback.print_exc()
            report.setdefault("errors", []).append(repr(error))
        (OUT / "isomer_test_neighbours.json").write_text(json.dumps(report, indent=1, default=str))
    stamp("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
