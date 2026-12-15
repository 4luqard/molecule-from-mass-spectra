#!/usr/bin/env python3
"""Adduct-pattern vetoes for isomers (the user's goal of 19 Nov, its second half: remove wrong isomers with the other
information we hold; docs/isomer-spectral-veto.md). Which of the test's ten adducts a molecule was measured as is a
fact about its structure the spectra's peaks do not carry, and some patterns are first principles:

  A1  a [M-H]- (or [M-H2O-H]-) ion needs a hydrogen to lose: an O-H, S-H or an acidic N-H (amide, sulfonamide,
      aromatic or anilinic N-H)
  A2  a [M-H2O+H]+ precursor (water lost in the source) needs a hydroxyl that leaves as water: an aliphatic O-H or a
      carboxylic acid's
  A3  a [M-2H2O+H]+ precursor needs two of them
  A4  cation adducts ([M+NH4]+, [M+Na]+, [M+K]+) and no [M+H]+: no strongly basic nitrogen (an aliphatic amine, an
      amidine or a guanidine would take the proton)
  A5  anion adducts ([M+CH2O2-H]-, [M+Cl]-) and no [M-H]-: no strong acid (a carboxylic, sulfuric or phosphoric O-H
      would lose its proton instead)

Each rule demotes a formula's members that break its requirement below the others (only where some member meets
it). Read: (1) its precision on train, per library (the share of structures whose adduct pattern triggers the rule
that meet the requirement; enveda-180 is the test's own instrument and pipeline); (2) how often its trigger occurs
on the hidden test's molecules (test.parquet's adducts: no labels); (3) as a filter in main's replayed order on the
panel's splits (turhantas/casmi26-simdump; the panel's adducts are Enveda's, as the test's) and, flagged, on the
development splits (turhantas/casmi26-devsim; other libraries' adduct conventions): molecules up and down, MRR change,
answers kept where it fires.

Usage (Kaggle, CPU): python3 scripts/kaggle/job_on_kaggle.py --kernel turhantas/casmi26-job-adductveto
    --dataset turhantas/casmi26-simdump --dataset turhantas/casmi26-devsim --only scripts/studies/isomer_taxonomy.py
    --only scripts/studies/isomer_features.py --only scripts/studies/isomer_class_rules.py --only scripts/studies/isomer_adduct_veto.py
    scripts/studies/isomer_adduct_veto.py
Writes job/isomer_adduct_veto.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isomer_class_rules as rules  # noqa: E402
import isomer_features as feat  # noqa: E402
import isomer_taxonomy as tax  # noqa: E402

RDLogger.DisableLog("rdApp.*")
OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output/adductveto")
TEST = Path("data/raw/test.parquet")
LEAVING_OH = ["[OX2H1][CX4]", "[OX2H1][CX3]=O"]
GROUPS = {  # name: (SMARTS, the distinct first atoms needed)
    "acid_h": (["[OX2H1]", "[SX2H1]", "[nH]", "[NX3;H1,H2][CX3]=[OX1,SX1]", "[NX3;H1,H2][SX4](=O)=O", "[NX3;H1,H2]c"], 1),
    "leaving_oh": (LEAVING_OH, 1),
    "two_leaving_oh": (LEAVING_OH, 2),
    "basic_n": (["[NX3;!$(N[#6]=[O,S,N]);!$(N-a);!$(N=*);!$(N-[SX4,N,O])]", "[NX3][CX3]=[NX2]"], 1),
    "strong_acid": (["[CX3](=O)[OX2H1]", "[SX4](=O)(=O)[OX2H1]", "[PX4](=O)[OX2H1]"], 1),
}
CATIONS = {"[M+NH4]+", "[M+Na]+", "[M+K]+"}
ANIONS = {"[M+CH2O2-H]-", "[M+Cl]-"}
RULES = {  # name: (trigger on a molecule's adduct set, the group, whether members must hold it (True) or lack it)
    "A1": (lambda a: "[M-H]-" in a or "[M-H2O-H]-" in a, "acid_h", True),
    "A2": (lambda a: "[M-H2O+H]+" in a, "leaving_oh", True),
    "A3": (lambda a: "[M-2H2O+H]+" in a, "two_leaving_oh", True),
    "A4": (lambda a: bool(a & CATIONS) and "[M+H]+" not in a, "basic_n", False),
    "A5": (lambda a: bool(a & ANIONS) and "[M-H]-" not in a, "strong_acid", False),
    "A1t": (lambda a: "[M-H]-" in a or "[M-H2O-H]-" in a, "acid_h_tautomer", True),
}
_dicarbonyl_ch = Chem.MolFromSmarts("[CX4;H1,H2]([CX3]=[OX1])[CX3]=[OX1]")
_tautomers = None
PRECISION_LIBRARIES = {"enveda-180": 40000, "enveda-np-examples": None, "gnps": 15000, "riken": 15000,
                       "massbank": 10000, "mona": 10000, "msdial": 10000, "pluskal_ms2": 10000}
_patterns = {name: [Chem.MolFromSmarts(s) for s in smarts] for name, (smarts, _) in GROUPS.items()}


def stamp(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def holds(smiles: str):
    """{group: whether the structure holds it}, or None for a SMILES RDKit cannot read"""
    molecule = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if molecule is None:
        return None
    out = {}
    for name, (_, needed) in GROUPS.items():
        atoms = {match[0] for pattern in _patterns[name] for match in molecule.GetSubstructMatches(pattern)}
        out[name] = len(atoms) >= needed
    out["acid_h_tautomer"] = out["acid_h"] or molecule.HasSubstructMatch(_dicarbonyl_ch) or tautomer_acid_h(molecule)
    return out


def tautomer_acid_h(molecule) -> bool:
    """Whether any of RDKit's tautomers of the structure holds an acidic hydrogen (A1's group)"""
    global _tautomers
    if _tautomers is None:
        from rdkit.Chem.MolStandardize import rdMolStandardize
        _tautomers = rdMolStandardize.TautomerEnumerator()
        _tautomers.SetMaxTautomers(64)
    try:
        for tautomer in _tautomers.Enumerate(molecule):
            if any(tautomer.HasSubstructMatch(p) for p in _patterns["acid_h"]):
                return True
    except (ValueError, RuntimeError):
        return False
    return False


def holds_many(smiles: list) -> dict:
    from multiprocessing import Pool
    unique = sorted({s for s in smiles if isinstance(s, str)})
    with Pool(4) as pool:
        found = pool.map(holds, unique, chunksize=64)
    return dict(zip(unique, found))


def adduct_sets(frame: pd.DataFrame, by: str) -> dict:
    return {key: set(group["adduct"].astype(str)) for key, group in frame.groupby(by)}


def precision(meta: pd.DataFrame, excluded: set, report: dict) -> None:
    """Per library: structures whose adduct pattern triggers each rule, and the share meeting its requirement"""
    out = {}
    generator = np.random.default_rng(13)
    for library, cap in PRECISION_LIBRARIES.items():
        rows = meta[(meta["ingest_lib"] == library) & ~meta["inchikey14"].isin(excluded)]
        keys = rows["inchikey14"].unique()
        if cap and len(keys) > cap:
            keys = generator.choice(keys, cap, replace=False)
            rows = rows[rows["inchikey14"].isin(set(keys))]
        sets = adduct_sets(rows, "inchikey14")
        smiles = rows.groupby("inchikey14")["normalized_smiles"].first()
        found = holds_many(smiles.tolist())
        out[library] = {"structures": len(sets)}
        for rule, (trigger, group, wanted) in RULES.items():
            fired = [k for k, a in sets.items() if trigger(a) and found.get(smiles.get(k)) is not None]
            met = [found[smiles[k]][group] == wanted for k in fired]
            base = [found[s][group] == wanted for s in smiles if found.get(s) is not None]
            out[library][rule] = {"fired": len(fired), "precision": round(float(np.mean(met)), 4) if met else None,
                                  "base_rate": round(float(np.mean(base)), 4) if base else None}
        stamp(f"precision {library}: {json.dumps(out[library])}")
    report["precision"] = out


def test_triggers(report: dict) -> None:
    """How often each rule's trigger occurs on the hidden test's molecules (their adducts only)"""
    if not TEST.exists():
        report["test"] = "no test.parquet"
        return
    test = pq.read_table(TEST, columns=["molecule_id", "adduct"]).to_pandas()
    sets = adduct_sets(test, "molecule_id")
    report["test"] = {"molecules": len(sets), "adducts": test["adduct"].astype(str).value_counts().to_dict(),
                      **{rule: int(sum(trigger(a) for a in sets.values())) for rule, (trigger, _, _) in RULES.items()}}
    stamp(f"test triggers: {json.dumps(report['test'])}")


def evaluate(meta: pd.DataFrame, name: str, splits: list, panel: bool, report: dict) -> None:
    run = rules.located_run(name)
    molecules = pd.read_parquet(run / "molecules.parquet")
    window = pq.read_table(run / "candidates.parquet", filters=[("source", "=", "window")]).to_pandas()
    window = window[window["split"].isin(splits)]
    groups = {key: rows for key, rows in window.groupby(["split", "molecule_id"])}
    if panel:
        rows_of = meta[(meta["ingest_lib"] == "enveda-np-examples") & meta["inchikey14"].isin(set(molecules["inchikey14"]))]
    else:
        library_of = dict(zip(molecules["inchikey14"], molecules["library"]))
        rows_of = meta[meta["inchikey14"].isin(set(library_of))]
        rows_of = rows_of[[library_of.get(k) == l for k, l in zip(rows_of["inchikey14"], rows_of["ingest_lib"])]]
    sets = adduct_sets(rows_of, "inchikey14")
    answers = (meta[meta["ingest_lib"] == "enveda-np-examples"] if panel else meta)
    answers = answers[answers["inchikey14"].isin(set(molecules["inchikey14"]))].groupby("inchikey14")[
        "normalized_smiles"].first().to_dict()
    plans = []
    for split in splits:
        for molecule, key in zip(molecules.loc[molecules["split"] == split, "molecule"],
                                 molecules.loc[molecules["split"] == split, "inchikey14"]):
            rows = groups.get((split, molecule))
            if rows is None or key not in answers:
                continue
            plans.append((split, key, answers[key], rows.sort_values("reranked", kind="stable").reset_index(drop=True)))
    needed = [s for _, _, answer, rows in plans for s in [answer, *rows["smiles"]]]
    keys = tax.keyed(needed)
    found = holds_many(needed)
    stamp(f"{name}: {len(plans)} windows, {len(found):,} structures read")
    summary, lost = {}, {}
    for split in splits:
        summary[split] = {}
        for rule, (trigger, group, wanted) in RULES.items():
            changes, fires, splits_members, kept = [], 0, 0, 0
            for split_of, key, answer, rows in plans:
                if split_of != split:
                    continue
                target = keys.get(answer)
                is_answer = np.array([keys.get(s) == target for s in rows["smiles"]])
                if not is_answer.any():
                    continue
                order = np.array(feat.replay(rows, {}))
                if not trigger(sets.get(key, set())):
                    changes.append(0.0)
                    continue
                fires += 1
                formula = rows["formula"].iloc[int(np.flatnonzero(is_answer)[0])]
                mates = (rows["formula"] == formula).to_numpy()
                meets = np.array([found.get(s) is not None and found[s][group] == wanted for s in rows["smiles"]])
                demoted = mates & ~meets
                if not (mates & meets).any() or not demoted.any():
                    changes.append(0.0)
                    continue
                splits_members += 1
                kept += int(meets[is_answer].any())
                changes.append(rules.outcome(rules.demote(order, mates, demoted), is_answer)
                               - rules.outcome(order, is_answer))
            changes = np.array(changes) if changes else np.zeros(1)
            if rule in ("A1", "A1t"):  # the answers the rule loses, for the diagnosis
                for split_of, key, answer, rows in plans:
                    if split_of == split and trigger(sets.get(key, set())) and found.get(answer) is not None \
                            and found[answer][group] != wanted:
                        lost.setdefault(rule, {}).setdefault(key, {"smiles": answer, "adducts": sorted(sets.get(key, set()))})
            summary[split][rule] = {"fires": fires, "splits_members": splits_members, "answer_kept": kept,
                                    "mrr_change": round(float(changes.mean()), 4), "up": int((changes > 1e-9).sum()),
                                    "down": int((changes < -1e-9).sum())}
        stamp(f"{name} {split}: {json.dumps(summary[split])}")
    report[name] = summary
    report[f"{name} answers lost"] = lost
    stamp(f"{name} answers each rule loses: {json.dumps(lost)}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    meta = tax.read_meta()
    stamp(f"train metadata: {len(meta):,} rows")
    test_triggers(report)
    simdump = pd.read_parquet(rules.located_run("casmi26-simdump") / "molecules.parquet")
    devsim = pd.read_parquet(rules.located_run("casmi26-devsim") / "molecules.parquet")
    excluded = set(simdump["inchikey14"]) | set(devsim["inchikey14"])  # the evaluated answers stay out of precision
    for part in (lambda: precision(meta, excluded, report),
                 lambda: evaluate(meta, "casmi26-simdump", tax.PANEL_SPLITS, True, report),
                 lambda: evaluate(meta, "casmi26-devsim", ["dnovel", "drecord", "doutside"], False, report)):
        try:
            part()
        except Exception as error:  # a failed part is reported, and the others still run
            import traceback
            traceback.print_exc()
            report.setdefault("errors", []).append(repr(error))
        (OUT / "isomer_adduct_veto.json").write_text(json.dumps(report, indent=1, default=str))
    stamp("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
