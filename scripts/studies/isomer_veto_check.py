#!/usr/bin/env python3
"""ISOMER_VETOES as pipeline.py implements it, read on the windows its rules were studied on (docs/isomer-first-principles.md,
section 11): main's formula re-rank replayed from each window dump (isomer_features.replay reproduces the dumps'
order), then main._isomer_vetoes applied to every formula's members within their slots, the molecule's spectra passed
as main passes them (its first FRAGMENT_SPECTRA, as (m/z, intensity, adduct, mode)). Read per split: molecules whose
answer moves up or down, the MRR change, and how many formulas a rule moved anything in.

Windows: the panel's (turhantas/casmi26-simdump: novel, np, lowdoc, outside; enveda-np-examples spectra) and the
development splits' (turhantas/casmi26-devsim: dnovel, drecord, doutside; each molecule's library spectra of the test's
adducts, first 16 by row, as isomer_class_rules.py read them).

Usage (Kaggle, CPU): python3 scripts/kaggle/job_on_kaggle.py --kernel turhantas/casmi26-job-vetocheck
    --dataset turhantas/casmi26-simdump --dataset turhantas/casmi26-devsim --only pipeline.py --only reranker.py
    --only spectral_features.py --only scripts/studies/isomer_taxonomy.py --only scripts/studies/isomer_features.py
    --only scripts/studies/isomer_class_rules.py --only scripts/studies/isomer_veto_check.py scripts/studies/isomer_veto_check.py
Writes job/isomer_veto_check.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import isomer_class_rules as rules  # noqa: E402
import isomer_features as feat  # noqa: E402
import isomer_taxonomy as tax  # noqa: E402
from casmi26 import pipeline as main  # noqa: E402

OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output/vetocheck")


def stamp(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def check(meta: pd.DataFrame, name: str, splits: list, panel: bool, report: dict) -> None:
    run = rules.located_run(name)
    molecules = pd.read_parquet(run / "molecules.parquet")
    window = pq.read_table(run / "candidates.parquet", filters=[("source", "=", "window")]).to_pandas()
    window = window[window["split"].isin(splits)]
    if panel:
        rows_of = meta[meta["ingest_lib"] == "enveda-np-examples"]
        answers = rows_of.groupby("inchikey14")["normalized_smiles"].first()
    else:
        library_of = dict(zip(molecules["inchikey14"], molecules["library"]))
        rows_of = meta[meta["inchikey14"].isin(set(library_of)) & meta["adduct"].isin(feat.TEST_ADDUCTS)]
        rows_of = rows_of[[library_of.get(k) == l for k, l in zip(rows_of["inchikey14"], rows_of["ingest_lib"])]]
        rows_of = rows_of.sort_values("row").groupby("inchikey14").head(16)
        answers = meta[meta["inchikey14"].isin(set(library_of))].groupby("inchikey14")["normalized_smiles"].first()
    peaks = tax.read_peaks(rows_of["row"].to_numpy())
    spectra = {}
    for key, group in rows_of.sort_values("row").groupby("inchikey14"):
        spectra[key] = [(peaks[r][0], peaks[r][1], str(a), str(m)) for r, a, m in
                        zip(group["row"], group["adduct"], group["ionization_mode"])][:main.FRAGMENT_SPECTRA]
    plans, needed = [], []
    for split in splits:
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
    stamp(f"{name}: {len(plans)} windows")
    summary = {}
    for split in splits:
        changes, moved, firing = [], [], 0
        for split_of, answer_key, answer, rows in plans:
            if split_of != split:
                continue
            target = keys.get(answer)
            is_answer = np.array([keys.get(s) == target for s in rows["smiles"]])
            if not is_answer.any():
                continue
            order = np.array(feat.replay(rows, {}))
            base = rules.outcome(order, is_answer)
            vetoed = np.array(order)
            formulas = rows["formula"].to_numpy()
            for formula in set(f for f in formulas if isinstance(f, str)):
                mates = formulas == formula
                if mates.sum() < 2:
                    continue
                members = rows["smiles"].to_numpy()
                demoted = np.zeros(len(rows), dtype=bool)
                slots = np.flatnonzero(mates)
                demoted[slots] = main._isomer_vetoes([members[i] for i in slots], spectra.get(answer_key, []))
                if demoted.any():
                    firing += 1
                    vetoed = rules.demote(vetoed, mates, demoted)
            after = rules.outcome(vetoed, is_answer)
            changes.append(after - base)
            if after != base:
                moved.append(int(np.sign(after - base)))
        changes = np.array(changes)
        summary[split] = {"molecules": int(len(changes)), "mrr_change": round(float(changes.mean()), 4),
                          "up": int(np.sum(changes > 1e-9)), "down": int(np.sum(changes < -1e-9)),
                          "formulas_moved": firing}
        stamp(f"{name} {split}: {json.dumps(summary[split])}")
    report[name] = summary


def main_() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"ISOMER_VETO_METHYL": main.ISOMER_VETO_METHYL, "ISOMER_VETO_Y0": main.ISOMER_VETO_Y0,
              "FRAGMENT_SPECTRA": main.FRAGMENT_SPECTRA}
    meta = tax.read_meta()
    for name, splits, panel in (("casmi26-simdump", tax.PANEL_SPLITS, True),
                                ("casmi26-devsim", ["dnovel", "drecord", "doutside"], False)):
        check(meta, name, splits, panel, report)
        (OUT / "isomer_veto_check.json").write_text(json.dumps(report, indent=1))
    total = [v for name in ("casmi26-simdump", "casmi26-devsim") for v in report[name].values()]
    report["total"] = {"up": sum(v["up"] for v in total), "down": sum(v["down"] for v in total)}
    (OUT / "isomer_veto_check.json").write_text(json.dumps(report, indent=1))
    stamp(f"total: {json.dumps(report['total'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main_())
