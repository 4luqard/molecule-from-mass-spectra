#!/usr/bin/env python3
"""v4b scoring main's own PubChem tier, end to end, before building it into main. The first probe
(scripts/studies/v4b_pubchem_probe.py) added each xout answer and 120 PubChem structures of its mass drawn at random: easy
decoys. Here each molecule's candidates are what main's tier would hand v4b: the tier's best 50 structures as main's
candidate dumps of 11 Nov ordered them (turhantas/casmi26-probe-tier, InChIKey14s; their SMILES read back from
PubChem's parts within PPM of the answer's mass), the answer among them only where the tier holds it. v4b adds its
own pool and derived candidates and ranks all (casmi26/v4b_runner.py --extra --all).

Reported per set (xout: PubChem-only answers; xpool: pool answers, the cost side): the answer's reciprocal rank by
v4b's score among all its candidates (0 where it is not among them or below 25), how often the tier's best 50 hold
the answer, and the PubChem structures' share of v4b's first places.

Usage (on Kaggle, GPU): python3 scripts/kaggle/job_on_kaggle.py --gpu --image --dataset ahmedberatozer/casmi26-v4b-models
        --dataset turhantas/casmi26-natural-outside --dataset turhantas/casmi26-natural-pool
        --dataset turhantas/casmi26-probe-tier --only ... scripts/studies/v4b_tier_probe.py
Writes job/tier_probe.parquet (per molecule) and job/tier_probe.json.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from casmi26 import pipeline as main  # noqa: E402

OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output")
PPM = 15.0
SETS = {"xout": ("casmi26-natural-outside", "natural_outside.parquet", "xout_queries.parquet"),
        "xpool": ("casmi26-natural-pool", "natural_pool.parquet", "xpool_queries.parquet")}


def main_() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tier = pd.read_parquet(main._dataset_dir("turhantas", "casmi26-probe-tier") / "probe_tier.parquet")
    parts = main._pubchem_parts(main._pubchem_dir())
    extra, queries, answers = [], [], {}
    for name, (slug, structures, query_file) in SETS.items():
        directory = main._dataset_dir("turhantas", slug)
        known = pd.read_parquet(directory / structures, columns=["inchikey14", "normalized_smiles", "molecular_formula"])
        known = known.drop_duplicates("inchikey14").set_index("inchikey14")
        mine = tier[tier["set"] == name]
        for molecule, group in mine.groupby("molecule_id"):
            if molecule not in known.index:
                continue
            smiles, formula = known.loc[molecule, "normalized_smiles"], known.loc[molecule, "molecular_formula"]
            answers[molecule] = (name, smiles)
            mass = main._formula_mass(str(formula))
            wanted = dict(zip(group["key"].astype(str), group["order"]))
            found = {}
            for part in parts:
                lo = np.searchsorted(part["mass"], mass * (1 - PPM * 1e-6))
                hi = np.searchsorted(part["mass"], mass * (1 + PPM * 1e-6))
                keys = np.asarray(part["ik14"][lo:hi])
                for offset, key in enumerate(keys):
                    key = key.decode() if isinstance(key, bytes) else str(key)
                    if key in wanted and key not in found:
                        index = lo + offset
                        off = part["off"]
                        found[key] = np.asarray(part["smiles"][off[index]:off[index + 1]]).tobytes().decode()
            for key, order in sorted(wanted.items(), key=lambda item: item[1]):
                if key in found:
                    extra.append((molecule, found[key]))
        frame = pd.read_parquet(directory / query_file)
        queries.append(frame[frame["molecule_id"].isin(set(mine["molecule_id"]))])
    pd.DataFrame(extra, columns=["molecule_id", "smiles"]).to_parquet(OUT / "tier_extra.parquet", index=False)
    pd.concat(queries).to_parquet(OUT / "tier_queries.parquet", index=False)
    print(f"{len(answers)} molecules, {len(extra)} tier structures found in PubChem's parts", flush=True)
    command = [sys.executable, str(Path(__file__).resolve().parent / "v4b_runner.py"),
               "--spectra", str(OUT / "tier_queries.parquet"), "--train", "data/raw/train.parquet",
               "--models", str(main._dataset_dir("ahmedberatozer", "casmi26-v4b-models")),
               "--pool", str(main._dataset_dir(*main.FPNET_POOL)),
               "--fpnet", str(main._dataset_dir("ahmedberatozer", "casmi26-fpnet-full1") / "fpnet_full1.pt"),
               "--prior", str(main._pubchem_dir()), "--out", str(OUT / "tier_candidates.parquet"),
               "--extra", str(OUT / "tier_extra.parquet"), "--all"]
    if subprocess.run(command).returncode:
        return 1
    table = pd.read_parquet(OUT / "tier_candidates.parquet")
    results = []
    for molecule, group in table.groupby("molecule_id"):
        if molecule not in answers:
            continue
        name, smiles = answers[molecule]
        names = {main.canonical_key(smiles), main._inchikey14(smiles)} - {None}
        group = group.drop_duplicates("key").sort_values("score", ascending=False, kind="stable")
        keys = group["key"].tolist()
        position = next((index + 1 for index, key in enumerate(keys) if key in names), None)
        added = group[group["extra"]]
        results.append({"set": name, "molecule": molecule, "candidates": len(group), "added": len(added),
                        "answer_added": bool(set(added["key"]) & names), "rank": position,
                        "rr": 1.0 / position if position is not None and position <= 25 else 0.0,
                        "first_is_added": bool(group["extra"].iloc[0]) if len(group) else False})
    frame = pd.DataFrame(results)
    frame.to_parquet(OUT / "tier_probe.parquet", index=False)
    summary = {}
    for name, part in frame.groupby("set"):
        summary[name] = {"molecules": int(len(part)), "mrr25": round(float(part["rr"].mean()), 4),
                         "first": round(float((part["rank"] == 1).mean()), 4),
                         "answer_in_tier_50": round(float(part["answer_added"].mean()), 4),
                         "first_is_pubchem": round(float(part["first_is_added"].mean()), 4),
                         "candidates_median": float(part["candidates"].median()),
                         "added_median": float(part["added"].median())}
    (OUT / "tier_probe.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main_())
