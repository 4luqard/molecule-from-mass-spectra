#!/usr/bin/env python3
"""Can v4b's ranker tell a PubChem-only answer from PubChem's other structures of its mass, better than FPNet alone?
The residuals of 11 Nov: on xout (PubChem-only answers no network saw) main's MRR is 0.067; the answer reaches the
PubChem tier for 74% of molecules but loses to the isomers there (FPNet's f.z ranks it median 18 among them) and to
the pool's decoys, which v4b's list votes for while no engine votes for a PubChem structure. If v4b's evidence (its
analog propagation, fragmentation and subformula channels and the families, learned jointly) ranks PubChem candidates
well, letting it score the tier's structures beside the pool's removes that asymmetry with evidence, not a weight.

For MOLECULES xout molecules (by key hash): the answer and up to EXTRA PubChem structures within PPM of its mass (by
hash of their keys) are added to v4b's candidates (casmi26/v4b_runner.py --extra, as not derived), every candidate
scored (--all). Reported: the answer's rank among the added PubChem structures by the ranker's score, by fz (FPNet
full1's score in the engine), by fr_int (its fragmentation channel); and its rank among all candidates (the pool's
decoys and derived structures too) by the ranker's score.

Usage (on Kaggle, GPU): python3 scripts/kaggle/job_on_kaggle.py --gpu --dataset ahmedberatozer/casmi26-v4b-models
                        --dataset turhantas/casmi26-natural-outside --only ... scripts/studies/v4b_pubchem_probe.py [MOLECULES]
Writes job/probe_candidates.parquet and job/probe.json.
"""
import json
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from casmi26 import pipeline as main  # noqa: E402

OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output")
EXTRA = 120
PPM = 5.0


def main_() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    molecules = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    sets = main._dataset_dir("turhantas", "casmi26-natural-outside")
    answers = pd.read_parquet(sets / "natural_outside.parquet", columns=["inchikey14", "normalized_smiles",
                                                                          "molecular_formula"]).drop_duplicates("inchikey14")
    answers = answers.assign(hash=answers["inchikey14"].map(lambda key: zlib.crc32(key.encode()))).sort_values("hash")
    answers = answers.head(molecules)
    parts = main._pubchem_parts(main._pubchem_dir())
    extra, picked = [], []
    for row in answers.itertuples(index=False):
        mass = main._formula_mass(str(row.molecular_formula))
        plain = main._inchikey14(row.normalized_smiles)
        if not np.isfinite(mass) or plain is None:
            continue
        found = []
        for part in parts:
            lo = np.searchsorted(part["mass"], mass * (1 - PPM * 1e-6))
            hi = np.searchsorted(part["mass"], mass * (1 + PPM * 1e-6))
            for index in range(lo, hi):
                key = part["ik14"][index]
                key = key.decode() if isinstance(key, bytes) else str(key)
                if key == plain:
                    continue
                found.append((zlib.crc32(key.encode()), key, part, index))
        found.sort(key=lambda item: item[0])
        structures = [row.normalized_smiles]
        for _, _, part, index in found[:EXTRA]:
            off = part["off"]
            structures.append(np.asarray(part["smiles"][off[index]:off[index + 1]]).tobytes().decode())
        extra += [(row.inchikey14, smiles) for smiles in structures]
        picked.append(row.inchikey14)
    pd.DataFrame(extra, columns=["molecule_id", "smiles"]).to_parquet(OUT / "probe_extra.parquet", index=False)
    queries = pd.read_parquet(sets / "xout_queries.parquet")
    queries[queries["molecule_id"].isin(picked)].to_parquet(OUT / "probe_queries.parquet", index=False)
    print(f"{len(picked)} molecules, {len(extra)} extra structures", flush=True)
    command = [sys.executable, str(Path(__file__).resolve().parent / "v4b_runner.py"),
               "--spectra", str(OUT / "probe_queries.parquet"), "--train", "data/raw/train.parquet",
               "--models", str(main._dataset_dir("ahmedberatozer", "casmi26-v4b-models")),
               "--pool", str(main._dataset_dir(*main.FPNET_POOL)),
               "--fpnet", str(main._dataset_dir("ahmedberatozer", "casmi26-fpnet-full1") / "fpnet_full1.pt"),
               "--prior", str(main._pubchem_dir()), "--out", str(OUT / "probe_candidates.parquet"),
               "--extra", str(OUT / "probe_extra.parquet"), "--all"]
    if subprocess.run(command).returncode:
        return 1
    table = pd.read_parquet(OUT / "probe_candidates.parquet")
    key_of = dict(zip(answers["inchikey14"], answers["normalized_smiles"]))
    results = []
    for molecule, group in table.groupby("molecule_id"):
        smiles = key_of.get(molecule)
        names = {main.canonical_key(smiles), main._inchikey14(smiles)} - {None} if smiles else set()
        group = group.drop_duplicates("key")
        added = group[group["extra"]]
        hits = [key for key in added["key"] if key in names]
        if not hits:
            continue
        answer = hits[0]

        def rank(frame, column):
            values = frame[column].to_numpy(float)
            mine = float(frame.loc[frame["key"] == answer, column].iloc[0])
            return 1 + float(np.sum(values > mine)) + 0.5 * float(np.sum(values == mine) - 1)

        results.append({"molecule": molecule, "added": len(added), "all": len(group),
                        "rank_score_added": rank(added, "score"), "rank_fz_added": rank(added, "fz"),
                        "rank_fr_added": rank(added, "fr_int"), "rank_score_all": rank(group, "score"),
                        "rank_fz_all": rank(group, "fz")})
    frame = pd.DataFrame(results)
    frame.to_parquet(OUT / "probe_ranks.parquet", index=False)
    summary = {"molecules": len(frame), "added_median": float(frame["added"].median()),
               "all_median": float(frame["all"].median())}
    for column in [c for c in frame.columns if c.startswith("rank_")]:
        ranks = frame[column].to_numpy(float)
        summary[column] = {"first": round(float(np.mean(ranks <= 1)), 4), "top5": round(float(np.mean(ranks <= 5)), 4),
                           "mrr25": round(float(np.mean(np.where(ranks <= 25, 1 / ranks, 0))), 4),
                           "median": float(np.median(ranks))}
    (OUT / "probe.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main_())
