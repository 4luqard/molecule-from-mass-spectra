#!/usr/bin/env python3
"""Simulates enveda-180 structures (the test's instrument) with ICEBERG and GLACIER, as main runs them, and keeps every
prepared spectrum and prediction (scripts/build/sim_dump.py), for the simulator correction (docs/device-patterns.md).

Structures: enveda-180's, in the order of a hash of their key, leaving out (no leakage into the test of the
correction) every structure the evaluation scores or compares: the panel's (enveda-np-examples) and the development
splits' answers and every member of their dumped windows (turhantas/casmi26-simdump, turhantas/casmi26-devsim, by
InChIKey14; scripts/studies/sim_correction.py repeats it by the metric's tautomer-canonical key); each with its
true SMILES as the candidate at up to MAX_SPECTRA of its covered spectra (positive [M+H]+ or [M+Na]+, merged-energy
spectra included as they come), each spectrum built as main._simulator_items builds it. The first ISOMER_MOLECULES of
them that the pool holds isomers for also get up to ISOMERS pool structures of their formula (by a hash of their keys),
for an isomer reading inside enveda-180.

Usage (Kaggle, GPU, the pinned image): python3 scripts/kaggle/job_on_kaggle.py --gpu --image
    --kernel turhantas/casmi26-job-ensim --dataset turhantas/casmi26-simdump --dataset turhantas/casmi26-devsim
    --only scripts/build/sim_enveda.py --only scripts/build/sim_dump.py
    scripts/build/sim_enveda.py [MOLECULES [ISOMER_MOLECULES]] [--smoke]
Writes job/sim_enveda_items.json (the runners' input), job/sim_enveda_meta.json (each structure's key, SMILES, formula,
spectrum rows and isomers), job/ice_runner-enveda.pickle and job/gl_runner-enveda.pickle (sim_dump's keep).

With --isomers-only COUNT (and turhantas/casmi26-ensim mounted): of the same structures, the next COUNT in hash order
that hold no isomers yet in that dataset's meta get up to ISOMERS pool isomers, leaving out isomers that are panel or
development answers or window members; written as job/*-enveda-iso.pickle and job/sim_enveda_iso_meta.json.

With --hard COUNT (and turhantas/casmi26-ensim mounted): COUNT of the same structures, in hash order, whose formula the
pool holds MIN_MATES or more structures for, each with its HARD_DECOYS nearest pool formula-mates by Morgan Tanimoto
(radius 2, 2,048 bits), hard isomers for the discriminative table (docs/device-patterns.md, 20 Nov); the decoys may
not be panel or development answers or window members either; at the structure's first HARD_SPECTRA spectra; the
molecule ids are "h:" + key so their plans never merge with the earlier dumps'; written as job/*-enveda-hard.pickle
and job/sim_enveda_hard_meta.json.
"""
import glob
import json
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output/ensim")
SITE = Path("/tmp/ensim")
TRAIN = Path("data/raw/train.parquet")
SMOKE = "--smoke" in sys.argv
EXTEND = int(sys.argv[sys.argv.index("--isomers-only") + 1]) if "--isomers-only" in sys.argv else 0
HARD = int(sys.argv[sys.argv.index("--hard") + 1]) if "--hard" in sys.argv else 0
ARGS = [a for i, a in enumerate(sys.argv[1:], 1)
        if not a.startswith("--") and sys.argv[i - 1] not in ("--isomers-only", "--hard")]
SUFFIX = "enveda-hard" if HARD else "enveda-iso" if EXTEND else "enveda"
HARD_DECOYS = 20
HARD_SPECTRA = 2
MIN_MATES = 10
MAX_MATES = 6000  # formula-mates fingerprinted per formula at most (the first by key hash)
MOLECULES = 60 if SMOKE else int(ARGS[0]) if ARGS else 10000
ISOMER_MOLECULES = 10 if SMOKE else int(ARGS[1]) if len(ARGS) > 1 else 600
ISOMERS = 7
MAX_SPECTRA = 4
BUDGET = 600 if SMOKE else 4800 if HARD else 3600
COVERED = ("[M+H]+", "[M+Na]+")
T0 = time.time()


def stamp(message: str) -> None:
    print(f"[{time.time() - T0:7.1f} s] {message}", flush=True)


def located(name: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise SystemExit(f"{name} is not mounted")
    return Path(hits[0]).parent


def read_meta() -> pd.DataFrame:
    columns = ["ingest_lib", "inchikey14", "normalized_smiles", "molecular_formula", "ionization_mode", "adduct",
               "precursor_mz", "instrument_type", "collision_energy_ev", "collision_energy_orig",
               "collision_energy_orig_units"]
    table = pq.read_table(TRAIN, columns=columns)
    energies = table.column("collision_energy_ev").combine_chunks()
    lengths = pc.list_value_length(energies).fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
    frame = table.drop(["collision_energy_ev"]).to_pandas()
    frame["ce_n"] = lengths
    frame["row"] = np.arange(len(frame))
    return frame


def excluded_keys(report: dict) -> set:
    """The answers and window members of the panel's and the development splits' dumps, by InChIKey14"""
    keys = set()
    for name in ("casmi26-simdump", "casmi26-devsim"):
        hits = sorted(glob.glob(f"/kaggle/input/**/{name}/candidates.parquet", recursive=True))
        if not hits:
            raise SystemExit(f"{name} is not mounted: its structures cannot be left out")
        run = Path(hits[0]).parent
        answers = set(pd.read_parquet(run / "molecules.parquet", columns=["inchikey14"])["inchikey14"].dropna().astype(str))
        window = pq.read_table(run / "candidates.parquet", columns=["key"], filters=[("source", "=", "window")])
        members = set(window.column("key").to_pandas().dropna().astype(str))
        report[f"excluded_{name}"] = {"answers": len(answers), "window_members": len(members)}
        keys |= answers | members
    return keys


def read_rows(rows: np.ndarray) -> dict:
    """The given train rows' peaks and energies, by row, read row group by row group"""
    rows = np.unique(rows)
    found = {}
    parquet = pq.ParquetFile(TRAIN)
    starts = np.cumsum([0] + [parquet.metadata.row_group(i).num_rows for i in range(parquet.num_row_groups)])
    for group in range(parquet.num_row_groups):
        wanted = rows[(rows >= starts[group]) & (rows < starts[group + 1])]
        if not len(wanted):
            continue
        table = parquet.read_row_group(group, columns=["ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"])
        taken = table.take(pa.array(wanted - starts[group]))
        for row, mzs, intensities, energies in zip(wanted, *(taken.column(i).to_pylist() for i in range(3))):
            found[int(row)] = (mzs or [], intensities or [], energies)
    return found


def text(value):
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


def run(runner: Path, label: str, items_path: Path, wheels: Path | None) -> dict:
    dump = OUT / f"{runner.stem}-{SUFFIX}.pickle"
    output = SITE / f"{runner.stem}.json"
    command = [sys.executable, str(Path(__file__).resolve().parent / "sim_dump.py"), str(runner), str(dump),
               str(runner.parent), str(items_path), str(output), "--device", "cuda", "--budget", str(BUDGET),
               "--site", str(SITE / "site")]
    if wheels is not None:
        command += ["--wheels", str(wheels)]
    began = time.time()
    done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=BUDGET + 1800)
    print(done.stdout[-2500:], flush=True)
    meta_path = Path(f"{output}.meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    stamp(f"{label}: exit {done.returncode}, status {meta.get('status')}, {meta.get('n_scored')} of "
          f"{meta.get('n_cands')} candidates scored, {time.time() - began:.0f} s")
    return {"exit": done.returncode, "seconds": round(time.time() - began, 1),
            **{k: meta.get(k) for k in ("status", "n_mols", "n_mols_covered", "n_mols_scored", "n_cands", "n_scored")}}


def hard(report: dict, meta: pd.DataFrame, left_out: set) -> int:
    """--hard: hard isomers (nearest pool formula-mates by Tanimoto) of the structures simulated before"""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def print_of(smiles: str):
        molecule = Chem.MolFromSmiles(smiles)
        return None if molecule is None else generator.GetFingerprint(molecule)

    earlier = json.loads((located("sim_enveda_meta.json") / "sim_enveda_meta.json").read_text())
    pool = pd.read_parquet(located("pool_meta.parquet") / "pool_meta.parquet", columns=["key", "smiles", "formula"])
    pool = pool[~pool["key"].astype(str).isin(left_out)].dropna()
    by_formula = {formula: group for formula, group in pool.groupby("formula")}
    order = sorted((k for k in earlier if k not in left_out), key=lambda k: zlib.crc32(str(k).encode()))
    prints, chosen = {}, {}
    for key in order:
        if len(chosen) >= HARD:
            break
        found = by_formula.get(earlier[key]["formula"])
        if found is None:
            continue
        mates = found[found["key"].astype(str) != str(key)]
        if len(mates) < MIN_MATES:
            continue
        mates = mates.assign(hash=mates["key"].astype(str).map(lambda k: zlib.crc32(k.encode())))
        mates = mates.sort_values("hash").head(MAX_MATES)
        own = print_of(earlier[key]["smiles"])
        if own is None:
            continue
        pairs = []
        for mate_key, smiles in zip(mates["key"].astype(str), mates["smiles"].astype(str)):
            if smiles not in prints:
                prints[smiles] = print_of(smiles)
            if prints[smiles] is not None:
                pairs.append((mate_key, smiles, prints[smiles]))
        if len(pairs) < MIN_MATES:
            continue
        similar = DataStructs.BulkTanimotoSimilarity(own, [fp for *_, fp in pairs])
        ranked = sorted(zip(similar, pairs), key=lambda t: (-t[0], zlib.crc32(t[1][0].encode())))[:HARD_DECOYS]
        chosen[key] = [[k, s, round(float(t), 4)] for t, (k, s, _) in ranked]
    report["hard_structures"] = len(chosen)
    report["hard_decoys"] = sum(len(v) for v in chosen.values())
    report["hard_tanimoto_median"] = round(float(np.median([d[2] for v in chosen.values() for d in v])), 4) \
        if chosen else None
    stamp(f"hard: {len(chosen):,} structures, {report['hard_decoys']:,} decoys, median Tanimoto "
          f"{report['hard_tanimoto_median']}, {len(prints):,} pool structures fingerprinted")
    rows = {key: earlier[key]["rows"][:HARD_SPECTRA] for key in chosen}
    peaks = read_rows(np.concatenate([np.array(v, int) for v in rows.values()]))
    rows_by_index = meta.set_index("row")
    items, described = [], {}
    for key, decoys in chosen.items():
        spectra = []
        for row in rows[key]:
            mzs, intensities, energies = peaks[row]
            record = rows_by_index.loc[row]
            spectra.append(dict(mz=[float(v) for v in mzs], it=[float(v) for v in intensities],
                                prec=float(record["precursor_mz"]), adduct=str(record["adduct"]), mode="positive",
                                instrument=text(record["instrument_type"]),
                                ce_ev=None if energies is None else [float(v) for v in energies],
                                ce_orig=text(record["collision_energy_orig"]),
                                ce_units=text(record["collision_energy_orig_units"])))
        if not spectra:
            continue
        mid = f"h:{key}"
        items.append({"mid": mid, "cands": [earlier[key]["smiles"]] + [s for _, s, _ in decoys], "spectra": spectra})
        described[mid] = {"key": key, "smiles": earlier[key]["smiles"], "formula": earlier[key]["formula"],
                          "rows": rows[key], "decoys": decoys}
    items_path = SITE / "items.json"
    items_path.write_text(json.dumps(items))
    (OUT / "sim_enveda_hard_meta.json").write_text(json.dumps(described))
    report["items"] = len(items)
    report["candidates"] = sum(len(item["cands"]) for item in items)
    report["spectra"] = sum(len(item["spectra"]) for item in items)
    stamp(f"items: {report['items']:,} structures, {report['candidates']:,} candidates, {report['spectra']:,} spectra")
    iceberg, glacier = located("ice_runner.py"), located("gl_runner.py")
    report["iceberg"] = run(iceberg / "ice_runner.py", "ICEBERG", items_path, None)
    report["glacier"] = run(glacier / "gl_runner.py", "GLACIER", items_path, iceberg / "wheels")
    report["seconds"] = round(time.time() - T0, 1)
    (OUT / "sim_enveda_hard.json").write_text(json.dumps(report, indent=1))
    stamp(json.dumps(report))
    return 0


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    SITE.mkdir(parents=True, exist_ok=True)
    report = {"smoke": SMOKE, "molecules_asked": MOLECULES, "isomer_molecules_asked": ISOMER_MOLECULES}
    meta = read_meta()
    left_out = set(meta.loc[meta["ingest_lib"] == "enveda-np-examples", "inchikey14"].dropna()) | excluded_keys(report)
    if HARD:
        report["hard_asked"] = HARD
        return hard(report, meta, left_out)
    covered_all = meta[(meta["ingest_lib"] == "enveda-180") & (meta["ionization_mode"].astype(str) == "positive")
                       & meta["adduct"].isin(COVERED) & meta["inchikey14"].notna() & meta["normalized_smiles"].notna()]
    covered = covered_all[~covered_all["inchikey14"].isin(left_out)]
    report["enveda_structures_left_out"] = int(covered_all["inchikey14"].nunique() - covered["inchikey14"].nunique())
    report["enveda_covered_spectra"] = int(len(covered))
    report["enveda_covered_structures"] = int(covered["inchikey14"].nunique())
    report["merged_share_of_covered"] = round(float((covered["ce_n"] != 1).mean()), 4)
    stamp(f"enveda-180: {len(covered):,} covered spectra of {covered['inchikey14'].nunique():,} structures "
          f"({report['enveda_structures_left_out']:,} left out as panel or development answers or window members), "
          f"{report['merged_share_of_covered']:.1%} not single-energy")
    order = sorted(covered["inchikey14"].unique(), key=lambda k: zlib.crc32(str(k).encode()))[:MOLECULES]
    chosen = covered[covered["inchikey14"].isin(set(order))]
    picked_rows = {}
    for key, rows in chosen.groupby("inchikey14", sort=False):
        rows = rows.sort_values("row")
        seen, keep = set(), []
        for row in rows.itertuples(index=False):
            condition = (row.adduct, row.ce_n, str(row.collision_energy_orig))
            if condition in seen:
                continue
            seen.add(condition)
            keep.append(int(row.row))
            if len(keep) >= MAX_SPECTRA:
                break
        picked_rows[key] = keep
    pool = pd.read_parquet(located("pool_meta.parquet") / "pool_meta.parquet", columns=["key", "smiles", "formula"])
    if EXTEND:  # the isomers may not be panel or development structures either
        pool = pool[~pool["key"].astype(str).isin(left_out)]
    by_formula = {formula: group for formula, group in pool.groupby("formula")}
    first = chosen.groupby("inchikey14").first()
    isomers_of, with_isomers = {}, 0
    done = set()
    if EXTEND:
        earlier = json.loads((located("sim_enveda_meta.json") / "sim_enveda_meta.json").read_text())
        done = {mid for mid, d in earlier.items() if d["isomers"]}
        report["isomer_molecules_before"] = len(done)
    for key in order:
        if with_isomers >= (EXTEND or ISOMER_MOLECULES):
            break
        if str(key) in done:
            continue
        found = by_formula.get(first.at[key, "molecular_formula"])
        if found is None:
            continue
        others = found[found["key"].astype(str) != str(key)]
        if not len(others):
            continue
        others = others.assign(hash=others["key"].astype(str).map(lambda k: zlib.crc32(k.encode())))
        isomers_of[key] = others.sort_values("hash").head(ISOMERS)[["key", "smiles"]].astype(str).values.tolist()
        with_isomers += 1
    stamp(f"chosen {len(order):,} structures, {sum(len(v) for v in picked_rows.values()):,} spectra; "
          f"{len(isomers_of)} with {sum(len(v) for v in isomers_of.values())} pool isomers")
    peaks = read_rows(np.concatenate([np.array(v, int) for v in picked_rows.values()]))
    stamp(f"peaks of {len(peaks):,} spectra read")
    rows_by_index = meta.set_index("row")
    items, described = [], {}
    for key in (order if not EXTEND else [k for k in order if k in isomers_of]):
        spectra = []
        for row in picked_rows.get(key, []):
            mzs, intensities, energies = peaks[row]
            record = rows_by_index.loc[row]
            spectra.append(dict(mz=[float(v) for v in mzs], it=[float(v) for v in intensities],
                                prec=float(record["precursor_mz"]), adduct=str(record["adduct"]), mode="positive",
                                instrument=text(record["instrument_type"]),
                                ce_ev=None if energies is None else [float(v) for v in energies],
                                ce_orig=text(record["collision_energy_orig"]),
                                ce_units=text(record["collision_energy_orig_units"])))
        if not spectra:
            continue
        smiles = str(first.at[key, "normalized_smiles"])
        candidates = [smiles] + [s for _, s in isomers_of.get(key, [])]
        items.append({"mid": str(key), "cands": candidates, "spectra": spectra})
        described[str(key)] = {"smiles": smiles, "formula": str(first.at[key, "molecular_formula"]),
                               "rows": picked_rows[key], "isomers": isomers_of.get(key, [])}
    items_path = SITE / "items.json" if EXTEND else OUT / "sim_enveda_items.json"
    items_path.write_text(json.dumps(items))
    (OUT / ("sim_enveda_iso_meta.json" if EXTEND else "sim_enveda_meta.json")).write_text(json.dumps(described))
    report["items"] = len(items)
    report["candidates"] = sum(len(item["cands"]) for item in items)
    report["spectra"] = sum(len(item["spectra"]) for item in items)
    stamp(f"items: {report['items']:,} structures, {report['candidates']:,} candidates, {report['spectra']:,} spectra")
    iceberg, glacier = located("ice_runner.py"), located("gl_runner.py")
    report["iceberg"] = run(iceberg / "ice_runner.py", "ICEBERG", items_path, None)
    report["glacier"] = run(glacier / "gl_runner.py", "GLACIER", items_path, iceberg / "wheels")
    report["seconds"] = round(time.time() - T0, 1)
    (OUT / ("sim_enveda_iso.json" if EXTEND else "sim_enveda.json")).write_text(json.dumps(report, indent=1))
    stamp(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
