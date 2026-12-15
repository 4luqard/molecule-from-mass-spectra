#!/usr/bin/env python3
"""The ranking objective's training lists (docs/set-encoder.md, "a ranking objective on the dumps", 5 Dec): from every
dump run's candidate windows, each molecule's answer and the window members of the answer's formula, with the
pipeline's fused score, for the molecules no judge identity group names.

Runs locally on the downloaded dump runs, one run at a time (memory stays at one run's window rows).
Usage: python3 scripts/build/rank_lists.py RUNS_DIR STRUCTURES_PARQUET SPLIT_PARQUET OUT_DIR
       python3 scripts/build/rank_lists.py --clean LISTS_PARQUET STRUCTURES_PARQUET SPLIT_PARQUET OUT_DIR (the judges'
       structures dropped from lists already built)
Writes OUT_DIR/rank_lists.parquet (a row group a run) and OUT_DIR/rank_lists_report.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

JUDGE_FILES = ("dev.txt", "devce.txt", "fresh.txt", "freshrec.txt", "match.txt", "seen.txt", "seenlow.txt", "rowtrain.txt")
GENERATIONS = {"g": "gen1", "f": "gen1", "h": "gen1", "k": "gen2", "m": "gen3"}
SCHEMA = pa.schema([("gen", pa.string()), ("run", pa.string()), ("split", pa.string()), ("molecule_id", pa.int32()),
                    ("answer", pa.string()), ("group", pa.int64()), ("key", pa.string()), ("smiles", pa.string()),
                    ("fused", pa.float32()), ("is_answer", pa.bool_())])
T0 = time.time()


def stamp(message: str) -> None:
    print(f"[{time.time() - T0:7.1f} s] {message}", flush=True)


def leave_out(structures_path: str, split_path: str) -> tuple[dict, set]:
    """The full-scale training's judge identity groups (groups found through non-alias rows of the panel's np fold and
    the verification sets' molecules), and every key's identity groups through all its rows"""
    structures = pd.read_parquet(structures_path, columns=["inchikey14", "alias", "identity_group"])
    canonical = structures[~structures["alias"]].drop_duplicates("inchikey14")
    group_of = dict(zip(canonical["inchikey14"], canonical["identity_group"]))
    split = pd.read_parquet(split_path, columns=["inchikey14", "fold"])
    judged = set(split.loc[split["fold"] == "np", "inchikey14"].astype(str))
    for name in JUDGE_FILES:
        judged |= {line.split()[0] for line in (Path("casmi26/verification_sets") / name).read_text().splitlines() if line.strip()}
    judge_groups = {group_of[k] for k in judged if k in group_of}
    groups = structures.groupby("inchikey14")["identity_group"].agg(lambda g: frozenset(int(x) for x in g)).to_dict()
    return groups, judge_groups


def clean_negatives(window: pd.DataFrame, groups: dict, judge_groups: set, entry: list[str]) -> tuple[pd.DataFrame, int]:
    """A list's negatives without the judges' structures: a window member whose identity groups meet a judge's is
    dropped, as its own list is (the evaluation audit of 7 Dec: 180 of the panel's 216 answers were negatives, so the
    model learned to push the judges' answers down); a list left with no negative goes too. Returns the rows kept and
    how many negatives were dropped."""
    judge = window["key"].map(lambda k: bool(groups.get(k, frozenset()) & judge_groups)).to_numpy(bool)
    negative = ~window["is_answer"].to_numpy(bool)
    dropped = int((judge & negative).sum())
    window = window[~(judge & negative)]
    sizes = window.groupby(entry)["is_answer"].transform(lambda answer: int((~answer).sum()))
    return window[sizes.to_numpy() > 0], dropped


def lists_of(run: Path, groups: dict, judge_groups: set, counts: dict) -> pd.DataFrame | None:
    label = run.name.split("Z-")[-1]
    gen = GENERATIONS.get(label[0])
    if gen is None:
        return None
    window = pq.read_table(run / "candidates.parquet", columns=["split", "molecule_id", "source", "key", "formula",
                                                               "smiles", "fused"],
                           filters=[("source", "==", "window")]).to_pandas()
    molecules = pd.read_parquet(run / "molecules.parquet", columns=["split", "molecule", "inchikey14"])
    window = window.merge(molecules.rename(columns={"molecule": "molecule_id", "inchikey14": "answer"}),
                          on=["split", "molecule_id"])
    window = window[window["smiles"].notna() & window["formula"].notna()]
    window["is_answer"] = window["key"] == window["answer"]
    entries = molecules.groupby(["split", "molecule"]).ngroups
    formula = window[window["is_answer"]].groupby(["split", "molecule_id"])["formula"].first().rename("answer_formula")
    window = window.join(formula, on=["split", "molecule_id"], how="inner")  # entries whose answer is in the window
    window = window[window["formula"] == window["answer_formula"]]
    window = window.drop_duplicates(["split", "molecule_id", "key"])
    found = {k: groups.get(k, frozenset()) for k in window["answer"].unique()}
    allowed = {k for k, g in found.items() if g and not (g & judge_groups)}
    c = counts.setdefault(gen, {"runs": 0, "entries": 0, "with_answer": 0, "kept_entries": 0, "molecules": set(),
                                "dropped_molecules": set(), "rows": 0})
    c["runs"] += 1
    c["entries"] += int(entries)
    c["with_answer"] += int(window.groupby(["split", "molecule_id"]).ngroups)
    c["dropped_molecules"] |= set(found) - allowed
    window = window[window["answer"].isin(allowed)]
    window, dropped = clean_negatives(window, groups, judge_groups, ["split", "molecule_id"])
    c["negatives_dropped_as_judges"] = c.get("negatives_dropped_as_judges", 0) + dropped
    c["kept_entries"] += int(window.groupby(["split", "molecule_id"]).ngroups)
    c["molecules"] |= set(window["answer"])
    c["rows"] += len(window)
    window["gen"], window["run"] = gen, label
    window["group"] = window["answer"].map(lambda k: min(groups[k]))
    window["fused"] = window["fused"].astype("float32")
    window["molecule_id"] = window["molecule_id"].astype("int32")
    return window[[f.name for f in SCHEMA]]


def clean_existing(lists_path: str, structures_path: str, split_path: str, out: Path) -> int:
    """clean_negatives applied to lists already built (one row group at a time): the same lists as a rebuild with it"""
    out.mkdir(parents=True, exist_ok=True)
    groups, judge_groups = leave_out(structures_path, split_path)
    source = pq.ParquetFile(lists_path)
    report = {"row_groups": source.num_row_groups, "rows_in": 0, "rows_out": 0, "negatives_dropped_as_judges": 0,
              "lists_in": 0, "lists_out": 0}
    with pq.ParquetWriter(out / "rank_lists.parquet", SCHEMA, compression="zstd") as writer:
        for i in range(source.num_row_groups):
            table = source.read_row_group(i).to_pandas()
            entry = ["gen", "run", "split", "molecule_id"]
            report["rows_in"] += len(table)
            report["lists_in"] += int(table.groupby(entry).ngroups)
            table, dropped = clean_negatives(table, groups, judge_groups, entry)
            report["negatives_dropped_as_judges"] += dropped
            report["rows_out"] += len(table)
            report["lists_out"] += int(table.groupby(entry).ngroups)
            if len(table):
                writer.write_table(pa.Table.from_pandas(table[[f.name for f in SCHEMA]], schema=SCHEMA, preserve_index=False))
            if i % 50 == 0:
                stamp(f"{i + 1}/{source.num_row_groups} row groups: {report}")
    report["judge_groups"] = len(judge_groups)
    (out / "rank_lists_report.json").write_text(json.dumps(report, indent=1))
    stamp(json.dumps(report))
    return 0


def main() -> int:
    if sys.argv[1] == "--clean":  # rank_lists.py --clean LISTS_PARQUET STRUCTURES_PARQUET SPLIT_PARQUET OUT_DIR
        return clean_existing(sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5]))
    runs_dir, structures_path, split_path, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    groups, judge_groups = leave_out(structures_path, split_path)
    stamp(f"{len(judge_groups):,} judge identity groups; {len(groups):,} keys with identity groups")
    runs = sorted(r for r in runs_dir.iterdir() if (r / "candidates.parquet").is_file() and (r / "molecules.parquet").is_file())
    counts: dict = {}
    with pq.ParquetWriter(out / "rank_lists.parquet", SCHEMA, compression="zstd") as writer:
        for n, run in enumerate(runs):
            table = lists_of(run, groups, judge_groups, counts)
            if table is not None and len(table):
                writer.write_table(pa.Table.from_pandas(table, schema=SCHEMA, preserve_index=False))
            if n % 50 == 0:
                stamp(f"{n + 1}/{len(runs)} runs read")
    report = {}
    for gen, c in sorted(counts.items()):
        report[gen] = {"runs": c["runs"], "entries": c["entries"], "entries_with_answer": c["with_answer"],
                       "entries_kept": c["kept_entries"], "molecules_kept": len(c["molecules"]),
                       "molecules_dropped_as_judges": len(c["dropped_molecules"]), "rows": c["rows"]}
    every = set().union(*(c["molecules"] for c in counts.values()))
    report["all"] = {"molecules_kept": len(every), "judge_groups": len(judge_groups)}
    (out / "rank_lists_report.json").write_text(json.dumps(report, indent=1))
    stamp(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
