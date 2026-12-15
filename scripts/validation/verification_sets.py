#!/usr/bin/env python3
"""Keeps casmi26/verification_sets/: which molecules each registered set holds, and what running a change would cost.

A set is one entry of casmi26/verification_sets/registry.json, so adding or removing a dataset touches no code. `build` applies
the fairness rule to the development set: a molecule is in when it is a natural product of train (pool_meta's src 2 or
3), not in the panel, and seen by no model named in SEEN. A new model or training set is one more line of SEEN: the
molecules it saw leave, the others stay, and nothing already computed for them is lost (a molecule's spectra and cache
keys do not depend on the rest of its set). `status` prints each set and, per ledger version, the splits it still lacks.

Usage: python3 scripts/validation/verification_sets.py build MASSSPECGYM_TSV TRAIN_STRUCTS_PARQUET
       python3 scripts/validation/verification_sets.py profile DEV_COVERAGE_PARQUET DEV_PROFILE_PARQUET
       python3 scripts/validation/verification_sets.py matched CANDIDATES_COVERAGE_PARQUET CANDIDATES_PROFILE_PARQUET
       python3 scripts/validation/verification_sets.py status
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = ROOT / "data" / "external"
SETS = ROOT / "casmi26" / "verification_sets"
LOW_DOCUMENTATION = 4.0  # documentation (ln(1 + substances) + ln(1 + articles)) at or under which 88% of COCONUT-only
# structures lie, and 27% of the natural products MassSpecGym holds
LOW_MOLECULES = 400  # poorly documented seen molecules drawn
ENERGY_LIBRARIES = {"massbank", "mona", "pluskal_ms2", "riken", "msdial"}  # those recording a usable collision energy
ENERGY_MOLECULES = 700  # unseen molecules drawn from them
FRESH_MOLECULES = 400  # the next of that draw, read by no version until a change is chosen: a confirmation nothing has shaped
FRESH_RECORDS = 300  # and rare molecules the simulators saw, with a second library's record, as public-spectra molecules are
READ_BEFORE = SETS / "archive" / "read_before_20261105.txt"  # every molecule any validation run had read when they were drawn
MATCHED_MOLECULES = 400  # unread molecules drawn towards the test's kind, needing little weight; 90% efficient against fresh's 14%
MATCHED_POWER = 1.5  # how hard the draw leans on a molecule's weight towards the population
MATCHED_READ_BEFORE = SETS / "archive" / "read_before_20261107.txt"  # every molecule any run had read when it was drawn


def massspecgym(path: str, _) -> set:
    """ICEBERG's and GLACIER's training data, every fold: the checkpoint is msg_all"""
    return set(pd.read_csv(path, sep="\t", usecols=["inchikey"])["inchikey"].astype(str).str[:14])


def spec2mol(_, path: str) -> set:
    """Every structure spec2mol trained on: all but every 20th row of train_structs.parquet (its TRAINING.md)"""
    keys = pd.read_parquet(path, columns=["inchikey14"])["inchikey14"].astype(str).to_numpy()
    return set(keys) - set(keys[::20])


SEEN = {"massspecgym": massspecgym, "spec2mol": spec2mol}  # each model's training structures; full1 and the neural model
# saw all of train, so no train molecule is fair to them: they stay the harness's blind spots, not a filter


def build(arguments: list[str]) -> int:
    pool = pd.read_parquet(EXTERNAL / "casmi26-v2-pool" / "pool_meta.parquet", columns=["key", "src"])
    natural = set(pool.loc[pool["src"].isin([2, 3]), "key"].astype(str))
    split = pd.read_parquet(EXTERNAL / "casmi26-fold-safe-fpnet" / "split.parquet", columns=["inchikey14", "fold"])
    panel = set(split.loc[split["fold"] == "np", "inchikey14"].astype(str))
    folds = pd.read_parquet(EXTERNAL / "casmi26-identity-disjoint-validation-folds" / "structures.parquet",
                            columns=["inchikey14", "alias"])
    train = set(folds.loc[~folds["alias"], "inchikey14"].astype(str))
    chosen = (train & natural) - panel
    print(f"{len(chosen):,} natural products of {len(train):,} train structures, the panel left out")
    identity = pd.read_parquet(EXTERNAL / "casmi26-identity-disjoint-validation-folds" / "structures.parquet",
                               columns=["inchikey14", "identity_group"])
    group_of = dict(zip(identity["inchikey14"].astype(str), identity["identity_group"]))
    natural_kept, seen_groups = chosen, {}
    for name, seen in SEEN.items():  # a model that saw a molecule's tautomer twin saw the molecule: the metric's identity
        seen_groups[name] = {group_of[key] for key in seen(*arguments) if key in group_of}
        kept = {key for key in chosen if group_of.get(key) not in seen_groups[name]}
        print(f"  unseen by {name}: {len(kept):,} (leaves {len(chosen) - len(kept):,})")
        chosen = kept
    write("dev.txt", chosen)
    # Rare molecules as class 1 is: their public spectra reached the simulators' training, as a test molecule's did
    write("seen.txt", {key for key in natural_kept if group_of.get(key) in seen_groups["massspecgym"]
                       and group_of.get(key) not in seen_groups["spec2mol"]})
    # And the poorly documented among such molecules with a second library's record, which `seen` holds few of: spec2mol
    # saw them, so the set turns it off for itself. Drawn by each key's hash, so a key stays as others come and go
    prior = EXTERNAL / "casmi26-pubchem-popularity-prior"
    pool["documentation"] = np.load(prior / "pool_lsid.npy").astype(float) + np.load(prior / "pool_lpmid.npy").astype(float)
    documentation = pool.drop_duplicates("key").set_index("key")["documentation"]
    libraries = folds_libs(EXTERNAL)
    low = [key for key in natural_kept if group_of.get(key) in seen_groups["massspecgym"]
           and documentation.get(key, 99.0) <= LOW_DOCUMENTATION and ";" in libraries.get(key, "")]
    drawn = lambda keys: sorted(keys, key=lambda key: hashlib.sha256(key.encode()).hexdigest())
    read = set(READ_BEFORE.read_text().split())  # by any run up to its date: fixed, or the fresh sets would leave once read
    write("seenlow.txt", set(drawn(low)[:LOW_MOLECULES]))
    # Unseen by the simulators, from the libraries that record a collision energy, as every test spectrum has: spec2mol
    # saw most of them, so the set turns it off for itself
    with_energy = [key for key in natural_kept if group_of.get(key) not in seen_groups["massspecgym"]
                   and set(libraries.get(key, "").split(";")) & ENERGY_LIBRARIES]
    write("devce.txt", set(drawn(with_energy)[:ENERGY_MOLECULES]))
    # Molecules no version has been read on, drawn past the sets above, so those stay as they are: spec2mol saw them too
    write("fresh.txt", set([key for key in drawn(with_energy)[ENERGY_MOLECULES:] if key not in chosen | read][:FRESH_MOLECULES]))
    records = [key for key in natural_kept if group_of.get(key) in seen_groups["massspecgym"] and ";" in libraries.get(key, "")
               and group_of.get(key) in seen_groups["spec2mol"] and key not in set(drawn(low)[:LOW_MOLECULES])]
    write("freshrec.txt", set([key for key in drawn(records) if key not in read][:FRESH_RECORDS]))
    print(f"drawn from {len(with_energy):,} unseen molecules with energies, {len(records):,} with records")
    return 0


def folds_libs(external: Path) -> dict:
    """Each train structure's libraries, joined by semicolons"""
    table = pd.read_parquet(external / "casmi26-identity-disjoint-validation-folds" / "structures.parquet",
                            columns=["inchikey14", "libs"])
    return dict(zip(table["inchikey14"].astype(str), table["libs"].fillna("").astype(str)))


def write(name: str, chosen: set) -> None:
    path = SETS / name
    before = set(path.read_text().split()) if path.is_file() else set()
    path.write_text("\n".join(sorted(chosen)) + "\n")
    print(f"{name}: {len(chosen)} molecules, {len(chosen - before)} new, {len(before - chosen)} gone")


def profile(arguments: list[str]) -> int:
    """casmi26/verification_sets/profile.csv from scripts/studies/dev_profile.py's two tables, and the population references the panel
    and the COCONUT-only draw give: the test's mass and coverage are the panel's (the data page: median 348, as the panel's)"""
    coverage, relatives = pd.read_parquet(arguments[0]), pd.read_parquet(arguments[1])
    relative = relatives[relatives["group"] == "dev"].drop_duplicates("key").set_index("key")["relative"]
    coverage["relative"] = coverage["key"].map(relative)
    coverage["covered"] = coverage["covered"].astype(int)
    coverage = coverage.round({"mass": 3, "documentation": 4, "relative": 4})  # far finer than the population's bins: a smaller notebook
    coverage.to_csv(SETS / "profile.csv", index=False)
    panel = coverage[coverage["set"] == "panel"]
    masses, edges = panel["mass"].to_numpy(), [300, 400, 500, 700]
    shares = np.bincount(np.searchsorted(edges, masses, side="right"), minlength=len(edges) + 1) / len(masses)
    registry = json.loads((SETS / "registry.json").read_text())
    registry["population"] = {"table": "profile.csv", "columns": {
        "relative": {"edges": [0.5, 0.7], "reference": [0.48, 0.329, 0.191]},
        "documentation": {"edges": [2.5, 4, 7], "reference": [0.552, 0.323, 0.107, 0.018]},
        "mass": {"edges": edges, "reference": [round(float(share), 4) for share in shares]},
        "covered": {"edges": [0.5], "reference": [round(1 - float(panel["covered"].mean()), 4),
                                                  round(float(panel["covered"].mean()), 4)]}}}
    (SETS / "registry.json").write_text(json.dumps(registry, indent=2) + "\n")
    print(registry["population"]["columns"]["mass"], registry["population"]["columns"]["covered"])
    return 0


def matched(arguments: list[str]) -> int:
    """match.txt and its rows of profile.csv, from a profile of unread molecules (scripts/studies/dev_profile.py with them as a set
    `candidates`). Random draws hold few molecules of the test's kind, so a few carry the weights: fresh's 309 count as 42.
    This draw leans on each molecule's weight towards the registry's population, by features alone: no score enters it."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import verify_report as report
    coverage, relatives = pd.read_parquet(arguments[0]), pd.read_parquet(arguments[1])
    relative = relatives[relatives["group"] == "dev"].drop_duplicates("key").set_index("key")["relative"]
    table = coverage[coverage["set"] == "candidates"].drop_duplicates("key").copy()
    table["relative"], table["covered"] = table["key"].map(relative), table["covered"].astype(int)
    read = set(MATCHED_READ_BEFORE.read_text().split())
    table = table.dropna(subset=["relative", "documentation", "mass"])
    table = table[~table["key"].isin(read)].sort_values("key").reset_index(drop=True)
    columns = ["relative", "documentation", "mass", "covered"]
    weights = report.fitted_weights(table, columns, report.REGISTRY["population"], clip=1e9)
    drawn = np.array([int(hashlib.sha256(key.encode()).hexdigest()[:13], 16) / 16 ** 13 for key in table["key"]])
    chosen = table.iloc[np.argsort(-np.log(drawn) / weights ** MATCHED_POWER)[:MATCHED_MOLECULES]].sort_values("key")
    write("match.txt", set(chosen["key"]))
    rows = chosen.assign(set="match").round({"mass": 3, "documentation": 4, "relative": 4})
    profile_table = pd.read_csv(SETS / "profile.csv")
    profile_table = profile_table[profile_table["set"] != "match"]
    pd.concat([profile_table, rows[profile_table.columns]]).to_csv(SETS / "profile.csv", index=False)
    fitted = report.fitted_weights(chosen, columns, report.REGISTRY["population"])
    print(f"{len(table):,} candidates; {len(chosen)} drawn count as {fitted.sum() ** 2 / (fitted ** 2).sum():.0f}")
    return 0


def status() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import board_ledger as ledger
    import verify_report as report
    registry = json.loads((SETS / "registry.json").read_text())
    for name, spec in registry["sets"].items():
        size = spec.get("file") or ("panel" if spec["molecules"] == "@panel" else
                                    len((SETS / spec["molecules"]).read_text().split()))
        print(f"{name}: {size} molecules; splits {', '.join(spec['splits'])}; {spec.get('about', '')}")
    every = [split for spec in registry["sets"].values() for split in spec["splits"]]
    for label in ledger.SETTINGS:
        lacking = report.missing_splits(label, every)
        if lacking:
            print(f"  {label} lacks {', '.join(lacking)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(build(sys.argv[2:]) if sys.argv[1:2] == ["build"] else
                     profile(sys.argv[2:]) if sys.argv[1:2] == ["profile"] else
                     matched(sys.argv[2:]) if sys.argv[1:2] == ["matched"] else status())
