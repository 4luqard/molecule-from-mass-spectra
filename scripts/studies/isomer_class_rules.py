#!/usr/bin/env python3
"""Class-specific first-principles rules for isomers, where the literature says MS/MS separates them (the user's goal
of 18 Nov; docs/isomer-first-principles.md, section 10's bounded direction), and a general loss-ladder count rule.

  f1  flavone against isoflavone: only isoflavones lose two CO (56 u) from the protonated aglycone (Kuhn et al.
      2003). Evidence E: the strongest peak at [aglycone + H - 2 CO]+; isoflavone members score +E, flavones -E.
  f2  ring A against ring B: the retro-Diels-Alder cleavage of ring C (bonds O1-C2 and C3-C4) gives an A-ring and a
      B-ring ion whose masses carry each ring's substituents (Ma et al. 1997; Jiang and Gates 2024). Each flavonoid
      member scores the summed intensity at its own two ions (proton carrier, no hydrogen shift, as a two-bond
      cleavage gives an even-electron ion), on its aglycone and on the whole structure.
  f3  terminal sugars: in negative mode a sugar is lost whole only when it is terminal; a protonated diglycoside can
      lose its inner glucose (Ma et al. 2000), so positive mode is not read. Evidence: [M - H - s]- for hexose,
      deoxyhexose, pentose and uronic acid; members with a terminal O-linked sugar of that type score +E, the rest -E.
  f4  3-O against 7-O flavonol glycosides: the radical aglycone [Y0 - H]-. is strong for 3-O-glycosides (Hvattum and
      Ekeberg 2003). Members with a sugar on C3's oxygen score +1 when the radical reaches half of Y0-, -1 when not.
  g1  water ladder: k waters lost one after another need about k - 1 water donors (aliphatic hydroxyls, acids);
      members with fewer than k - 1 score minus the shortfall.

Each rule is read on train (its precision or recall, the panel's answers and window members left out) and on the
panel's windows (turhantas/casmi26-simdump): how often it fires among a formula's members, the answer preferred on
main's confusion and safe pairs, main's re-rank replayed with it as a z-term (0.25, 0.5, 1), and as a filter (members
the rule scores below the formula's best demoted). Bar fixed before reading (docs, section 10): at least 3 more panel
molecules gained than lost on novel and np together, lowdoc and outside no worse.

The benchmark (fixed before the development splits were read, 18 Nov 19:25): three high-precision demotions within
a formula's members, applied together: m1 (an aryl methoxy's methyl-radical loss at 50% intensity: members without an
aryl methoxy demoted), f4 at 5%, f3 at 20%; and the same with g1 added to main's re-rank at weight 0.5. Read on the
panel (where m1, f4 and g1 were seen first) and on the development splits (turhantas/casmi26-devsim: dnovel, drecord,
doutside; molecules of other libraries, each read from up to 16 of its library's spectra of the test's adducts, the
pipeline's own source choice approximated), where nothing was chosen. Bar: on the development splits together at
least as many molecules gained as lost, no split's MRR down; on the panel, novel and np at least 3 net.

Usage (Kaggle, CPU): python3 scripts/kaggle/job_on_kaggle.py --kernel turhantas/casmi26-job-isoclass
    --dataset turhantas/casmi26-simdump --dataset turhantas/casmi26-devsim --only scripts/studies/isomer_taxonomy.py
    --only scripts/studies/isomer_features.py --only scripts/studies/isomer_class_rules.py scripts/studies/isomer_class_rules.py [--smoke]
Writes job/isomer_class_rules.json.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isomer_features as feat  # noqa: E402
import isomer_taxonomy as tax  # noqa: E402

SMOKE = "--smoke" in sys.argv
OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output/isoclass")
RULES = ["f1", "f2", "f3", "f4", "g1"]
LEVELS = (0.01, 0.05, 0.2)
CO = 27.99491462
H2O = 18.01056468
SUGARS = {"hexose": 162.0528235, "deoxyhexose": 146.0579089, "pentose": 132.0422588, "uronic": 176.0320880}
NP_LIBRARIES = {"gnps": 6000, "riken": 6000, "massbank": 3000, "mona": 3000, "msdial": 2000, "pluskal_ms2": 4000,
                "spectraverse": 2000, "enveda-180": 2000}
if SMOKE:
    NP_LIBRARIES = {k: v // 20 for k, v in NP_LIBRARIES.items()}
_flavone = Chem.MolFromSmarts("[#8;R]1~[#6;R](-[#6;R]2~[#6;R]~[#6;R]~[#6;R]~[#6;R]~[#6;R]~2)~[#6;R]~[#6;R]~"
                              "[#6;R]2~[#6;R]~[#6;R]~[#6;R]~[#6;R]~[#6;R]~2~1")  # O1 C2 B(2-7) C3 C4 C4a A(11-14) C8a
_isoflavone = Chem.MolFromSmarts("[#8;R]1~[#6;R]~[#6;R](-[#6;R]2~[#6;R]~[#6;R]~[#6;R]~[#6;R]~[#6;R]~2)~[#6;R]~"
                                 "[#6;R]2~[#6;R]~[#6;R]~[#6;R]~[#6;R]~[#6;R]~2~1")  # O1 C2 C3 B(3-8) C4 C4a A C8a
_flavonol_3o = Chem.MolFromSmarts("[#8;R]1~[#6;R](-[#6;R]2~[#6;R]~[#6;R]~[#6;R]~[#6;R]~[#6;R]~2)=,:[#6;R](-[OX2])"
                                  "~[#6;R](=O)~[#6;R]2~[#6;R]~[#6;R]~[#6;R]~[#6;R]~[#6;R]~2~1")  # C3-O at index 9
_aliphatic_oh = Chem.MolFromSmarts("[OX2H][CX4]")
_acid = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
_aryl_methoxy = Chem.MolFromSmarts("[c][OX2][CH3]")
CH3 = 15.02347509


def stamp(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def piece_mass(molecule, atoms) -> float:
    return float(sum(tax.PERIODIC.GetMostCommonIsotopeMass(molecule.GetAtomWithIdx(i).GetAtomicNum()) +
                     tax.H_MASS * molecule.GetAtomWithIdx(i).GetTotalNumHs() for i in atoms))


def core(molecule):
    """('flavone' or 'isoflavone', O1, C2, C3, C4) of a 2- or 3-phenylchroman core, or None"""
    for name, pattern, (o1, c2, c3, c4) in (("flavone", _flavone, (0, 1, 8, 9)),
                                            ("isoflavone", _isoflavone, (0, 1, 2, 9))):
        match = molecule.GetSubstructMatch(pattern)
        if match:
            return name, match[o1], match[c2], match[c3], match[c4]
    return None


def rda_masses(molecule) -> list[float]:
    """The two pieces of ring C's cleavage at O1-C2 and C3-C4, as neutral masses (an empty list without a core)"""
    found = core(molecule)
    if found is None:
        return []
    _, o1, c2, c3, c4 = found
    cut = {tuple(sorted((o1, c2))), tuple(sorted((c3, c4)))}
    n = molecule.GetNumAtoms()
    neighbours = [[] for _ in range(n)]
    for bond in molecule.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if tuple(sorted((u, v))) in cut:
            continue
        neighbours[u].append(v)
        neighbours[v].append(u)
    seen, stack = {c2}, [c2]
    while stack:
        for v in neighbours[stack.pop()]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    if o1 in seen:
        return []
    rest = set(range(n)) - seen
    return [piece_mass(molecule, rest), piece_mass(molecule, seen)]


def aglycone(molecule, units):
    """The structure without its sugar units (glycosidic oxygens kept on the aglycone), or None"""
    remove = set().union(*(u["atoms"] for u in units)) if units else set()
    if not remove:
        return molecule
    editable = Chem.RWMol(molecule)
    for index in remove:
        for n in editable.GetAtomWithIdx(index).GetNeighbors():
            if n.GetIdx() not in remove:
                n.SetNoImplicit(False)
                n.SetNumExplicitHs(0)
    for index in sorted(remove, reverse=True):
        editable.RemoveAtom(index)
    try:
        rest = editable.GetMol()
        Chem.SanitizeMol(rest)
        pieces = Chem.GetMolFrags(rest, asMols=True)
        return max(pieces, key=lambda m: m.GetNumAtoms()) if pieces else None
    except (ValueError, RuntimeError):
        return None


def describe(smiles: str):
    """Each rule's facts about a structure: its core, aglycone mass, ring-C pieces, terminal sugars, a sugar on C3's
    oxygen, and its water donors; None if unreadable"""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    try:
        molecule = Chem.RemoveAllHs(molecule)
    except (ValueError, RuntimeError):
        return None
    units = tax.sugar_units(molecule)
    sugar_atoms = set().union(*(u["atoms"] for u in units)) if units else set()
    terminal = set()
    for unit in units:
        if unit["attachment"] not in ("O", "link"):
            continue
        kind = unit["kind"]
        if kind == "furanose":  # typed by its carbons: ring carbons and the hydroxymethyls on them
            ring = [i for i in unit["atoms"] if molecule.GetAtomWithIdx(i).GetAtomicNum() == 6]
            extra = {n.GetIdx() for i in ring for n in molecule.GetAtomWithIdx(i).GetNeighbors()
                     if n.GetAtomicNum() == 6 and n.GetIdx() not in unit["atoms"] and not n.IsInRing()
                     and any(m.GetAtomicNum() == 8 for m in n.GetNeighbors())}
            kind = {5: "pentose", 6: "hexose"}.get(len(ring) + len(extra))
            if kind is None:
                continue
        # terminal: no other unit's anomeric oxygen sits on a non-anomeric atom of this unit (a 1<->2 link between
        # two anomeric carbons, as in sucrose, leaves both terminal)
        hosts = False
        for other in units:
            if other is unit or other["anomeric_oxygen"] is None:
                continue
            oxygen = molecule.GetAtomWithIdx(other["anomeric_oxygen"])
            if any(n.GetIdx() in unit["atoms"] and n.GetIdx() != unit["anomeric"] for n in oxygen.GetNeighbors()):
                hosts = True
        if not hosts:
            terminal.add(kind)
    rest = aglycone(molecule, [u for u in units if u["attachment"] in ("O", "link")])
    whole_core = core(molecule)
    rest_core = core(rest) if rest is not None else None
    sugar_on_3 = False
    match = molecule.GetSubstructMatch(_flavonol_3o)
    if match:
        oxygen = molecule.GetAtomWithIdx(match[9])
        sugar_on_3 = any(n.GetIdx() in sugar_atoms for n in oxygen.GetNeighbors())
    donors = len(molecule.GetSubstructMatches(_aliphatic_oh)) + len(molecule.GetSubstructMatches(_acid))
    aryl_methoxy = molecule.HasSubstructMatch(_aryl_methoxy)
    return {"core": (rest_core or whole_core or (None,))[0], "aglycone_mass": piece_mass(rest, range(rest.GetNumAtoms()))
            if rest is not None else None, "rda": sorted(set(rda_masses(molecule) + (rda_masses(rest) if rest is not
                                                                                 None else []))),
            "terminal": sorted(terminal), "o_sugars": sum(1 for u in units if u["attachment"] in ("O", "link")),
            "sugar_on_3": sugar_on_3, "flavonol": bool(match), "donors": donors, "aryl_methoxy": aryl_methoxy,
            "mass": piece_mass(molecule, range(molecule.GetNumAtoms()))}


def describe_many(smiles: list[str]) -> dict:
    with Pool(4) as pool:
        found = pool.map(describe, smiles, chunksize=16)
    return dict(zip(smiles, found))


def peak(spectra: list, target: float, modes: tuple = ("positive", "negative")) -> float:
    """The strongest peak within tolerance of `target` over the spectra of the given modes"""
    best = 0.0
    tolerance = max(tax.TOLERANCE_DA, target * tax.TOLERANCE_PPM * 1e-6)
    for mz, intensity, adduct, mode, precursor, *_ in spectra:
        if mode not in modes:
            continue
        near = np.abs(mz - target) <= tolerance
        if near.any():
            best = max(best, float(intensity[near].max()))
    return best


def ladder(spectra: list) -> int:
    """The longest run of water losses, one after another from the precursor, each peak at 1% or more, in a spectrum"""
    longest = 0
    for mz, intensity, adduct, mode, precursor, *_ in spectra:
        steps = 0
        for k in range(1, 8):
            target = precursor - k * H2O
            tolerance = max(tax.TOLERANCE_DA, target * tax.TOLERANCE_PPM * 1e-6)
            if not ((np.abs(mz - target) <= tolerance) & (intensity >= 0.01)).any():
                break
            steps = k
        longest = max(longest, steps)
    return longest


def evidence(facts: dict, spectra: list) -> dict:
    """The molecule-level observations each rule reads, given one member's facts (the aglycone mass may differ by
    member when their sugars differ, so it is read per member)"""
    out = {}
    if facts["aglycone_mass"] is not None:
        out["f1"] = peak(spectra, facts["aglycone_mass"] + tax.PROTON - 2 * CO, ("positive",))
        out["f4_y0"] = peak(spectra, facts["aglycone_mass"] - tax.PROTON, ("negative",))
        out["f4_radical"] = peak(spectra, facts["aglycone_mass"] - tax.PROTON - tax.H_MASS, ("negative",))
    out["f2"] = sum(max(peak(spectra, m + tax.PROTON, ("positive",)), peak(spectra, m - tax.PROTON, ("negative",)))
                    for m in facts["rda"])
    for kind, loss in SUGARS.items():
        out[f"f3_{kind}"] = peak(spectra, facts["mass"] - tax.PROTON - loss, ("negative",))
    out["g1"] = ladder([s for s in spectra if s[3] == "positive"])
    out["m1"] = max([peak([s], s[4] - CH3) for s in spectra] or [0.0])
    return out


def scores(facts: dict, seen: dict, level: float) -> dict:
    """Each rule's score of one member, given what its molecule's spectra show"""
    out = {}
    if facts["core"] in ("flavone", "isoflavone") and seen.get("f1", 0) >= level:
        out["f1"] = seen["f1"] * (1 if facts["core"] == "isoflavone" else -1)
    if facts["rda"]:
        out["f2"] = seen["f2"]
    fired = [k for k in SUGARS if seen.get(f"f3_{k}", 0) >= level]
    if fired:
        out["f3"] = sum(seen[f"f3_{k}"] * (1 if k in facts["terminal"] else -1) for k in fired)
    if facts["flavonol"] and facts["o_sugars"] and seen.get("f4_y0", 0) >= level:
        strong = seen.get("f4_radical", 0) >= 0.5 * seen["f4_y0"]
        out["f4"] = (1.0 if strong else -1.0) * (1 if facts["sugar_on_3"] else -1)
    if seen.get("g1", 0) >= 2:
        out["g1"] = -max(0, seen["g1"] - 1 - facts["donors"])
    if seen.get("m1", 0) >= 0.5:
        out["m1"] = 0.0 if facts["aryl_methoxy"] else -1.0
    return out


def train_checks(meta: pd.DataFrame, excluded: set, report: dict) -> None:
    rng = np.random.default_rng(13)
    frame = meta[meta["ingest_lib"].isin(NP_LIBRARIES) & ~meta["inchikey14"].isin(excluded) &
                 meta["adduct"].isin(feat.TEST_ADDUCTS) & meta["normalized_smiles"].notna()]
    chosen = []
    for library, rows in frame.groupby("ingest_lib"):
        keys = rows["inchikey14"].unique()
        rng.shuffle(keys)
        chosen.append(rows[rows["inchikey14"].isin(set(keys[:NP_LIBRARIES[library]]))])
    frame = pd.concat(chosen)
    smiles_of = frame.groupby(["ingest_lib", "inchikey14"])["normalized_smiles"].first().to_dict()
    facts = describe_many(sorted(set(smiles_of.values())))
    flavonoid_keys = {k for k, s in smiles_of.items() if facts.get(s) and (facts[s]["core"] or facts[s]["o_sugars"])}
    ladder_keys = set(list(smiles_of)[:: max(1, len(smiles_of) // 6000)])
    wanted = frame[[k in flavonoid_keys or k in ladder_keys for k in zip(frame["ingest_lib"], frame["inchikey14"])]]
    stamp(f"train: {len(facts):,} structures described, {len(flavonoid_keys):,} flavonoids or glycosides; "
          f"{len(wanted):,} spectra read")
    peaks = tax.read_peaks(wanted["row"].to_numpy())
    spectra = feat.spectra_by_key(wanted, peaks)
    rows = []
    for key, group in spectra.items():
        f = facts.get(smiles_of[key])
        if f is None:
            continue
        seen = evidence(f, group)
        rows.append({"library": key[0], "core": f["core"], "terminal": ",".join(f["terminal"]),
                     "o_sugars": f["o_sugars"], "sugar_on_3": f["sugar_on_3"], "flavonol": f["flavonol"],
                     "donors": f["donors"], "rda_n": len(f["rda"]), "flavonoid": key in flavonoid_keys, **seen})
    table = pd.DataFrame(rows)
    out = {}
    agly = table[table["core"].isin(["flavone", "isoflavone"]) & (table["o_sugars"] == 0)]
    for level in LEVELS:
        fired = agly[agly["f1"] >= level]
        out[f"f1 isoflavone | 2CO seen at {level}"] = [int(len(fired)), round(float((fired["core"] == "isoflavone")
                                                                                     .mean()), 3) if len(fired) else None]
    out["f1 base rate of isoflavones among flavone/isoflavone aglycones"] = [int(len(agly)), round(float(
        (agly["core"] == "isoflavone").mean()), 3) if len(agly) else None]
    flav = table[table["rda_n"] > 0]
    for level in LEVELS:
        out[f"f2 an own ring-C piece seen at {level} (recall)"] = [int(len(flav)), round(float((flav["f2"] >= level)
                                                                                           .mean()), 3) if len(flav) else None]
    for kind in SUGARS:
        has = table[table["o_sugars"] > 0]
        for level in (0.05, 0.2):
            fired = has[has[f"f3_{kind}"] >= level]
            out[f"f3 terminal {kind} | [M-H-{kind}]- at {level}"] = [
                int(len(fired)), round(float(fired["terminal"].str.contains(kind).mean()), 3) if len(fired) else None]
    fl = table[table["flavonol"] & (table["o_sugars"] > 0) & (table["f4_y0"] >= 0.05)]
    if len(fl):
        strong = fl["f4_radical"] >= 0.5 * fl["f4_y0"]
        out["f4 sugar on 3-O | radical >= half of Y0"] = [int(strong.sum()), round(float(fl.loc[strong, "sugar_on_3"]
                                                                                        .mean()), 3) if strong.any() else None]
        out["f4 sugar on 3-O | radical < half of Y0"] = [int((~strong).sum()), round(float(fl.loc[~strong, "sugar_on_3"]
                                                                                          .mean()), 3) if (~strong).any() else None]
    for k in range(2, 6):
        fired = table[table["g1"] >= k]
        out[f"g1 donors >= {k - 1} | {k} waters in a row"] = [int(len(fired)), round(float(
            (fired["donors"] >= k - 1).mean()), 3) if len(fired) else None]
    report["train"] = out
    stamp(f"train checks: {json.dumps(out)}")


BENCH_RULES = ("m1@0.2", "f4@0.05", "f3@0.2")  # m1 fires at 0.5 whatever the column's level; f4 at 5%, f3 at 20%


def located_run(name: str) -> Path:
    """A mounted dataset's run directory (casmi26-simdump or casmi26-devsim), or the local run"""
    import glob
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}/candidates.parquet", recursive=True))
    if hits:
        return Path(hits[0]).parent
    local = {"casmi26-simdump": "runs/20261114T191502Z-simdump", "casmi26-devsim": "runs/20261114T200733Z-devsim"}
    return Path(local[name])


def outcome(order: np.ndarray, is_answer: np.ndarray) -> float:
    flags = is_answer[order][:25]
    return 1.0 / (int(np.flatnonzero(flags)[0]) + 1) if flags.any() else 0.0


def demote(order: np.ndarray, mates: np.ndarray, demoted: np.ndarray) -> np.ndarray:
    """`order` with the formula's demoted members moved below its kept ones, each keeping its place in `order`"""
    order = np.array(order)
    slots = np.flatnonzero(mates[order])  # positions in `order` the formula's members hold
    members = order[slots]
    order[slots] = members[np.argsort(demoted[members], kind="stable")]
    return order


def evaluate_run(meta: pd.DataFrame, name: str, splits: list, panel: bool, report: dict) -> None:
    run = located_run(name)
    molecules = pd.read_parquet(run / "molecules.parquet")
    window = pq.read_table(run / "candidates.parquet", filters=[("source", "=", "window")]).to_pandas()
    window = window[window["split"].isin(splits)]
    answers = meta.groupby("inchikey14")["normalized_smiles"].first() if not panel else \
        meta[meta["ingest_lib"] == "enveda-np-examples"].groupby("inchikey14")["normalized_smiles"].first()
    if panel:
        rows_of = meta[meta["ingest_lib"] == "enveda-np-examples"]
        library_of = {k: "enveda-np-examples" for k in molecules["inchikey14"]}
    else:
        library_of = dict(zip(molecules["inchikey14"], molecules["library"]))
        rows_of = meta[meta["inchikey14"].isin(set(library_of)) & meta["adduct"].isin(feat.TEST_ADDUCTS)]
        rows_of = rows_of[[library_of.get(k) == l for k, l in zip(rows_of["inchikey14"], rows_of["ingest_lib"])]]
        rows_of = rows_of.sort_values("row").groupby("inchikey14").head(16)
    peaks = tax.read_peaks(rows_of["row"].to_numpy())
    spectra = {key: s for (library, key), s in feat.spectra_by_key(rows_of, peaks).items()}
    plans, needed = [], []
    for split in splits:
        chosen = molecules[molecules["split"] == split]
        if SMOKE:
            chosen = chosen.head(30)
        for molecule, answer_key in zip(chosen["molecule"], chosen["inchikey14"]):
            rows = window[(window["split"] == split) & (window["molecule_id"] == molecule)].sort_values("reranked")
            answer = answers.get(answer_key)
            if answer is None or rows.empty:
                continue
            plans.append((split, molecule, answer_key, answer, rows.reset_index(drop=True)))
            needed.append(answer)
            needed.extend(rows["smiles"].tolist())
    keys = tax.keyed(needed)
    facts = describe_many(sorted(set(needed)))
    stamp(f"{name}: {len(plans)} windows, {len(facts):,} structures described")
    columns = [f"{rule}@{level}" for rule in RULES + ["m1"] for level in LEVELS]
    summary, bench = {}, {}
    per_split = {split: {c: {"fires": 0, "conf": [0, 0], "safe": [0, 0], **{str(w): [] for w in ("filter",) +
                                                                        feat.REPLAY_WEIGHTS}} for c in columns}
                 for split in splits}
    bench_rows = {split: {"bench": [], "bench+g1": [], "g1": []} for split in splits}
    for split, molecule, answer_key, answer, rows in plans:
        target = keys.get(answer)
        is_answer = np.array([keys.get(s) == target for s in rows["smiles"]])
        if not is_answer.any():
            continue
        first = int(np.flatnonzero(is_answer)[0])
        formula = rows["formula"].iloc[first]
        mates = (rows["formula"] == formula).to_numpy()
        values = {c: np.full(len(rows), np.nan) for c in columns}
        molecule_spectra = spectra.get(answer_key, [])
        for i, smiles in enumerate(rows["smiles"]):
            if not mates[i] or facts.get(smiles) is None:
                continue
            seen = evidence(facts[smiles], molecule_spectra)
            for level in LEVELS:
                for rule, value in scores(facts[smiles], seen, level).items():
                    values[f"{rule}@{level}"][i] = value
        base_order = np.array(feat.replay(rows, {}))
        base = outcome(base_order, is_answer)
        demoted_any = np.zeros(len(rows), dtype=bool)
        for c in columns:
            v = values[c]
            known = np.isfinite(v) & mates
            entry = per_split[split][c]
            if known.sum() < 2 or np.nanmax(v[known]) == np.nanmin(v[known]):
                for w in ("filter",) + feat.REPLAY_WEIGHTS:
                    entry[str(w)].append(0.0)
                continue
            entry["fires"] += 1
            ahead = [i for i in np.flatnonzero(mates) if i < first and np.isfinite(v[i])]
            if np.isfinite(v[first]):
                if ahead:
                    entry["conf"][0] += sum(int(v[first] > v[i]) for i in ahead)
                    entry["conf"][1] += len(ahead)
                else:
                    later = [i for i in np.flatnonzero(mates) if i > first and np.isfinite(v[i])][:1]
                    entry["safe"][0] += sum(int(v[first] > v[i]) for i in later)
                    entry["safe"][1] += len(later)
            scored = rows.copy()
            scored["rule"] = v
            for w in feat.REPLAY_WEIGHTS:
                entry[str(w)].append(outcome(np.array(feat.replay(scored, {"rule": w})), is_answer) - base)
            demoted = known & (v < np.nanmax(v[known]))
            entry["filter"].append(outcome(demote(base_order, mates, demoted), is_answer) - base)
            if c in BENCH_RULES or (c.startswith("m1@") and c == "m1@0.2"):
                demoted_any |= demoted
        g1 = values["g1@0.01"]
        scored = rows.copy()
        scored["g1"] = g1
        g1_order = np.array(feat.replay(scored, {"g1": 0.5})) if np.isfinite(g1[mates]).sum() >= 2 else base_order
        bench_rows[split]["g1"].append(outcome(g1_order, is_answer) - base)
        bench_rows[split]["bench"].append(outcome(demote(base_order, mates, demoted_any), is_answer) - base)
        bench_rows[split]["bench+g1"].append(outcome(demote(g1_order, mates, demoted_any), is_answer) - base)
    for c in columns:
        summary[c] = {split: {"fires": per_split[split][c]["fires"],
                              "confusion_right": f"{per_split[split][c]['conf'][0]}/{per_split[split][c]['conf'][1]}",
                              "safe_right": f"{per_split[split][c]['safe'][0]}/{per_split[split][c]['safe'][1]}",
                              **{str(w): [round(float(np.mean(v)) if v else 0.0, 4), int(np.sum(np.array(v) > 1e-9)),
                                          int(np.sum(np.array(v) < -1e-9))]
                                 for w, v in per_split[split][c].items() if w not in ("fires", "conf", "safe")}}
                      for split in splits}
    for label in ("bench", "bench+g1", "g1"):
        bench[label] = {split: [round(float(np.mean(v)) if v else 0.0, 4), int(np.sum(np.array(v) > 1e-9)),
                                int(np.sum(np.array(v) < -1e-9)), len(v)] for split, v in
                        ((s, bench_rows[s][label]) for s in splits)}
    report[name] = {"rules": summary, "benchmark": bench}
    stamp(f"{name} benchmark (mean change, up, down, molecules): {json.dumps(bench)}")
    for c in columns:
        stamp(f"{name} {c}: {json.dumps(summary[c])}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"smoke": SMOKE}
    meta = tax.read_meta()
    window = pq.read_table(located_run("casmi26-simdump") / "candidates.parquet", columns=["key"],
                           filters=[("source", "=", "window")]).to_pandas()
    excluded = set(meta.loc[meta["ingest_lib"] == "enveda-np-examples", "inchikey14"]) | set(window["key"].astype(str))
    steps = [("train", lambda: train_checks(meta, excluded, report)),
             ("panel", lambda: evaluate_run(meta, "casmi26-simdump", tax.PANEL_SPLITS, True, report)),
             ("development", lambda: evaluate_run(meta, "casmi26-devsim", ["dnovel", "drecord", "doutside"], False,
                                                  report))]
    for label, step in steps:
        try:
            step()
        except Exception as error:  # one part failing still leaves the others' readings
            import traceback
            traceback.print_exc()
            report[f"{label}_error"] = repr(error)
        (OUT / "isomer_class_rules.json").write_text(json.dumps(report, indent=1, default=str))
    stamp("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
