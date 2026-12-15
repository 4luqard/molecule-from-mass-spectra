#!/usr/bin/env python3
"""The fragmentation-chain consistency filter for isomers (the user's request of 19 Nov; docs/isomer-spectral-veto.md,
its section and bar): the measured spectrum turned into a graph of known neutral losses rooted at the precursor, and
each isomer walked down it, each loss taken from the atoms the earlier losses on its path left.

Graph (per spectrum): peaks at PEAK_FLOOR of the base peak or more (the MAX_PEAKS strongest), the precursor as the root;
an edge from a parent (root or peak) to a lower peak whose difference is a LOSSES neutral within the tolerance; the
adduct's own neutral free from the root; a node's composition is the precursor's less its path's losses, an edge going
negative in any element dropped; only nodes the root reaches are kept, each with its depth (losses from the root).
Walk (per isomer): a state is the set of heavy atoms the path removed; a step is followable from a state when one of
the isomer's groups that can leave as that neutral lies wholly among the atoms left (sugar units: their atoms less the
glycosidic oxygen that stays). Score: the depth-weighted count of the nodes the isomer cannot reach, over the
molecule's spectra, counting only nodes some member of the formula reaches ("relative"); also the absolute count (every
node) and the first failures only (nodes whose parent the isomer reaches), as diagnostics.

Read per split on the answer's formula's window members, in main's replayed order: how often the answer and the wrong
members above it are fully consistent; main's confusion and safe pairs by who is consistent (the coin-flip check); the
veto (when at least K members are fully consistent the others move below them, K = 1, 2, 3); the score as an isomer
ranking (MRR among the members) and as a re-rank term (0.25, 0.5, 1).

Usage (Kaggle, CPU): python3 scripts/kaggle/job_on_kaggle.py --kernel turhantas/casmi26-job-chain
    --dataset turhantas/casmi26-simdump --dataset turhantas/casmi26-devsim --only scripts/studies/isomer_taxonomy.py
    --only scripts/studies/isomer_features.py --only scripts/studies/isomer_class_rules.py --only scripts/studies/isomer_chain_filter.py
    scripts/studies/isomer_chain_filter.py [--smoke]
Writes job/isomer_chain_filter.json and job/chain_members.parquet.
"""
import json
import re
import sys
import time
from functools import lru_cache
from multiprocessing import Pool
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
SMOKE = "--smoke" in sys.argv
OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output/chain")
PEAK_FLOOR, MAX_PEAKS = 0.02, 60
TOLERANCE_DA, TOLERANCE_PPM = 0.005, 12.0
SPECTRA_PER_MOLECULE = 16
MAX_STATES = 48  # removed-atom sets kept per node and isomer
KS = (1, 2, 3)
PRIMARY_K = 2
REPLAY_WEIGHTS = (0.25, 0.5, 1.0)
MOLECULES_PER_SPLIT = 15 if SMOKE else None
MASS = {"C": 12.0, "H": 1.00782503207, "N": 14.00307400443, "O": 15.99491461957, "S": 31.97207100, "P": 30.97376163,
        "Na": 22.98976928, "K": 38.96370649, "Cl": 34.968852682, "Br": 78.9183371, "F": 18.99840322, "I": 126.904473}
LOSSES = {  # neutral: (composition, [(SMARTS, the matched atoms it removes)])
    "H2O": ("H2O", [("[OX2H1]", (0,))]),
    "NH3": ("NH3", [("[NX3;H2]", (0,))]),
    "CO": ("CO", [("[#6]=[OX1]", (0, 1)), ("c[OX2H1]", (0, 1)), ("[#6;R][OX2;R]", (0, 1))]),
    "CH3": ("CH3", [("[CH3][O,N,S]", (0,))]),
    "CH4": ("CH4", [("[CH3]", (0,))]),
    "CH2O": ("CH2O", [("[CH3][OX2]", (0, 1)), ("[CH2][OX2H1]", (0, 1)), ("[OX2][CH2][OX2]", (1, 0))]),
    "CH3OH": ("CH4O", [("[CH3][OX2]", (0, 1))]),
    "CO2": ("CO2", [("[CX3](=[OX1])[OX2]", (0, 1, 2))]),
    "HCOOH": ("CH2O2", [("[CX3](=[OX1])[OX2H1]", (0, 1, 2))]),
    "C2H2O": ("C2H2O", [("[CH3][CX3]=[OX1]", (0, 1, 2))]),
    "C2H4O2": ("C2H4O2", [("[CH3][CX3](=[OX1])[OX2]", (0, 1, 2, 3))]),
    "C2H4": ("C2H4", [("[CX4;!H0][CX4;!H0]", (0, 1))]),
    "C4H8": ("C4H8", [("[CH3][CX3]([CH3])=[CX3][CX4]", (0, 1, 2, 3)), ("[CH3][CX4]([CH3])[CX4,CX3]", (0, 1, 2, 3))]),
    "C5H8": ("C5H8", [("[CH3][CX3]([CH3])=[CX3][CX4]", (0, 1, 2, 3, 4))]),
    "SO3": ("SO3", [("[OX2][SX4](=[OX1])(=[OX1])[OX2H1,OX1-]", (1, 2, 3, 4))]),
    "HCN": ("CHN", [("[#6]~[#7]", (0, 1))]),
}
SUGARS = {"hexose": "C6H10O5", "deoxyhexose": "C6H10O4", "pentose": "C5H8O4", "uronic": "C6H8O6"}
SUGAR_PAIRS = {"hexose+deoxyhexose": ("hexose", "deoxyhexose"), "hexose+hexose": ("hexose", "hexose"),
               "hexose+pentose": ("hexose", "pentose"), "pentose+pentose": ("pentose", "pentose"),
               "deoxyhexose+deoxyhexose": ("deoxyhexose", "deoxyhexose"), "uronic+hexose": ("uronic", "hexose")}
ADDUCTS = {  # adduct: (composition added to M, the adduct's own neutral lost free from the root)
    "[M+H]+": ({"H": 1}, None), "[M-H2O+H]+": ({"H": -1, "O": -1}, None), "[M-2H2O+H]+": ({"H": -3, "O": -2}, None),
    "[M+NH4]+": ({"N": 1, "H": 4}, "NH3"), "[M+Na]+": ({"Na": 1}, None), "[M+K]+": ({"K": 1}, None),
    "[M-H]-": ({"H": -1}, None), "[M-H2O-H]-": ({"H": -3, "O": -1}, None),
    "[M+CH2O2-H]-": ({"C": 1, "H": 1, "O": 2}, "CH2O2"), "[M+Cl]-": ({"Cl": 1}, "HCl"),
}
_compiled = {name: [(Chem.MolFromSmarts(s), removed) for s, removed in mechanisms]
             for name, (_, mechanisms) in LOSSES.items()}


def stamp(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def composition(formula: str) -> dict:
    out = {}
    for element, count in re.findall(r"([A-Z][a-z]?)(\d*)", formula or ""):
        out[element] = out.get(element, 0) + (int(count) if count else 1)
    return out


def mass_of(parts: dict) -> float:
    return float(sum(MASS[e] * n for e, n in parts.items()))


def minus(a: dict, b: dict) -> dict | None:
    out = dict(a)
    for element, count in b.items():
        out[element] = out.get(element, 0) - count
        if out[element] < 0:
            return None
    return out


NEUTRALS = {name: composition(formula) for name, (formula, _) in LOSSES.items()}
NEUTRALS.update({name: composition(formula) for name, formula in SUGARS.items()})
NEUTRALS.update({name: {e: composition(SUGARS[a]).get(e, 0) + composition(SUGARS[b]).get(e, 0)
                        for e in set(composition(SUGARS[a])) | set(composition(SUGARS[b]))}
                 for name, (a, b) in SUGAR_PAIRS.items()})
NEUTRAL_NAMES = sorted(NEUTRALS)
NEUTRAL_MASSES = np.array([mass_of(NEUTRALS[n]) for n in NEUTRAL_NAMES])
FREE = {"NH3": composition("NH3"), "CH2O2": composition("CH2O2"), "HCl": composition("HCl")}


def loss_graph(mz: np.ndarray, intensity: np.ndarray, precursor: float, formula: str, adduct: str):
    """The measured loss graph of one spectrum: nodes [(m/z, depth, composition)], node 0 the root (and node 1 the
    adduct's free child, if any), edges [(parent, child, neutral or None for free)]; None if the adduct is unknown"""
    if adduct not in ADDUCTS or not np.isfinite(precursor):
        return None
    added, free = ADDUCTS[adduct]
    root = composition(formula)
    for element, count in added.items():
        root[element] = root.get(element, 0) + count
    if any(v < 0 for v in root.values()):
        return None
    keep = (intensity >= PEAK_FLOOR * intensity.max()) & (mz < precursor - 1.0) if len(intensity) else np.zeros(0, bool)
    order = np.argsort(-intensity[keep])[:MAX_PEAKS]
    peaks = np.sort(mz[keep][order])[::-1]  # high to low
    nodes = [(float(precursor), 0, root)]
    edges = []
    if free:
        child = minus(root, FREE[free])
        if child is not None:
            nodes.append((float(precursor - mass_of(FREE[free])), 0, child))
            edges.append((0, 1, None))
    parents = list(range(len(nodes)))
    for value in peaks:
        if free and abs(value - nodes[1][0]) <= max(TOLERANCE_DA, value * TOLERANCE_PPM * 1e-6):
            continue  # the adduct's free child itself ([M+H]+ of an ammonium adduct): not a structural loss
        incoming, found = [], None
        for parent in parents:
            parent_mz, depth, parts = nodes[parent]
            difference = parent_mz - value
            limit = max(TOLERANCE_DA, parent_mz * TOLERANCE_PPM * 1e-6)
            for index in np.flatnonzero(np.abs(NEUTRAL_MASSES - difference) <= limit):
                name = NEUTRAL_NAMES[index]
                child = minus(parts, NEUTRALS[name])
                if child is None:
                    continue
                if found is None:
                    found = (depth + 1, child)
                elif child != found[1]:
                    continue
                incoming.append((parent, name))
        if found is None:
            continue
        nodes.append((float(value), found[0], found[1]))
        child_index = len(nodes) - 1
        edges.extend((parent, child_index, name) for parent, name in incoming)
        parents.append(child_index)
    depth = {0: 0}  # the fewest losses from the root
    for parent, child, name in sorted(edges, key=lambda e: -nodes[e[0]][0]):
        if parent in depth:
            step = depth[parent] + (0 if name is None else 1)
            depth[child] = min(depth.get(child, step), step)
    nodes = [(m, depth.get(i, 0), parts) for i, (m, _, parts) in enumerate(nodes)]
    return nodes, edges


@lru_cache(maxsize=200_000)
def groups_of(smiles: str):
    """An isomer's leaving groups: {neutral: [frozenset of removed heavy atoms]} and its sugar units [(removed atoms,
    kind, the units it hangs on)]; None if RDKit cannot read it"""
    molecule = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if molecule is None:
        return None
    found = {}
    for name, mechanisms in _compiled.items():
        sets = set()
        for pattern, removed in mechanisms:
            for match in molecule.GetSubstructMatches(pattern, uniquify=False, maxMatches=500):
                sets.add(frozenset(match[i] for i in removed))
        found[name] = sorted(sets, key=sorted)
    units = []
    for unit in tax.sugar_units(molecule):
        if unit["attachment"] not in ("O", "link", "acyl", "N"):
            continue
        removed = set(unit["atoms"]) - ({unit["anomeric_oxygen"]} if unit["anomeric_oxygen"] is not None else set())
        heavy = {}
        for index in removed:
            symbol = molecule.GetAtomWithIdx(index).GetSymbol()
            heavy[symbol] = heavy.get(symbol, 0) + 1
        kind = {(6, 5): "hexose", (6, 4): "deoxyhexose", (5, 4): "pentose", (6, 6): "uronic"}.get(
            (heavy.get("C", 0), heavy.get("O", 0)))
        if kind is None or set(heavy) - {"C", "O"}:
            continue
        units.append({"removed": frozenset(removed), "kind": kind, "anomeric_oxygen": unit["anomeric_oxygen"],
                      "atoms": frozenset(unit["atoms"])})
    for unit in units:  # the unit each one hangs on: the one holding an atom its glycosidic oxygen binds
        unit["on"] = None
        if unit["anomeric_oxygen"] is None:
            continue
        neighbours = {n.GetIdx() for n in molecule.GetAtomWithIdx(unit["anomeric_oxygen"]).GetNeighbors()}
        for other_index, other in enumerate(units):
            if other is not unit and (neighbours & other["removed"]):
                unit["on"] = other_index
    sugar = {name: [u["removed"] for u in units if u["kind"] == name] for name in SUGARS}
    for name, (a, b) in SUGAR_PAIRS.items():
        sugar[name] = [units[i]["removed"] | u["removed"] for u in units if u["on"] is not None
                       for i in [u["on"]] if {units[i]["kind"], u["kind"]} == {a, b} or (a == b == u["kind"] == units[i]["kind"])]
    found.update(sugar)
    return found


def walk(groups: dict, nodes: list, edges: list) -> np.ndarray:
    """Which nodes the isomer reaches (bool per node), following the edges high m/z to low from the root"""
    states = [set() for _ in nodes]
    states[0].add(frozenset())
    reached = np.zeros(len(nodes), bool)
    reached[0] = True
    by_child = {}
    for parent, child, name in edges:
        by_child.setdefault(child, []).append((parent, name))
    for child in range(1, len(nodes)):  # nodes are numbered high m/z to low
        for parent, name in by_child.get(child, []):
            if not states[parent]:
                continue
            for state in list(states[parent]):
                if name is None:
                    states[child].add(state)
                    continue
                for group in groups.get(name, []):
                    if not (group & state):
                        states[child].add(state | group)
                        if len(states[child]) >= MAX_STATES:
                            break
                if len(states[child]) >= MAX_STATES:
                    break
        reached[child] = bool(states[child])
    return reached


def score_group(members: list, graphs: list, cache: dict) -> dict:
    """The formula's members against the molecule's loss graphs: per member, the relative score (nodes some member
    reaches), the absolute score and the first failures, each depth-weighted and summed over the spectra; NaN for a
    member RDKit cannot read. `cache` keeps each (structure, graph)'s walk for the molecule's other splits."""
    n = len(members)
    relative, absolute, first = np.zeros(n), np.zeros(n), np.zeros(n)
    steps = [{} for _ in range(n)]
    readable = np.array([groups_of(s) is not None for s in members])
    nodes_read = 0
    for g, (nodes, edges) in enumerate(graphs):
        if len(nodes) <= 1:
            continue
        depth = np.array([d for _, d, _ in nodes], float)
        for i, s in enumerate(members):
            if readable[i] and (s, g) not in cache:
                cache[(s, g)] = walk(groups_of(s), nodes, edges)
        reach = np.array([cache[(s, g)] if readable[i] else np.zeros(len(nodes), bool)
                          for i, s in enumerate(members)])
        real = np.array([d > 0 for _, d, _ in nodes])  # the root and the adduct's free child are not peaks
        anyone = reach[readable].any(axis=0) if readable.any() else np.zeros(len(nodes), bool)
        nodes_read += int(real.sum())
        absolute += ((~reach) & real) @ depth
        relative += ((~reach) & real & anyone) @ depth
        parent_reached = np.zeros((n, len(nodes)), bool)
        for parent, child, name in edges:
            parent_reached[:, child] |= reach[:, parent]
            if name is not None:  # each step by its neutral: followed (child reached) or failed, per member
                for i in np.flatnonzero(reach[:, parent]):
                    steps[i].setdefault(name, [0, 0])[0 if reach[i, child] else 1] += 1
        first += ((~reach) & real & parent_reached) @ depth
    for values in (relative, absolute, first):
        values[~readable] = np.nan
    return {"relative": relative, "absolute": absolute, "first": first, "nodes": nodes_read, "steps": steps}


def spectra_of(meta: pd.DataFrame, molecules: pd.DataFrame, panel: bool) -> dict:
    """Each answer key's spectra [(m/z, intensity, precursor m/z, adduct)], its first SPECTRA_PER_MOLECULE rows"""
    if panel:
        rows = meta[(meta["ingest_lib"] == "enveda-np-examples") & meta["inchikey14"].isin(set(molecules["inchikey14"]))]
    else:
        library_of = dict(zip(molecules["inchikey14"], molecules["library"]))
        rows = meta[meta["inchikey14"].isin(set(library_of)) & meta["adduct"].isin(set(ADDUCTS))]
        rows = rows[[library_of.get(k) == l for k, l in zip(rows["inchikey14"], rows["ingest_lib"])]]
    rows = rows.sort_values("row").groupby("inchikey14").head(SPECTRA_PER_MOLECULE)
    peaks = tax.read_peaks(rows["row"].to_numpy())
    out = {}
    for row, key, adduct, precursor in zip(rows["row"], rows["inchikey14"], rows["adduct"], rows["precursor_mz"]):
        mz, intensity = peaks[int(row)]
        out.setdefault(key, []).append((mz, intensity, float(precursor), str(adduct)))
    return out


def read_molecule(task: tuple) -> list:
    """Every split's answer-formula members of one molecule, scored (run in a worker)"""
    spectra, formula, plans = task
    graphs = [g for g in (loss_graph(mz, it, precursor, formula, adduct) for mz, it, precursor, adduct in spectra)
              if g is not None]
    out, cache = [], {}
    for split, molecule, members in plans:
        scored = score_group(members, graphs, cache)
        out.append((split, molecule, scored, len(graphs)))
    return out


def evaluate_run(meta: pd.DataFrame, name: str, splits: list, panel: bool, report: dict, frames: list) -> None:
    run = rules.located_run(name)
    molecules = pd.read_parquet(run / "molecules.parquet")
    window = pq.read_table(run / "candidates.parquet", filters=[("source", "=", "window")]).to_pandas()
    window = window[window["split"].isin(splits)]
    groups = {key: rows for key, rows in window.groupby(["split", "molecule_id"])}
    source = meta[meta["ingest_lib"] == "enveda-np-examples"] if panel else meta
    answers = source[source["inchikey14"].isin(set(molecules["inchikey14"]))].groupby("inchikey14")[
        "normalized_smiles"].first().to_dict()
    spectra = spectra_of(meta, molecules.drop_duplicates("molecule"), panel)
    plans = []
    for split in splits:
        chosen = molecules[molecules["split"] == split]
        if MOLECULES_PER_SPLIT:
            chosen = chosen.head(MOLECULES_PER_SPLIT)
        for molecule, key in zip(chosen["molecule"], chosen["inchikey14"]):
            rows = groups.get((split, molecule))
            if rows is None or key not in answers:
                continue
            plans.append((split, molecule, key, rows.sort_values("reranked", kind="stable").reset_index(drop=True)))
    keys = tax.keyed([answers[k] for _, _, k, _ in plans] + [s for *_, rows in plans for s in rows["smiles"]])
    windows, tasks = {}, {}
    for split, molecule, key, rows in plans:
        target = keys.get(answers[key])
        is_answer = np.array([keys.get(s) == target for s in rows["smiles"]]) if target else np.zeros(len(rows), bool)
        if not is_answer.any():
            continue
        formula = rows["formula"].iloc[int(np.flatnonzero(is_answer)[0])]
        mates = (rows["formula"] == formula).to_numpy()
        order = np.array(feat.replay(rows, {}))
        windows[(split, molecule)] = (rows, order, is_answer, mates)
        task = tasks.setdefault(key, (spectra.get(key, []), formula, []))
        task[2].append((split, molecule, rows["smiles"].to_numpy()[mates].tolist()))
    stamp(f"{name}: {len(windows)} windows, {len(tasks)} molecules to walk")
    with Pool(4) as pool:
        results = pool.map(read_molecule, list(tasks.values()), chunksize=4)
    records = []
    for found in results:
        for split, molecule, scored, n_graphs in found:
            rows, order, is_answer, mates = windows[(split, molecule)]
            position = np.empty(len(rows), int)
            position[order] = np.arange(len(rows))
            for k, slot in enumerate(np.flatnonzero(mates)):
                records.append({"run": name, "split": split, "molecule": molecule, "slot": int(slot),
                                "smiles": rows["smiles"].iloc[slot], "is_answer": bool(is_answer[slot]),
                                "position": int(position[slot]), "relative": scored["relative"][k],
                                "absolute": scored["absolute"][k], "first": scored["first"][k],
                                "nodes": scored["nodes"], "graphs": n_graphs,
                                "steps": json.dumps(scored["steps"][k])})
    frame = pd.DataFrame(records)
    frames.append(frame)
    report[f"{name} steps by neutral"] = steps_by_neutral(frame)
    stamp(f"{name} steps by neutral [followed, failed] (answers | wrong members): "
          f"{json.dumps(report[f'{name} steps by neutral'])}")
    report[name] = {"windows": len(windows), **{split: summarise(frame[frame["split"] == split], windows, split)
                                                for split in splits}}
    for split in splits:
        stamp(f"{name} {split}: {json.dumps(report[name][split])}")


def steps_by_neutral(frame: pd.DataFrame) -> dict:
    """Over one split per molecule (the first read), the steps each neutral offered from a reached parent, followed
    and failed, for answers and for wrong members: which losses the right structure cannot take"""
    first_split = frame["split"].iloc[0] if len(frame) else None
    out = {"answer": {}, "wrong": {}}
    for is_answer, steps in zip(frame.loc[frame["split"] == first_split, "is_answer"],
                                frame.loc[frame["split"] == first_split, "steps"]):
        target = out["answer" if is_answer else "wrong"]
        for name, (followed, failed) in json.loads(steps).items():
            entry = target.setdefault(name, [0, 0])
            entry[0] += followed
            entry[1] += failed
    for target in out.values():
        for name, (followed, failed) in target.items():
            target[name] = [followed, failed, round(failed / max(followed + failed, 1), 3)]
    return out


def summarise(frame: pd.DataFrame, windows: dict, split: str) -> dict:
    """The consistency counts, the pairs, the vetoes and the score as a ranking and a re-rank term, for one split"""
    out = {"molecules": int(frame["molecule"].nunique()), "with_graph_nodes": 0, "answer_consistent": 0,
           "answers_read": 0, "above_consistent": 0, "above": 0, "wrong_consistent": 0, "wrong": 0,
           "confusion": {"answer_only": 0, "rival_only": 0, "both": 0, "neither": 0},
           "safe": {"answer_only": 0, "rival_only": 0, "both": 0, "neither": 0}}
    vetoes = {k: [] for k in KS}
    soft = {w: [] for w in REPLAY_WEIGHTS}
    ranks = {"chain": [], "position": [], "sim0": [], "sim1": []}
    for molecule, members in frame.groupby("molecule", sort=False):
        rows, order, is_answer, mates = windows[(split, molecule)]
        score = members["relative"].to_numpy(float)
        answer = members["is_answer"].to_numpy(bool)
        position = members["position"].to_numpy()
        if members["nodes"].iloc[0] > 0:
            out["with_graph_nodes"] += 1
        consistent = np.isfinite(score) & (score == 0)
        base = rules.outcome(order, is_answer)
        if np.isfinite(score[answer]).any():
            out["answers_read"] += 1
            out["answer_consistent"] += int(consistent[answer].any())
            first_answer = position[answer].min()
            above = (~answer) & (position < first_answer) & np.isfinite(score)
            out["above"] += int(above.sum())
            out["above_consistent"] += int((above & consistent).sum())
            out["wrong"] += int(((~answer) & np.isfinite(score)).sum())
            out["wrong_consistent"] += int(((~answer) & consistent).sum())
            a = bool(consistent[answer].any())
            pairs = [("confusion", i) for i in np.flatnonzero(above)]
            if not above.any():
                later = [i for i in np.argsort(position) if not answer[i] and np.isfinite(score[i])][:1]
                pairs = [("safe", i) for i in later]
            for kind, i in pairs:
                r = bool(consistent[i])
                label = "both" if a and r else "answer_only" if a else "rival_only" if r else "neither"
                out[kind][label] += 1
        for k in KS:
            demoted = np.zeros(len(rows), bool)
            if consistent.sum() >= k:
                demoted[members["slot"].to_numpy()] = ~consistent & np.isfinite(score)
            vetoes[k].append(rules.outcome(rules.demote(order, mates, demoted), is_answer) - base
                             if demoted.any() else 0.0)
        column = np.full(len(rows), np.nan)
        column[members["slot"].to_numpy()] = -score
        scored = rows.copy()
        scored["chain"] = column
        for w in REPLAY_WEIGHTS:
            soft[w].append(rules.outcome(np.array(feat.replay(scored, {"chain": w})), is_answer) - base)
        ranks["chain"].append(feat.expected_rr(-score, answer))
        ranks["position"].append(feat.expected_rr(-position.astype(float), answer))
        for column_name in ("sim0", "sim1"):
            values = rows[column_name].to_numpy(float)[members["slot"].to_numpy()]
            ranks[column_name].append(feat.expected_rr(values, answer))
    one_sided = out["confusion"]["answer_only"] + out["confusion"]["rival_only"]
    out["confusion_answer_share_when_one_consistent"] = round(out["confusion"]["answer_only"] / one_sided, 3) \
        if one_sided else None

    def reading(values):
        values = np.array(values) if values else np.zeros(1)
        return [round(float(values.mean()), 4), int((values > 1e-9).sum()), int((values < -1e-9).sum())]
    out["veto"] = {str(k): reading(v) for k, v in vetoes.items()}
    out["soft"] = {str(w): reading(v) for w, v in soft.items()}
    out["isomer_mrr"] = {name: round(float(np.mean(v)), 4) if v else None for name, v in ranks.items()}
    return out


def bar(report: dict) -> dict:
    panel, dev = report["casmi26-simdump"], report["casmi26-devsim"]
    out = {}
    for label, part in (("veto K=2", lambda r: r["veto"][str(PRIMARY_K)]), ("soft 0.5", lambda r: r["soft"]["0.5"])):
        p = {s: part(panel[s]) for s in tax.PANEL_SPLITS}
        d = {s: part(dev[s]) for s in ("dnovel", "drecord", "doutside")}
        checks = {"novel+np net >= 3": sum(p[s][1] - p[s][2] for s in ("novel", "np")) >= 3,
                  "lowdoc, outside not down": all(p[s][0] >= 0 for s in ("lowdoc", "outside")),
                  "development net >= 0": sum(d[s][1] - d[s][2] for s in d) >= 0,
                  "no development split down": all(d[s][0] >= 0 for s in d),
                  "mean over seven >= +0.003": float(np.mean([v[0] for v in [*p.values(), *d.values()]])) >= 0.003}
        out[label] = {"checks": checks, "passes": all(checks.values())}
    shares = [panel[s]["confusion_answer_share_when_one_consistent"] for s in tax.PANEL_SPLITS] + \
             [dev[s]["confusion_answer_share_when_one_consistent"] for s in ("dnovel", "drecord", "doutside")]
    out["coin flip check (answer share when one of a confusion pair is consistent)"] = shares
    return out


def self_check() -> dict:
    """Two C5H12O2 isomers against [M+H]+ losing two waters in a row: the diol follows both, the methoxy alcohol (one
    O-H) only the first; and an ammonium adduct's [M+H]+ peak must merge into its free child, not demand an NH2"""
    proton = 1.00727646677
    precursor = mass_of(composition("C5H12O2")) + proton
    water = mass_of(composition("H2O"))
    mz = np.array([precursor - water, precursor - 2 * water])
    graph = loss_graph(mz, np.array([1.0, 0.5]), precursor, "C5H12O2", "[M+H]+")
    scored = score_group(["OCCCC(O)C", "COCC(O)CC"], [graph], {})
    ammonium = mass_of(composition("C5H12O2")) + mass_of(composition("NH4")) - 0.00054857990
    graph2 = loss_graph(np.array([ammonium - mass_of(composition("NH3")), precursor - water]), np.array([1.0, 0.8]),
                        ammonium, "C5H12O2", "[M+NH4]+")
    scored2 = score_group(["OCCCC(O)C", "COCC(O)CC"], [graph2], {})
    out = {"diol": float(scored["relative"][0]), "methoxy": float(scored["relative"][1]),
           "ammonium_nodes": len(graph2[0]), "ammonium_scores": scored2["relative"].tolist()}
    out["passes"] = out["diol"] == 0 and out["methoxy"] == 2 and out["ammonium_scores"] == [0.0, 0.0] \
        and out["ammonium_nodes"] == 3
    stamp(f"self check: {json.dumps(out)}")
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"smoke": SMOKE, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "neutrals": dict(zip(
        NEUTRAL_NAMES, np.round(NEUTRAL_MASSES, 6).tolist()))}
    report["self_check"] = self_check()
    meta = tax.read_meta()
    stamp(f"train metadata: {len(meta):,} rows")
    frames = []
    for name, splits, panel in (("casmi26-simdump", tax.PANEL_SPLITS, True),
                                ("casmi26-devsim", ["dnovel", "drecord", "doutside"], False)):
        started = time.time()
        evaluate_run(meta, name, splits, panel, report, frames)
        report[name]["seconds"] = round(time.time() - started, 1)
        (OUT / "isomer_chain_filter.json").write_text(json.dumps(report, indent=1, default=str))
    report["bar"] = bar(report)
    stamp(f"bar: {json.dumps(report['bar'])}")
    (OUT / "isomer_chain_filter.json").write_text(json.dumps(report, indent=1, default=str))
    pd.concat(frames, ignore_index=True).to_parquet(OUT / "chain_members.parquet", index=False)
    stamp("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
