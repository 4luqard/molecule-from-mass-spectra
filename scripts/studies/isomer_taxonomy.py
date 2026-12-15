#!/usr/bin/env python3
"""Which isomers does main lose to, and could a spectrum tell them apart at all? (the user's goal of 18 Nov: isomers
told apart by features of the chemistry, as the formula lists were, rather than by another fine-tuned model)

Part A, the taxonomy. On the panel's window dump (turhantas/casmi26-simdump: main's re-rank, every window isomer
simulated), a molecule whose answer (by the metric's key) is not first among its formula's window members is paired
with every member ranked above it (a confusion pair); a molecule whose answer is first is paired with its formula's
runner-up (a safe pair). Each pair is classed by its two structures:
  sugar     both glycosides with one aglycone: the sugars sit elsewhere or are linked otherwise
  position  one Murcko scaffold, one multiset of functional groups and sugars: a substituent elsewhere
  group     one Murcko scaffold, other functional groups or sugars
  skeleton  other Murcko scaffolds
and by the spectrum's differential evidence: the strongest peak only the answer's fragments explain against the
strongest only the rival's explain. Fragments are the pieces of one bond cut, two bonds of one ring cut, or a labile
bond (glycosidic, ester, amide) cut and then either within a piece; ions are a piece and its spectrum's charge carrier
with -1 to +1 hydrogens. The isomer oracle's gain (the answer first among its formula's members) is split by class.

Part B, the ceiling. In train's own libraries, triplets at matched conditions (library, formula, adduct, one collision
energy): a structure measured twice (A1, A2) and an isomer of it measured once (B1). Read: how often the replicate is
nearer than the isomer (cosine of square-rooted intensities), by the same classes. A class whose isomers are as near as
replicates cannot be told apart by any feature of the spectrum, whatever model or rule reads it.

Usage (Kaggle, CPU): python3 scripts/kaggle/job_on_kaggle.py --kernel turhantas/casmi26-job-isotax
    --dataset turhantas/casmi26-simdump --only scripts/studies/isomer_taxonomy.py scripts/studies/isomer_taxonomy.py [--smoke]
Writes job/isomer_taxonomy.json, job/taxonomy_pairs.parquet, job/taxonomy_molecules.parquet,
job/ceiling_triplets.parquet.
"""
import glob
import json
import sys
import time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
SMOKE = "--smoke" in sys.argv
SEED = 13
OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output/isotax")
TRAIN = Path("data/raw/train.parquet")
PANEL_SPLITS = ["novel", "np", "lowdoc", "outside"]
CEILING_LIBRARIES = ["enveda-180", "pluskal_ms2", "gnps", "riken", "massbank", "mona", "msdial", "spectraverse"]
CEILING_ADDUCTS = ["[M+H]+", "[M-H]-", "[M+Na]+"]
TRIPLETS_PER_LIBRARY = 150 if SMOKE else 3000
MOLECULES_PER_SPLIT = 25 if SMOKE else None
MAX_ATOMS = 160  # heavy atoms; larger structures are not fragmented (their evidence is unknown)
H_MASS = 1.00782503207
PROTON = 1.00727646677
ELECTRON = 0.00054857990
CARRIERS = {  # Da a fragment ion of each test adduct may add to its piece, carrying the charge
    "[M+H]+": (PROTON,), "[M-H2O+H]+": (PROTON,), "[M-2H2O+H]+": (PROTON,),
    "[M+NH4]+": (PROTON, 14.00307400443 + 4 * H_MASS - ELECTRON),
    "[M+Na]+": (22.98976928 - ELECTRON, PROTON), "[M+K]+": (38.96370649 - ELECTRON, PROTON),
    "[M-H]-": (-PROTON,), "[M-H2O-H]-": (-PROTON,), "[M+CH2O2-H]-": (-PROTON,),
    "[M+Cl]-": (34.968852682 + ELECTRON, -PROTON),
}
SHIFTS = (-1, 0, 1)  # hydrogens an ion may hold beyond its piece and carrier
TOLERANCE_DA, TOLERANCE_PPM = 0.004, 12.0
PEAK_FLOOR = 0.005  # relative intensity under which a peak is not read as evidence
EVIDENCE_LEVELS = (0.02, 0.05, 0.10)  # the strongest discriminating peak needed to call a pair's evidence
PERIODIC = Chem.GetPeriodicTable()

# Functional groups, counted as unique matches; the multiset of these and of the sugar units is a structure's groups.
GROUPS = {
    "carboxylic_acid": "[CX3](=O)[OX2H1]",
    "ester": "[#6][CX3](=O)[OX2H0][#6]",
    "lactone": "[#6][CX3;R](=O)[OX2H0;R][#6]",
    "methyl_ester": "[#6][CX3](=O)[OX2H0][CH3]",
    "acetyl_ester": "[CH3][CX3](=O)[OX2H0][#6]",
    "phenol": "[OX2H][c]",
    "alcohol_primary": "[OX2H][CH2][#6]",
    "alcohol_secondary": "[OX2H][CX4H1]([#6])[#6]",
    "alcohol_tertiary": "[OX2H][CX4H0]",
    "enol": "[OX2H][CX3]=[CX3]",
    "aryl_methoxy": "[c][OX2][CH3]",
    "alkyl_methoxy": "[CX4][OX2][CH3]",
    "methylenedioxy": "[OX2;R][CH2;R][OX2;R]",
    "aryl_ether": "[c][OX2][#6;!$([CH3]);!$([CH2;R]([OX2;R])[OX2;R])]",
    "alkyl_ether": "[CX4;!$([CH3])][OX2;!$(O[CX3]=O)][CX4;!$([CH3])]",
    "epoxide": "[#6;r3]1[OX2;r3][#6;r3]1",
    "ketone": "[#6][CX3](=O)[#6]",
    "aldehyde": "[CX3H1](=O)[#6]",
    "amide": "[NX3][CX3](=O)[#6]",
    "urea_carbamate": "[NX3][CX3](=O)[NX3,OX2]",
    "amine_primary": "[NX3H2;!$(N[#6]=[O,S,N]);!$(N-a)][CX4]",
    "aniline": "[NX3;H2,H1;!$(N[#6]=[O,S,N])][c]",
    "amine_secondary": "[NX3H1;!$(N[#6]=[O,S,N]);!$(N-a)]([CX4])[CX4]",
    "amine_tertiary": "[NX3H0;!$(N[#6]=[O,S,N]);!$(N-a);!$(N=*)]([CX4])([CX4])[CX4]",
    "quaternary_n": "[NX4+]",
    "n_methyl": "[CH3][NX3,nX3]",
    "pyridine_n": "[nX2]",
    "pyrrole_nh": "[nH]",
    "imine": "[CX3]=[NX2]",
    "nitro": "[N+](=O)[O-]",
    "nitrile": "C#N",
    "thioether": "[#6][SX2][#6]",
    "thiol": "[SX2H]",
    "sulfate": "[OX2][SX4](=O)(=O)[OX2H1,OX1-]",
    "sulfonyl": "[SX4](=O)(=O)",
    "phosphate": "[PX4](=O)([OX2])[OX2]",
    "fluorine": "[F]", "chlorine": "[Cl]", "bromine": "[Br]", "iodine": "[I]",
    "alkene": "[CX3]=[CX3]",
    "alkyne": "C#C",
    "exo_methylene": "[CX3H2]=[CX3]",
    "prenyl": "[CH3][CX3]([CH3])=[CX3H1][CH2]",
    "gem_dimethyl": "[CH3][CX4]([CH3])",
    "isopropyl": "[CH3][CX4H1]([CH3])[#6]",
    "catechol": "c([OX2H])c[OX2H]",
    "carbonyl_conjugated": "[#6][CX3](=O)[CX3,c]=,:[CX3,c]",
}
CLASSES = {  # compound classes for the report, first match wins
    "flavonoid": ["[#6]1(-[#6]2~[#6]~[#6]~[#6]~[#6]~[#6]~2)~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~[#6]~2~[#8]~1",
                  "[#6]1(-[#6]2~[#6]~[#6]~[#6]~[#6]~[#6]~2)~[#6]~[#8]~[#6]2~[#6]~[#6]~[#6]~[#6]~[#6]~2~[#6]~1",
                  "[#8]=[#6]1~[#6](=[#6]-[#6]2~[#6]~[#6]~[#6]~[#6]~[#6]~2)~[#8]~[#6]2~[#6]~[#6]~[#6]~[#6]~[#6]~2~1",
                  "[#8]=[#6;!R](-[#6;!R]~[#6;!R]-[c]1[c][c][c][c][c]1)-[c]1[c][c][c][c][c]1"],
    "coumarin": ["[#8]=[#6]1~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~[#6]~2~[#8]~1"],
    "steroid": ["[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]~1)~[#6]~[#6]~[#6]1~[#6]~2~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~1~2"],
}
SUGAR_C5 = {"CH2O": "hexose", "CH3": "deoxyhexose", "COO": "uronic", "none": "pentose"}

_patterns = {name: Chem.MolFromSmarts(smarts) for name, smarts in GROUPS.items()}
_classes = {name: [Chem.MolFromSmarts(s) for s in smarts] for name, smarts in CLASSES.items()}
_labile = [Chem.MolFromSmarts(s) for s in ("[CX3](=O)-[OX2]-[#6]", "[CX3](=O)-[NX3]")]  # bond between atoms 0 and 2
_morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_tautomers = None


def stamp(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def metric_key(smiles: str):
    """The metric's identity of a SMILES: the InChIKey14 of RDKit's canonical tautomer (metric.py)"""
    global _tautomers
    if _tautomers is None:
        _tautomers = rdMolStandardize.TautomerEnumerator()
    try:
        molecule = Chem.MolFromSmiles(smiles)
        return None if molecule is None else Chem.MolToInchiKey(_tautomers.Canonicalize(molecule))[:14]
    except (ValueError, RuntimeError, TypeError):
        return None


def sugar_units(molecule) -> list[dict]:
    """Pyranose and furanose rings: rings of 5 or 6 atoms, one of them an oxygen, the rest sp3 carbons, with an oxygen
    on at least 3 (pyranose) or 2 (furanose) ring carbons. Each unit: its atoms (ring, ring oxygens' substituents, the
    C5 group), its type (hexose, deoxyhexose, uronic, pentose, furanose), and how its anomeric carbon is attached
    (O to the aglycone, link to another sugar, acyl, C, N, free)."""
    rings = molecule.GetRingInfo().AtomRings()
    units = []
    for ring in rings:
        if len(ring) not in (5, 6):
            continue
        atoms = [molecule.GetAtomWithIdx(i) for i in ring]
        oxygens = [a for a in atoms if a.GetAtomicNum() == 8]
        carbons = [a for a in atoms if a.GetAtomicNum() == 6]
        if len(oxygens) != 1 or len(carbons) != len(ring) - 1:
            continue
        if any(a.GetHybridization() != Chem.HybridizationType.SP3 for a in carbons):
            continue
        ring_set = set(ring)
        exo_oxygen = {a.GetIdx(): [n for n in a.GetNeighbors() if n.GetIdx() not in ring_set and n.GetAtomicNum() == 8]
                      for a in carbons}
        if sum(1 for v in exo_oxygen.values() if v) < (3 if len(ring) == 6 else 2):
            continue
        ring_oxygen = oxygens[0]
        flank = [n for n in ring_oxygen.GetNeighbors() if n.GetIdx() in ring_set]
        if len(flank) != 2:
            continue

        def exo(atom):
            return [n for n in atom.GetNeighbors() if n.GetIdx() not in ring_set]

        def anomeric_score(atom):
            heavy = exo(atom)
            if any(n.GetAtomicNum() in (7, 8) for n in heavy):
                return 2
            if any(n.GetIsAromatic() for n in heavy):
                return 1
            return 0
        anomeric, c5 = sorted(flank, key=anomeric_score, reverse=True)
        members = set(ring)
        for carbon in carbons:
            if carbon.GetIdx() == anomeric.GetIdx():
                continue
            members.update(o.GetIdx() for o in exo_oxygen[carbon.GetIdx()])
        kind = "furanose" if len(ring) == 5 else "pentose"
        if len(ring) == 6:
            for n in exo(c5):
                if n.GetAtomicNum() != 6:
                    continue
                if n.GetTotalNumHs() == 3:
                    kind = "deoxyhexose"
                    members.add(n.GetIdx())
                elif any(b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(n).GetAtomicNum() == 8 for b in n.GetBonds()):
                    kind = "uronic"
                    members.add(n.GetIdx())
                    members.update(o.GetIdx() for o in n.GetNeighbors() if o.GetAtomicNum() == 8)
                elif n.GetTotalNumHs() == 2 and any(o.GetAtomicNum() == 8 for o in n.GetNeighbors()):
                    kind = "hexose"
                    members.add(n.GetIdx())
                    members.update(o.GetIdx() for o in n.GetNeighbors() if o.GetAtomicNum() == 8)
        attachment, anomeric_oxygen = "free", None
        for n in exo(anomeric):
            if n.GetAtomicNum() == 8:
                anomeric_oxygen = n
                others = [m for m in n.GetNeighbors() if m.GetIdx() != anomeric.GetIdx()]
                if not others:
                    attachment = "free"
                elif others[0].GetAtomicNum() == 6 and any(
                        b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(others[0]).GetAtomicNum() == 8
                        for b in others[0].GetBonds()):
                    attachment = "acyl"
                else:
                    attachment = "O"
            elif n.GetAtomicNum() == 7:
                attachment = "N"
            elif n.GetAtomicNum() == 6 and attachment == "free":
                attachment = "C"
        units.append({"atoms": members, "kind": kind, "attachment": attachment, "anomeric": anomeric.GetIdx(),
                      "anomeric_oxygen": None if anomeric_oxygen is None else anomeric_oxygen.GetIdx()})
    sugar_atoms = set().union(*(u["atoms"] for u in units)) if units else set()
    for unit in units:  # a glycosidic oxygen between two sugars is a link, and goes with the sugars
        if unit["attachment"] == "O" and unit["anomeric_oxygen"] is not None:
            oxygen = molecule.GetAtomWithIdx(unit["anomeric_oxygen"])
            if any(m.GetIdx() in sugar_atoms and m.GetIdx() != unit["anomeric"] for m in oxygen.GetNeighbors()):
                unit["attachment"] = "link"
                unit["atoms"].add(unit["anomeric_oxygen"])
    return units


def aglycone_key(molecule, units: list[dict]):
    """The InChIKey14 of what is left when every sugar unit is removed (the glycosidic oxygens on the aglycone kept)"""
    if not units:
        return None
    remove = set().union(*(u["atoms"] for u in units))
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
        if not pieces:
            return None
        largest = max(pieces, key=lambda m: m.GetNumAtoms())
        return Chem.MolToInchiKey(largest)[:14] if largest.GetNumAtoms() >= 3 else None
    except (ValueError, RuntimeError):
        return None


@lru_cache(maxsize=100_000)
def describe(smiles: str):
    """A structure's scaffold, functional groups, sugars, aglycone, class and fingerprint, or None"""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=molecule)
    except (ValueError, RuntimeError):
        scaffold = None
    groups = {name: len(molecule.GetSubstructMatches(p)) for name, p in _patterns.items() if p is not None}
    groups = {k: v for k, v in groups.items() if v}
    units = sugar_units(molecule)
    sugars = tuple(sorted((u["kind"], u["attachment"]) for u in units))
    kind = next((name for name, patterns in _classes.items()
                 if any(p is not None and molecule.HasSubstructMatch(p) for p in patterns)), None)
    rings = molecule.GetRingInfo()
    if kind is None:
        if units and not any(a.GetIsAromatic() for a in molecule.GetAtoms()) and rings.NumRings() - len(units) >= 4:
            kind = "terpenoid glycoside"
        elif rings.NumRings() >= 4 and not any(a.GetIsAromatic() for a in molecule.GetAtoms()):
            kind = "polycyclic terpenoid"
        elif rings.NumRings() == 0 and molecule.HasSubstructMatch(Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]")) and \
                sum(1 for a in molecule.GetAtoms() if a.GetAtomicNum() == 6) >= 10:
            kind = "fatty acyl"
        elif any(groups.get(g) for g in ("amine_primary", "amine_secondary", "amine_tertiary", "pyridine_n")):
            kind = "alkaloid-like"
        elif any(a.GetIsAromatic() for a in molecule.GetAtoms()):
            kind = "other aromatic"
        else:
            kind = "other aliphatic"
    if units and kind not in ("terpenoid glycoside",):
        kind = f"{kind} glycoside"
    return {"scaffold": scaffold, "groups": groups, "sugars": sugars, "aglycone": aglycone_key(molecule, units),
            "class": kind, "fingerprint": _morgan.GetFingerprint(molecule), "atoms": molecule.GetNumAtoms()}


def relation(answer: dict, rival: dict) -> str:
    if answer["sugars"] and rival["sugars"] and answer["aglycone"] and answer["aglycone"] == rival["aglycone"]:
        return "sugar"
    if answer["scaffold"] is None or rival["scaffold"] is None:
        return "unknown"
    if answer["scaffold"] != rival["scaffold"]:
        return "skeleton"
    if answer["groups"] == rival["groups"] and answer["sugars"] == rival["sugars"]:
        return "position"
    return "group"


def group_difference(answer: dict, rival: dict) -> str:
    names = sorted(set(answer["groups"]) | set(rival["groups"]))
    parts = [f"{n}{answer['groups'].get(n, 0) - rival['groups'].get(n, 0):+d}" for n in names
             if answer["groups"].get(n, 0) != rival["groups"].get(n, 0)]
    if answer["sugars"] != rival["sugars"]:
        parts.append(f"sugars {answer['sugars']} vs {rival['sugars']}")
    return "; ".join(parts)


@lru_cache(maxsize=60_000)
def pieces(smiles: str):
    """The masses of a structure's fragments (one bond, two bonds of one ring, or a labile bond and then either within
    a piece), ascending and distinct (rounded to 0.1 mDa); None if RDKit cannot read it or it is too large"""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    try:
        molecule = Chem.RemoveAllHs(molecule)
    except (ValueError, RuntimeError):
        return None
    n = molecule.GetNumAtoms()
    if n > MAX_ATOMS or n < 2:
        return None
    mass = [PERIODIC.GetMostCommonIsotopeMass(a.GetAtomicNum()) + H_MASS * a.GetTotalNumHs()
            for a in molecule.GetAtoms()]
    neighbours = [0] * n
    edges = []
    for bond in molecule.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        neighbours[u] |= 1 << v
        neighbours[v] |= 1 << u
        edges.append((u, v, bond.IsInRing()))
    full = (1 << n) - 1

    def component(start: int, cut: tuple, within: int) -> int:
        removed = {}
        for u, v in cut:
            removed[u] = removed.get(u, 0) | (1 << v)
            removed[v] = removed.get(v, 0) | (1 << u)
        seen = frontier = 1 << start
        while frontier:
            grown, rest = 0, frontier
            while rest:
                low = rest & -rest
                i = low.bit_length() - 1
                grown |= neighbours[i] & ~removed.get(i, 0)
                rest ^= low
            grown &= within & ~seen
            seen |= grown
            frontier = grown
        return seen

    def splits(within: int):
        """(bond, piece, rest, single): every split of the atoms `within` by one non-ring bond or two bonds of a ring;
        a piece made by a single cut keeps every ring whole, so its own ring cuts split it in two"""
        found = []
        for u, v, ring in edges:
            if ring or not (within >> u & 1 and within >> v & 1):
                continue
            part = component(u, ((u, v),), within)
            if not part >> v & 1:
                found.append(((u, v), part, within & ~part, True))
        for ring in molecule.GetRingInfo().BondRings():
            if len(ring) > 8:
                continue
            ring_edges = [edges[b] for b in ring if within >> edges[b][0] & 1 and within >> edges[b][1] & 1]
            for i in range(len(ring_edges)):
                for j in range(i + 1, len(ring_edges)):
                    cut = ((ring_edges[i][0], ring_edges[i][1]), (ring_edges[j][0], ring_edges[j][1]))
                    part = component(cut[0][0], cut, within)
                    if part != within:
                        found.append((cut[0], part, within & ~part, False))
        return found

    if len(Chem.GetMolFrags(molecule)) != 1:
        return None
    labile = set()
    for pattern in _labile:
        for match in molecule.GetSubstructMatches(pattern):
            labile.add(tuple(sorted((match[0], match[2]))))
    for unit in sugar_units(molecule):
        if unit["anomeric_oxygen"] is not None:
            labile.add(tuple(sorted((unit["anomeric"], unit["anomeric_oxygen"]))))
    masks = set()
    for bond, a, b, single in splits(full):
        masks.add(a)
        masks.add(b)
        if single and tuple(sorted(bond)) in labile:
            for piece in (a, b):
                if bin(piece).count("1") >= 6:
                    for _, c, d, _ in splits(piece):
                        masks.add(c)
                        masks.add(d)
    out = set()
    for mask in masks:
        total, rest = 0.0, mask
        while rest:
            low = rest & -rest
            total += mass[low.bit_length() - 1]
            rest ^= low
        out.add(round(total, 4))
    values = np.array(sorted(out))
    values.flags.writeable = False
    return values


def ions(masses: np.ndarray, adduct: str, mode: str) -> np.ndarray:
    carriers = CARRIERS.get(adduct, (PROTON,) if mode == "positive" else (-PROTON,))
    offsets = np.add.outer(np.array(carriers), H_MASS * np.array(SHIFTS)).ravel()
    return np.sort(np.add.outer(masses, offsets).ravel())


def explained(peaks: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Whether each peak m/z lies within tolerance of one of the sorted candidate ion masses"""
    if not len(candidates):
        return np.zeros(len(peaks), dtype=bool)
    tolerance = np.maximum(TOLERANCE_DA, peaks * TOLERANCE_PPM * 1e-6)
    left = np.searchsorted(candidates, peaks - tolerance, side="left")
    right = np.searchsorted(candidates, peaks + tolerance, side="right")
    return right > left


def evidence(answer: str, rival: str, spectra: list) -> dict | None:
    """The strongest peak (relative intensity, best spectrum) only the answer's fragments explain, and only the rival's;
    and their summed intensity share, mean over spectra"""
    a, b = pieces(answer), pieces(rival)
    if a is None or b is None:
        return None
    best_a = best_b = share_a = share_b = 0.0
    read = 0
    for mzs, intensities, adduct, mode, precursor in spectra:
        keep = (intensities >= PEAK_FLOOR) & (mzs < precursor - 0.5)  # the precursor tells no isomer apart
        if not keep.any():
            continue
        m, w = mzs[keep], intensities[keep]
        by_a, by_b = explained(m, ions(a, adduct, mode)), explained(m, ions(b, adduct, mode))
        only_a, only_b = by_a & ~by_b, by_b & ~by_a
        best_a = max(best_a, float(w[only_a].max()) if only_a.any() else 0.0)
        best_b = max(best_b, float(w[only_b].max()) if only_b.any() else 0.0)
        share_a += float(w[only_a].sum() / w.sum())
        share_b += float(w[only_b].sum() / w.sum())
        read += 1
    if not read:
        return None
    return {"best_answer": best_a, "best_rival": best_b, "share_answer": share_a / read, "share_rival": share_b / read}


def verdict(row: dict, level: float) -> str:
    a, b = row.get("best_answer"), row.get("best_rival")
    if a is None or not np.isfinite(a):
        return "unread"
    if a >= level and a > 2 * b:
        return "answer"
    if b >= level and b > 2 * a:
        return "rival"
    return "none"


def located(marker: str) -> Path:
    if Path("/kaggle/input").is_dir():
        hits = sorted(glob.glob(f"/kaggle/input/**/casmi26-simdump/**/{marker}", recursive=True) +
                      glob.glob(f"/kaggle/input/**/casmi26-simdump/{marker}", recursive=True))
        if hits:
            return Path(hits[0]).parent
    local = Path("runs/20261114T191502Z-simdump")
    if (local / marker).exists():
        return local
    raise SystemExit(f"no {marker} found")


def read_meta() -> pd.DataFrame:
    columns = ["ingest_lib", "inchikey14", "normalized_smiles", "molecular_formula", "ionization_mode", "adduct",
               "precursor_mz", "collision_energy_ev"]
    table = pq.read_table(TRAIN, columns=columns)
    energies = table.column("collision_energy_ev").combine_chunks()
    lengths = pc.list_value_length(energies).fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
    flat = np.append(pc.list_flatten(energies).to_numpy(zero_copy_only=False).astype(float), 0.0)
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    sums = np.add.reduceat(flat, offsets[:-1])
    frame = table.drop(["collision_energy_ev"]).to_pandas()
    frame["ce_n"] = lengths
    frame["ce"] = np.where(lengths > 0, sums / np.maximum(lengths, 1), np.nan)
    frame["row"] = np.arange(len(frame))
    return frame


def read_peaks(rows: np.ndarray) -> dict:
    """The peaks of the given train rows, by row: (m/z, intensity) arrays, read row group by row group"""
    rows = np.unique(rows)
    found = {}
    parquet = pq.ParquetFile(TRAIN)
    starts = np.cumsum([0] + [parquet.metadata.row_group(i).num_rows for i in range(parquet.num_row_groups)])
    for group in range(parquet.num_row_groups):
        wanted = rows[(rows >= starts[group]) & (rows < starts[group + 1])]
        if not len(wanted):
            continue
        table = parquet.read_row_group(group, columns=["ms2_mzs", "ms2_normalized_intensities"])
        taken = table.take(pa.array(wanted - starts[group]))
        for row, mzs, intensities in zip(wanted, taken.column(0).to_pylist(), taken.column(1).to_pylist()):
            found[int(row)] = (np.asarray(mzs or [], float), np.asarray(intensities or [], float))
    return found


def keyed(smiles_list: list[str]) -> dict:
    unique = sorted(set(s for s in smiles_list if isinstance(s, str)))
    with Pool(4) as pool:
        keys = pool.map(metric_key, unique, chunksize=16)
    return dict(zip(unique, keys))


def reciprocal(place: float) -> float:
    return 1.0 / place if np.isfinite(place) and place <= 25 else 0.0


def taxonomy(meta: pd.DataFrame, report: dict) -> None:
    run = located("candidates.parquet")
    molecules = pd.read_parquet(run / "molecules.parquet")
    panel = meta[meta["ingest_lib"] == "enveda-np-examples"]
    answers = panel.groupby("inchikey14")["normalized_smiles"].first()
    peaks = read_peaks(panel["row"].to_numpy())
    spectra_of = {}
    for key, rows in panel.groupby("inchikey14"):
        spectra_of[key] = [(peaks[r][0], peaks[r][1], a, m, p) for r, a, m, p in
                           zip(rows["row"], rows["adduct"], rows["ionization_mode"], rows["precursor_mz"])]
    facts = []
    for key, rows in panel.groupby("inchikey14"):
        adducts = set(rows["adduct"])
        facts.append({"positive": bool((rows["ionization_mode"] == "positive").any()),
                      "negative": bool((rows["ionization_mode"] == "negative").any()),
                      "simulated": bool(adducts & {"[M+H]+", "[M+Na]+"}), "spectra": len(rows),
                      "merged_energies": bool((rows["ce_n"] > 1).any())})
    facts = pd.DataFrame(facts)
    report["panel"] = {"molecules": len(facts), "spectra": int(facts["spectra"].sum()),
                       "share_with_negative": float(facts["negative"].mean()),
                       "share_negative_only": float((facts["negative"] & ~facts["positive"]).mean()),
                       "share_simulator_readable": float(facts["simulated"].mean()),
                       "share_with_merged_energies": float(facts["merged_energies"].mean()),
                       "adducts": {k: int(v) for k, v in panel["adduct"].value_counts().items()}}
    stamp(f"panel: {report['panel']}")

    window = pq.read_table(run / "candidates.parquet", filters=[("source", "=", "window")]).to_pandas()
    window = window[window["split"].isin(PANEL_SPLITS)]
    molecule_rows, pair_rows = [], []
    plans = []
    for split in PANEL_SPLITS:
        chosen = molecules[molecules["split"] == split]
        if MOLECULES_PER_SPLIT:
            chosen = chosen.head(MOLECULES_PER_SPLIT)
        for molecule, answer_key, recorded in zip(chosen["molecule"], chosen["inchikey14"], chosen["reciprocal_rank"]):
            rows = window[(window["split"] == split) & (window["molecule_id"] == molecule)].sort_values("reranked")
            plans.append((split, molecule, answer_key, recorded, rows))
    needed = []
    for split, molecule, answer_key, recorded, rows in plans:
        answer = answers.get(answer_key)
        if answer is None or rows.empty:
            continue
        needed.append(answer)
        mates = rows[rows["key"] == answer_key]
        formula = mates["formula"].iloc[0] if len(mates) else None
        if formula is None:  # the answer by the dump's key is not in the window: read every member for the metric's
            needed.extend(rows["smiles"].tolist())
            continue
        members = rows[rows["formula"] == formula]
        cut = int(np.flatnonzero(members["key"].to_numpy() == answer_key)[0])
        needed.extend(members["smiles"].iloc[:cut + 2].tolist())
    stamp(f"metric keys for {len(set(needed)):,} SMILES")
    keys = keyed(needed)
    stamp("metric keys done")

    for split, molecule, answer_key, recorded, rows in plans:
        answer = answers.get(answer_key)
        if answer is None or rows.empty:
            continue
        target = keys.get(answer)
        order = rows["smiles"].tolist()
        hits = [i for i, s in enumerate(order) if s in keys and keys[s] == target]
        if not hits:
            molecule_rows.append({"split": split, "molecule": molecule, "in_window": False,
                                  "recorded": recorded, "rr": 0.0})
            continue
        place = hits[0]
        formula = rows["formula"].iloc[place]
        same = (rows["formula"].to_numpy() == formula)
        first_slot = int(np.flatnonzero(same)[0])
        members = rows[same]
        member_smiles = members["smiles"].tolist()
        position = int(np.flatnonzero([s in keys and keys[s] == target for s in member_smiles])[0])
        a = describe(answer)
        entry = {"split": split, "molecule": molecule, "in_window": True, "recorded": recorded,
                 "rr": reciprocal(place + 1), "oracle_rr": reciprocal(first_slot + 1), "isomer_rank": position + 1,
                 "members": len(members), "answer": answer, "class": a["class"] if a else None,
                 "atoms": a["atoms"] if a else None}
        rivals = member_smiles[:position] if position else member_smiles[position + 1:position + 2]
        kind = "confusion" if position else "safe"
        leader_relation = None
        for rank, rival in enumerate(rivals):
            if rival in keys and keys[rival] == target:
                continue
            b = describe(rival)
            row = {"split": split, "molecule": molecule, "kind": kind, "rival_rank": rank + 1 if position else 2,
                   "answer": answer, "rival": rival, "class": a["class"] if a else None}
            if a is not None and b is not None:
                row.update(relation=relation(a, b), difference=group_difference(a, b),
                           tanimoto=float(DataStructs.TanimotoSimilarity(a["fingerprint"], b["fingerprint"])),
                           rival_class=b["class"])
            else:
                row.update(relation="unknown")
            found = evidence(answer, rival, spectra_of.get(answer_key, []))
            if found:
                row.update(found)
            for level in EVIDENCE_LEVELS:
                row[f"evidence_{level:.2f}"] = verdict(row, level)
            pair_rows.append(row)
            if leader_relation is None:
                leader_relation = row["relation"]
                entry["leader_evidence"] = row["evidence_0.05"]
        entry["leader_relation"] = leader_relation
        molecule_rows.append(entry)
    stamp(f"taxonomy: {len(molecule_rows)} molecule rows, {len(pair_rows)} pairs; fragment cache "
          f"{pieces.cache_info().currsize}")
    found = pd.DataFrame(molecule_rows)
    pairs = pd.DataFrame(pair_rows)
    found.drop(columns=[c for c in ("answer",) if c in found], errors="ignore").to_parquet(
        OUT / "taxonomy_molecules.parquet")
    pairs.to_parquet(OUT / "taxonomy_pairs.parquet")
    summary = {}
    for split, rows in found.groupby("split"):
        inside = rows[rows["in_window"]]
        lost = inside[inside["isomer_rank"] > 1]
        gain = (inside["oracle_rr"] - inside["rr"])
        by_relation = {}
        for relation_name, group in lost.groupby("leader_relation"):
            by_relation[relation_name] = {"molecules": int(len(group)),
                                          "oracle_gain": float((group["oracle_rr"] - group["rr"]).sum() / len(rows))}
        by_class = {}
        for class_name, group in lost.groupby("class"):
            by_class[class_name] = {"molecules": int(len(group)),
                                    "oracle_gain": float((group["oracle_rr"] - group["rr"]).sum() / len(rows))}
        evidence_split = {}
        split_pairs = pairs[pairs["split"] == split]
        for kind, kind_pairs in split_pairs.groupby("kind"):
            for level in EVIDENCE_LEVELS:
                column = f"evidence_{level:.2f}"
                table = kind_pairs.groupby("relation")[column].value_counts().unstack(fill_value=0)
                evidence_split[f"{kind}@{level:.2f}"] = {r: {k: int(v) for k, v in table.loc[r].items()}
                                                          for r in table.index}
        summary[split] = {"molecules": int(len(rows)), "answer_in_window": float(rows["in_window"].mean()),
                          "mrr": float(rows["rr"].mean()), "recorded_mrr": float(rows["recorded"].mean()),
                          "isomer_oracle_mrr": float(np.where(rows["in_window"], rows["oracle_rr"].fillna(0),
                                                              rows["rr"]).mean()),
                          "oracle_gain": float(gain.sum() / len(rows)), "answer_not_first": int(len(lost)),
                          "by_leader_relation": by_relation, "by_class": by_class, "evidence": evidence_split}
        stamp(f"{split}: {json.dumps(summary[split])}")
    report["taxonomy"] = summary


def ceiling(meta: pd.DataFrame, report: dict) -> None:
    rng = np.random.default_rng(SEED)
    frame = meta[meta["ingest_lib"].isin(CEILING_LIBRARIES) & meta["adduct"].isin(CEILING_ADDUCTS) &
                 (meta["ce_n"] == 1) & meta["ce"].notna() & meta["molecular_formula"].notna()].copy()
    frame["ce_round"] = np.round(frame["ce"]).astype(int)
    condition = ["ingest_lib", "molecular_formula", "adduct", "ce_round"]
    per_structure = frame.groupby(condition + ["inchikey14"], observed=True).size().rename("spectra").reset_index()
    per_condition = per_structure.groupby(condition, observed=True).agg(structures=("inchikey14", "size"),
                                                                      most=("spectra", "max")).reset_index()
    eligible = per_condition[(per_condition["structures"] >= 2) & (per_condition["most"] >= 2)]
    for library, rows in eligible.groupby("ingest_lib"):
        stamp(f"ceiling {library}: {len(rows):,} matched conditions with a replicate and an isomer")
    picked = pd.concat([rows.sample(n=min(len(rows), TRIPLETS_PER_LIBRARY), random_state=SEED)
                        for _, rows in eligible.groupby("ingest_lib")])
    frame = frame.merge(picked[condition], on=condition)
    triplets = []
    for library, rows in frame.groupby("ingest_lib"):
        for _, group in rows.groupby(["molecular_formula", "adduct", "ce_round"], observed=True):
            counts = group["inchikey14"].value_counts()
            repeated = counts[counts >= 2].index.to_numpy()
            a_key = repeated[rng.integers(len(repeated))]
            a_rows = group[group["inchikey14"] == a_key]
            b_keys = [k for k in counts.index if k != a_key]
            b_key = b_keys[rng.integers(len(b_keys))]
            b_rows = group[group["inchikey14"] == b_key]
            first, second = rng.choice(len(a_rows), size=2, replace=False)
            triplets.append({"library": library, "adduct": group["adduct"].iloc[0],
                             "ce": int(group["ce_round"].iloc[0]),
                             "a1": int(a_rows["row"].iloc[first]), "a2": int(a_rows["row"].iloc[second]),
                             "b1": int(b_rows["row"].iloc[rng.integers(len(b_rows))]),
                             "a_smiles": a_rows["normalized_smiles"].iloc[0],
                             "b_smiles": b_rows["normalized_smiles"].iloc[0],
                             "precursor": float(a_rows["precursor_mz"].iloc[0])})
    triplets = pd.DataFrame(triplets)
    stamp(f"ceiling: {len(triplets):,} triplets drawn")
    if triplets.empty:
        report["ceiling"] = {}
        return
    peaks = read_peaks(np.concatenate([triplets["a1"], triplets["a2"], triplets["b1"]]).astype(int))

    def prepared(row: int, precursor: float, drop: bool):
        mzs, intensities = peaks.get(row, (np.zeros(0), np.zeros(0)))
        keep = (intensities >= 0.01) & (mzs <= precursor + 2.0)
        if drop:
            keep &= mzs < precursor - 1.5
        mzs, intensities = mzs[keep], intensities[keep]
        if len(mzs) > 100:
            top = np.argsort(intensities)[-100:]
            mzs, intensities = mzs[top], intensities[top]
        weights = np.sqrt(intensities)
        norm = np.sqrt((weights ** 2).sum())
        return mzs, (weights / norm if norm > 0 else weights)

    def cosine(x, y, tolerance=0.01) -> float:
        (mx, wx), (my, wy) = x, y
        if not len(mx) or not len(my):
            return float("nan")
        close = np.abs(mx[:, None] - my[None, :]) <= tolerance
        i, j = np.nonzero(close)
        if not len(i):
            return 0.0
        products = wx[i] * wy[j]
        used_x, used_y, total = set(), set(), 0.0
        for k in np.argsort(-products):
            if i[k] in used_x or j[k] in used_y:
                continue
            used_x.add(i[k])
            used_y.add(j[k])
            total += products[k]
        return float(total)

    rows = []
    for t in triplets.itertuples():
        a, b = describe(t.a_smiles), describe(t.b_smiles)
        entry = {"library": t.library, "adduct": t.adduct, "ce": t.ce,
                 "relation": relation(a, b) if a and b else "unknown", "class": a["class"] if a else None,
                 "tanimoto": float(DataStructs.TanimotoSimilarity(a["fingerprint"], b["fingerprint"])) if a and b else
                 np.nan}
        for drop in (False, True):
            suffix = "_noprec" if drop else ""
            x1, x2, y1 = (prepared(r, t.precursor, drop) for r in (t.a1, t.a2, t.b1))
            entry[f"replicate{suffix}"] = cosine(x1, x2)
            entry[f"isomer{suffix}"] = cosine(x1, y1)
            entry[f"isomer2{suffix}"] = cosine(x2, y1)
        rows.append(entry)
    found = pd.DataFrame(rows)
    found.to_parquet(OUT / "ceiling_triplets.parquet")
    summary = {}
    for suffix in ("", "_noprec"):
        ok = found[f"replicate{suffix}"].notna() & found[f"isomer{suffix}"].notna()
        part = found[ok].copy()
        part["win"] = part[f"replicate{suffix}"] > part[f"isomer{suffix}"]
        part["tie"] = part[f"isomer{suffix}"] >= part[f"replicate{suffix}"] - 0.02
        part["indistinct"] = part[f"isomer{suffix}"] >= 0.9

        def describe_rows(group: pd.DataFrame) -> dict:
            return {"n": int(len(group)), "replicate_nearer": float(group["win"].mean()),
                    "isomer_within_0.02_of_replicate": float(group["tie"].mean()),
                    "isomer_cosine_0.9_or_more": float(group["indistinct"].mean()),
                    "median_replicate": float(group[f"replicate{suffix}"].median()),
                    "median_isomer": float(group[f"isomer{suffix}"].median())}
        summary[f"all{suffix}"] = describe_rows(part)
        summary[f"by_relation{suffix}"] = {r: describe_rows(g) for r, g in part.groupby("relation")}
        summary[f"by_library{suffix}"] = {r: describe_rows(g) for r, g in part.groupby("library")}
        summary[f"by_library_relation{suffix}"] = {f"{l}|{r}": describe_rows(g)
                                                   for (l, r), g in part.groupby(["library", "relation"])}
        summary[f"by_class{suffix}"] = {r: describe_rows(g) for r, g in part.groupby("class")}
    report["ceiling"] = summary
    stamp(f"ceiling: {json.dumps(summary['all'])} / without precursor {json.dumps(summary['all_noprec'])}")
    stamp(f"ceiling by relation: {json.dumps(summary['by_relation'])}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"smoke": SMOKE, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    stamp("reading train's metadata")
    meta = read_meta()
    stamp(f"train metadata: {len(meta):,} rows")
    for part in (taxonomy, ceiling):
        started = time.time()
        try:
            part(meta, report)
        except Exception as error:  # a failed part is reported, and the other still runs
            import traceback
            traceback.print_exc()
            report[f"{part.__name__}_error"] = repr(error)
        report[f"{part.__name__}_seconds"] = round(time.time() - started, 1)
        (OUT / "isomer_taxonomy.json").write_text(json.dumps(report, indent=1, default=str))
    stamp("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
