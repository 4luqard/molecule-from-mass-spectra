#!/usr/bin/env python3
"""First-principles features that may tell an answer from its isomers (the user's goal of 18 Nov: how electron
density and the bonds between groups shape a spectrum, as rules; no trained network, nothing that takes hours).

Three rule families, each scored on a structure and a molecule's spectra, train used only to count how often a rule
holds (its validation) and, in the "counted" variants, as a lookup table of those counts:

  nl   neutral-loss rules: a functional group implies a neutral loss from the precursor (an O-hexoside 162, an
       O-deoxyhexoside 146, a C-glycoside the cross-ring 120 and 90 instead, a carboxylic acid CO2 in negative mode,
       an aryl methoxy a methyl radical, an acetate ketene or acetic acid, a sulfate SO3, a prenyl C4H8 or C5H8, ...).
       Counted on train: P(loss seen | group present) and P(loss seen | group absent) per ion mode. A structure scores
       the log-likelihood of the losses seen and not seen, under its groups.
  cdc  charge-directed cleavage: the charge sits on the likeliest site (protonation by proton affinity class: amine,
       pyridine, amide O, carbonyl O, ether O; deprotonation by acidity class: sulfate, phosphate, COOH, phenol, enol,
       alcohol; within a class the Gasteiger charge, the electron density, picks the atom). A fragment is a piece of
       one bond, two bonds of a ring, or a labile bond and then either; its ion holds the carrier and +-1 hydrogen
       (the even-electron rule: a radical, 0 hydrogens, only from an O-methyl or, in negative mode, a glycosidic
       bond). Its weight: the cut bond's class (glycosidic, ester, amide, ring with a heteroatom, alpha to a
       heteroatom, alpha to a carbonyl, benzylic, other C-heteroatom, C-C, O-methyl) x whether the piece keeps the
       charge site x the shift x the carrier, set by chemistry ("rules") or by train's observed rate per cell
       ("counted"). A structure scores the square-rooted intensity of every peak times the log of the best weight
       among the ions that explain it (0.01 for a peak none explains).
  lb   lability: logit of the precursor's surviving share of a spectrum's intensity = a + b energy + c labile bonds
       + d mass, fitted per ion mode by least squares on train (4 numbers); a structure scores minus its squared miss.

Each is read on the panel's window dump (turhantas/casmi26-simdump) among the answer's formula's members: MRR among
them (ties broken by main's order), the share of main's confusion pairs it puts right and of its safe pairs it keeps
right (by the taxonomy's relation), main's formula re-rank replayed with it as a z-term (0.25, 0.5, 1), and a cut at
a margin below a formula's best (answer kept against members cut).

Usage (Kaggle, CPU): python3 scripts/kaggle/job_on_kaggle.py --kernel turhantas/casmi26-job-isofeat
    --dataset turhantas/casmi26-simdump --only scripts/studies/isomer_taxonomy.py --only scripts/studies/isomer_features.py
    scripts/studies/isomer_features.py [--smoke]
Writes job/isomer_features.json and job/isomer_feature_members.parquet.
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
from rdkit.Chem import AllChem

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isomer_taxonomy as tax  # noqa: E402

SMOKE = "--smoke" in sys.argv
SEED = 13
OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output/isofeat")
PANEL_SPLITS = tax.PANEL_SPLITS
TRAIN_LIBRARIES = {"enveda-180": 2000, "gnps": 1500, "riken": 1000, "massbank": 600, "mona": 600, "msdial": 500,
                   "pluskal_ms2": 1000, "spectraverse": 500}  # structures counted per library
if SMOKE:
    TRAIN_LIBRARIES = {k: max(20, v // 25) for k, v in TRAIN_LIBRARIES.items()}
MOLECULES_PER_SPLIT = 20 if SMOKE else None
TEST_ADDUCTS = list(tax.CARRIERS)
PEAK_FLOOR = 0.01
FLOOR_WEIGHT = 0.01  # the weight of a peak no ion of a structure explains
REPLAY_WEIGHTS = (0.25, 0.5, 1.0)
CUT_MARGINS = (0.5, 1.0, 1.5, 2.0, 3.0)

LOSSES = {
    "H2O": 18.010565, "NH3": 17.026549, "CO": 27.994915, "CO2": 43.989829, "HCOOH": 46.005479, "CH3OH": 32.026215,
    "CH3": 15.023475, "C2H2O": 42.010565, "C2H4O2": 60.021129, "C3H6": 42.046950, "C4H8": 56.062600,
    "C5H8": 68.062600, "hexose": 162.052824, "deoxyhexose": 146.057909, "pentose": 132.042259,
    "uronic": 176.032088, "hexose+deoxyhexose": 308.110733, "2hexose": 324.105648, "C4H8O4": 120.042259,
    "C3H6O3": 90.031694, "SO3": 79.956815, "HPO3": 79.966331, "H3PO4": 97.976896, "C2H7N": 45.057849,
    "C3H9N": 59.073499, "CH4S": 48.003371, "HCl": 35.976678, "galloyl": 152.010959, "caffeoyl": 162.031694,
    "coumaroyl": 146.036779, "feruloyl": 176.047344, "malonyl": 86.000394,
}
LOSS_NAMES = list(LOSSES)
LOSS_MASSES = np.array([LOSSES[n] for n in LOSS_NAMES])
EXTRA_GROUPS = {
    "galloyl_ester": "[#6]O[CX3](=O)c1cc([OH])c([OH])c([OH])c1",
    "caffeoyl_ester": "[#6]O[CX3](=O)[CX3H]=[CX3H]c1ccc([OH])c([OH])c1",
    "coumaroyl_ester": "[#6]O[CX3](=O)[CX3H]=[CX3H]c1ccc([OH])cc1",
    "feruloyl_ester": "[#6]O[CX3](=O)[CX3H]=[CX3H]c1ccc([OH])c(O[CH3])c1",
    "malonyl_ester": "[#6]O[CX3](=O)[CH2][CX3](=O)[OX2H1,OX1-]",
    "dimethylamino": "[CH3][NX3;!$(N[#6]=[O,S,N])][CH3]",
    "trimethylammonium": "[CH3][NX4+]([CH3])[CH3]",
    "s_methyl": "[CH3][SX2]",
    "carbonyl": "[#6][CX3](=O)[#6,#1]",
}
_extra = {name: Chem.MolFromSmarts(s) for name, s in EXTRA_GROUPS.items()}
# (rule, ion modes it applies to, loss names): a structure holds the rule's group when `holds` says so
NL_RULES = [
    ("O-hexoside", "both", ["hexose"]), ("O-deoxyhexoside", "both", ["deoxyhexose"]),
    ("O-pentoside", "both", ["pentose"]), ("O-glucuronide", "both", ["uronic"]),
    ("hexose-deoxyhexose chain", "both", ["hexose+deoxyhexose"]), ("dihexose chain", "both", ["2hexose"]),
    ("C-glycoside", "both", ["C4H8O4", "C3H6O3"]),
    ("carboxylic acid", "negative", ["CO2"]), ("carboxylic acid", "positive", ["HCOOH", "H2O"]),
    ("alcohol", "positive", ["H2O"]), ("aryl methoxy", "both", ["CH3"]),
    ("alkyl methoxy or methyl ester", "both", ["CH3OH"]), ("acetyl ester", "both", ["C2H2O", "C2H4O2"]),
    ("sulfate", "both", ["SO3"]), ("phosphate", "both", ["H3PO4", "HPO3"]), ("primary amine", "positive", ["NH3"]),
    ("prenyl", "both", ["C4H8", "C5H8"]), ("isopropyl", "both", ["C3H6"]),
    ("dimethylamino", "positive", ["C2H7N"]), ("trimethylammonium", "positive", ["C3H9N"]),
    ("S-methyl", "both", ["CH4S"]), ("chlorine", "both", ["HCl"]), ("galloyl ester", "both", ["galloyl"]),
    ("caffeoyl ester", "both", ["caffeoyl"]), ("coumaroyl ester", "both", ["coumaroyl"]),
    ("feruloyl ester", "both", ["feruloyl"]), ("malonyl ester", "both", ["malonyl", "CO2"]),
    ("carbonyl", "both", ["CO"]),
]
BOND_CLASSES = ["glycosidic", "ester", "amide", "ring_hetero", "ring_other", "alpha_hetero", "alpha_carbonyl",
                "benzylic", "c_hetero", "c_c", "o_methyl", "other"]
RULE_BOND = np.array([1.0, 0.8, 0.8, 0.5, 0.1, 0.4, 0.4, 0.4, 0.3, 0.1, 0.4, 0.05])  # chemistry's prior per class
RULE_KIND = np.array([1.0, 1.0, 0.7])  # one bond, two bonds of a ring, a labile bond and then another
RULE_CHARGE = np.array([0.2, 0.6, 1.0])  # the piece holds no charge site, another site, the likeliest site
RULE_CARRIER = np.array([1.0, 0.5])  # a proton, a metal or halide
_amine = Chem.MolFromSmarts("[NX3;!$(N[#6]=[O,S,N]);!$(N-a);!$(N=*)]")
_guanidine = Chem.MolFromSmarts("[NX3][CX3]=[NX2]")
_pyridine = Chem.MolFromSmarts("[nX2,NX2;!$(N=O)]")
_aniline = Chem.MolFromSmarts("[NX3;!$(N[#6]=[O,S,N])]-a")
_amide_o = Chem.MolFromSmarts("[OX1]=[CX3][NX3]")
_carbonyl_o = Chem.MolFromSmarts("[OX1]=[#6]")
_ether_o = Chem.MolFromSmarts("[OX2]([#6])[#6,#1]")
_acid = Chem.MolFromSmarts("[OX2H1][CX3]=O")
_sulfate = Chem.MolFromSmarts("[OX2H1,OX1-][SX4](=O)=O")
_phosphate = Chem.MolFromSmarts("[OX2H1,OX1-][PX4]=O")
_phenol = Chem.MolFromSmarts("[OX2H1]c")
_enol = Chem.MolFromSmarts("[OX2H1][CX3]=[CX3]")
_alcohol = Chem.MolFromSmarts("[OX2H1][CX4]")
_nh = Chem.MolFromSmarts("[NX3H1,NX3H2,nH]")
BASIC_ORDER = [_guanidine, _amine, _pyridine, _aniline, _amide_o, _carbonyl_o, _ether_o]  # proton affinity, high first
ACIDIC_ORDER = [_sulfate, _phosphate, _acid, _phenol, _enol, _alcohol, _nh]  # acidity, strongest first


def stamp(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def charge_sites(molecule, order, basic: bool) -> tuple[set, set]:
    """(the likeliest charge site's atoms, every site's atoms): the highest class present; within it, the atoms of the
    most negative Gasteiger charge (basic: the most electron-rich) or the least negative (acidic: the most delocalized
    conjugate base), within 0.02 of it"""
    every, top = set(), set()
    for pattern in order:
        atoms = {m[0] for m in molecule.GetSubstructMatches(pattern)}
        if not atoms:
            continue
        every |= atoms
        if not top:
            charges = {a: gasteiger(molecule.GetAtomWithIdx(a)) for a in atoms}
            best = min(charges.values()) if basic else max(charges.values())
            top = {a for a, c in charges.items() if abs(c - best) <= 0.02}
    return top, every


def gasteiger(atom) -> float:
    value = atom.GetDoubleProp("_GasteigerCharge") if atom.HasProp("_GasteigerCharge") else 0.0
    return value if np.isfinite(value) else 0.0


def rule_flags(smiles: str):
    """Which NL_RULES groups a structure holds (a vector over NL_RULES), its labile bond count, and its mass; or None"""
    found = tax.describe(smiles)
    molecule = Chem.MolFromSmiles(smiles)
    if found is None or molecule is None:
        return None
    groups, sugars = found["groups"], found["sugars"]

    def has(name):
        return groups.get(name, 0) > 0

    def extra(name):
        return _extra[name] is not None and molecule.HasSubstructMatch(_extra[name])
    sugar_kinds = Counter_(sugars)
    o_linked = ("O", "link")
    flags = {
        "O-hexoside": any(sugar_kinds.get(("hexose", a)) for a in o_linked),
        "O-deoxyhexoside": any(sugar_kinds.get(("deoxyhexose", a)) for a in o_linked),
        "O-pentoside": any(sugar_kinds.get((k, a)) for k in ("pentose", "furanose") for a in o_linked),
        "O-glucuronide": any(sugar_kinds.get(("uronic", a)) for a in o_linked),
        "hexose-deoxyhexose chain": bool(sugar_kinds.get(("deoxyhexose", "link")) and
                                         any(sugar_kinds.get(("hexose", a)) for a in o_linked)),
        "dihexose chain": bool(sugar_kinds.get(("hexose", "link")) and sugar_kinds.get(("hexose", "O"))),
        "C-glycoside": any(a == "C" for _, a in sugars),
        "carboxylic acid": has("carboxylic_acid"),
        "alcohol": has("alcohol_primary") or has("alcohol_secondary") or has("alcohol_tertiary"),
        "aryl methoxy": has("aryl_methoxy"), "alkyl methoxy or methyl ester": has("alkyl_methoxy") or
        has("methyl_ester"), "acetyl ester": has("acetyl_ester"), "sulfate": has("sulfate"),
        "phosphate": has("phosphate"), "primary amine": has("amine_primary"), "prenyl": has("prenyl"),
        "isopropyl": has("isopropyl"), "dimethylamino": extra("dimethylamino"),
        "trimethylammonium": extra("trimethylammonium"), "S-methyl": extra("s_methyl"), "chlorine": has("chlorine"),
        "galloyl ester": extra("galloyl_ester"), "caffeoyl ester": extra("caffeoyl_ester"),
        "coumaroyl ester": extra("coumaroyl_ester"), "feruloyl ester": extra("feruloyl_ester"),
        "malonyl ester": extra("malonyl_ester"), "carbonyl": extra("carbonyl"),
    }
    labile = len(sugars) + groups.get("ester", 0) + groups.get("amide", 0)
    return (np.array([flags[name] for name, _, _ in NL_RULES], dtype=bool), labile,
            sum(tax.PERIODIC.GetMostCommonIsotopeMass(a.GetAtomicNum()) + tax.H_MASS * a.GetTotalNumHs()
                for a in molecule.GetAtoms()))


def Counter_(items) -> dict:
    out = {}
    for item in items:
        out[item] = out.get(item, 0) + 1
    return out


def structure_pieces(smiles: str):
    """Every piece of a structure as (mass, bond class, kind, charge in positive mode, charge in negative mode,
    radical-prone): arrays sorted by mass; None if unreadable or too large"""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    try:
        molecule = Chem.RemoveAllHs(molecule)
        AllChem.ComputeGasteigerCharges(molecule)
    except (ValueError, RuntimeError):
        return None
    n = molecule.GetNumAtoms()
    if n > tax.MAX_ATOMS or n < 2 or len(Chem.GetMolFrags(molecule)) != 1:
        return None
    atoms = list(molecule.GetAtoms())
    mass = np.array([tax.PERIODIC.GetMostCommonIsotopeMass(a.GetAtomicNum()) + tax.H_MASS * a.GetTotalNumHs()
                     for a in atoms])
    sites = {False: charge_sites(molecule, BASIC_ORDER, True), True: charge_sites(molecule, ACIDIC_ORDER, False)}
    units = tax.sugar_units(molecule)
    labile = {}
    for name, pattern in (("ester", tax._labile[0]), ("amide", tax._labile[1])):
        for match in molecule.GetSubstructMatches(pattern):
            labile[tuple(sorted((match[0], match[2])))] = name
    for unit in units:
        if unit["anomeric_oxygen"] is not None:
            labile[tuple(sorted((unit["anomeric"], unit["anomeric_oxygen"])))] = "glycosidic"
    carbonyl_carbons = {m[1] for m in molecule.GetSubstructMatches(Chem.MolFromSmarts("[OX1]=[#6]"))}
    neighbours = [0] * n
    edges, info = [], {}
    for bond in molecule.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        neighbours[u] |= 1 << v
        neighbours[v] |= 1 << u
        edges.append((u, v, bond.IsInRing()))
        info[(min(u, v), max(u, v))] = bond
    full = (1 << n) - 1

    def bond_class(u: int, v: int, ring_pair: bool, ring_atoms: tuple = ()) -> int:
        if ring_pair:
            hetero = any(atoms[a].GetAtomicNum() in (7, 8) for a in ring_atoms)
            return BOND_CLASSES.index("ring_hetero" if hetero and len(ring_atoms) == 6 else "ring_other")
        key = (min(u, v), max(u, v))
        if key in labile:
            return BOND_CLASSES.index(labile[key])
        bond = info[key]
        a, b = atoms[u], atoms[v]
        za, zb = a.GetAtomicNum(), b.GetAtomicNum()
        if bond.GetBondTypeAsDouble() != 1.0:
            return BOND_CLASSES.index("other")
        if {za, zb} == {6, 8} and any(x.GetAtomicNum() == 6 and x.GetTotalNumHs() == 3 for x in (a, b)):
            return BOND_CLASSES.index("o_methyl")
        if za == 6 and zb == 6:
            if u in carbonyl_carbons or v in carbonyl_carbons:
                return BOND_CLASSES.index("alpha_carbonyl")
            if any(nb.GetAtomicNum() in (7, 8) for x in (a, b) for nb in x.GetNeighbors()
                   if nb.GetIdx() not in (u, v)):
                return BOND_CLASSES.index("alpha_hetero")
            if a.GetIsAromatic() != b.GetIsAromatic() or any(
                    nb.GetIsAromatic() for x in (a, b) for nb in x.GetNeighbors() if nb.GetIdx() not in (u, v)):
                return BOND_CLASSES.index("benzylic")
            return BOND_CLASSES.index("c_c")
        if 6 in (za, zb) and ({za, zb} & {7, 8, 16}):
            return BOND_CLASSES.index("c_hetero")
        return BOND_CLASSES.index("other")

    def component(start, cut, within):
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

    rings = molecule.GetRingInfo()

    def splits(within):
        found = []
        for u, v, ring in edges:
            if ring or not (within >> u & 1 and within >> v & 1):
                continue
            part = component(u, ((u, v),), within)
            if not part >> v & 1:
                found.append((bond_class(u, v, False), part, within & ~part, (u, v)))
        for ring_bonds, ring_atoms in zip(rings.BondRings(), rings.AtomRings()):
            if len(ring_bonds) > 8:
                continue
            ring_edges = [edges[b] for b in ring_bonds if within >> edges[b][0] & 1 and within >> edges[b][1] & 1]
            for i in range(len(ring_edges)):
                for j in range(i + 1, len(ring_edges)):
                    cut = ((ring_edges[i][0], ring_edges[i][1]), (ring_edges[j][0], ring_edges[j][1]))
                    part = component(cut[0][0], cut, within)
                    if part != within:
                        found.append((bond_class(0, 0, True, ring_atoms), part, within & ~part, None))
        return found

    records = {}  # piece mask -> (bond class, kind)
    for klass, a, b, bond in splits(full):
        for piece in (a, b):
            records.setdefault(piece, (klass, 0 if bond is not None else 1))
        if bond is not None and BOND_CLASSES[klass] in ("glycosidic", "ester", "amide"):
            for piece in (a, b):
                if bin(piece).count("1") >= 6:
                    for sub_class, c, d, _ in splits(piece):
                        for sub in (c, d):
                            records.setdefault(sub, (sub_class, 2))
    if not records:
        return None
    masks = list(records)
    width = (n + 7) // 8
    member = np.unpackbits(np.frombuffer(b"".join(m.to_bytes(width, "little") for m in masks), dtype=np.uint8)
                           .reshape(len(masks), width), axis=1, bitorder="little")[:, :n].astype(bool)
    piece_mass = member.astype(np.float64) @ mass

    def charge_level(negative: bool) -> np.ndarray:
        top, every = sites[negative]
        top_mask, every_mask = np.zeros(n, bool), np.zeros(n, bool)
        top_mask[list(top)] = True
        every_mask[list(every)] = True
        return np.where((member & top_mask).any(axis=1), 2, np.where((member & every_mask).any(axis=1), 1, 0))
    classes = np.array([records[m][0] for m in masks], dtype=np.int8)
    kinds = np.array([records[m][1] for m in masks], dtype=np.int8)
    order = np.argsort(piece_mass)
    return {"mass": piece_mass[order], "class": classes[order], "kind": kinds[order],
            "charge": {False: charge_level(False)[order].astype(np.int8),
                       True: charge_level(True)[order].astype(np.int8)}}


def merged_peaks(spectra: list) -> tuple[np.ndarray, np.ndarray]:
    mzs, intensities = [], []
    for mz, intensity, adduct, mode, precursor, *_ in spectra:
        keep = (intensity >= PEAK_FLOOR) & (mz < precursor - 0.5)
        mzs.append(mz[keep])
        intensities.append(intensity[keep])
    if not mzs:
        return np.zeros(0), np.zeros(0)
    mz, intensity = np.concatenate(mzs), np.concatenate(intensities)
    order = np.argsort(mz)
    return mz[order], intensity[order]


def carriers_of(spectra: list, negative: bool) -> list[tuple[float, int]]:
    """A mode's charge carriers its spectra's adducts allow: (mass, 0 for a proton or 1 for a metal or halide)"""
    adducts = {s[2] for s in spectra}
    found = [(-tax.PROTON if negative else tax.PROTON, 0)]
    for adduct in (("[M+Cl]-",) if negative else ("[M+Na]+", "[M+K]+")):
        if adduct in adducts:
            found.append((tax.CARRIERS[adduct][0], 1))
    return found


def ion_table(piece: dict, spectra: list, negative: bool):
    """Every ion of a structure's pieces for one mode's spectra: (m/z, cell index, rule weight)"""
    mzs, cells, weights = [], [], []
    for carrier, carrier_code in carriers_of(spectra, negative):
        for shift_code, shift in enumerate(tax.SHIFTS):
            mzs.append(piece["mass"] + carrier + shift * tax.H_MASS)
            charge = piece["charge"][negative]
            cells.append(cell_index(piece["class"], piece["kind"], charge, shift_code, carrier_code, negative))
            radical = shift == 0
            shift_weight = np.where(radical, np.where(
                (piece["class"] == BOND_CLASSES.index("o_methyl")) |
                (negative & (piece["class"] == BOND_CLASSES.index("glycosidic"))), 0.7, 0.15), 1.0)
            weights.append(RULE_BOND[piece["class"]] * RULE_KIND[piece["kind"]] * RULE_CHARGE[charge] *
                           shift_weight * RULE_CARRIER[carrier_code])
    return np.concatenate(mzs), np.concatenate(cells), np.concatenate(weights)


CELLS = len(BOND_CLASSES) * 3 * 3 * 3 * 2 * 2


def cell_index(klass, kind, charge, shift_code, carrier_code, negative) -> np.ndarray:
    return ((((klass.astype(np.int64) * 3 + kind) * 3 + charge) * 3 + shift_code) * 2 + carrier_code) * 2 + \
        int(negative)


def observed(targets: np.ndarray, mz: np.ndarray, intensity: np.ndarray) -> np.ndarray:
    """The most intense peak within tolerance of each target m/z (0 where none)"""
    out = np.zeros(len(targets))
    if not len(mz) or not len(targets):
        return out
    tolerance = np.maximum(tax.TOLERANCE_DA, targets * tax.TOLERANCE_PPM * 1e-6)
    left = np.searchsorted(mz, targets - tolerance, side="left")
    right = np.searchsorted(mz, targets + tolerance, side="right")
    for i in np.flatnonzero(right > left):
        out[i] = intensity[left[i]:right[i]].max()
    return out


def losses_seen(spectra: list) -> np.ndarray:
    seen = np.zeros(len(LOSS_NAMES), dtype=bool)
    for mz, intensity, adduct, mode, precursor, *_ in spectra:
        keep = intensity >= PEAK_FLOOR
        order = np.argsort(mz[keep])
        seen |= observed(precursor - LOSS_MASSES, mz[keep][order], intensity[keep][order]) > 0
    return seen


def survival(spectrum) -> float:
    mz, intensity, adduct, mode, precursor = spectrum[:5]
    total = intensity[intensity >= 0.005].sum()
    if total <= 0:
        return np.nan
    near = np.abs(mz - precursor) <= 2 * max(tax.TOLERANCE_DA, precursor * tax.TOLERANCE_PPM * 1e-6)
    return float(intensity[near].sum() / total)


def logit(x: float) -> float:
    x = min(max(x, 0.005), 0.995)
    return float(np.log(x / (1 - x)))


def mode_groups(spectra: list) -> dict:
    out = {}
    for s in spectra:
        out.setdefault(s[3] == "negative", []).append(s)
    return out


def spectra_by_key(frame: pd.DataFrame, peaks: dict) -> dict:
    out = {}
    for key, rows in frame.groupby(["ingest_lib", "inchikey14"]):
        out[key] = [(peaks[r][0], peaks[r][1], a, m, p, e, k) for r, a, m, p, e, k in
                    zip(rows["row"], rows["adduct"], rows["ionization_mode"], rows["precursor_mz"], rows["ce"],
                        rows["ce_n"])]
    return out


def featurize(smiles: str):
    return structure_pieces(smiles), rule_flags(smiles)


def featurize_many(smiles: list[str]) -> dict:
    with Pool(4) as pool:
        found = pool.map(featurize, smiles, chunksize=8)
    return dict(zip(smiles, found))


def count_rules(meta: pd.DataFrame, excluded: set, report: dict) -> dict:
    """Train's counts: each neutral-loss rule's 2x2 table per mode, each cleavage cell's observed rate, and the
    lability line; train is drawn per library with the panel's answers and window members left out"""
    rng = np.random.default_rng(SEED)
    frame = meta[meta["ingest_lib"].isin(TRAIN_LIBRARIES) & ~meta["inchikey14"].isin(excluded) &
                 meta["adduct"].isin(TEST_ADDUCTS) & meta["normalized_smiles"].notna()]
    chosen = []
    for library, rows in frame.groupby("ingest_lib"):
        keys = rows["inchikey14"].unique()
        rng.shuffle(keys)
        chosen.append(rows[rows["inchikey14"].isin(set(keys[:TRAIN_LIBRARIES[library]]))])
    frame = pd.concat(chosen)
    stamp(f"counting on {frame['inchikey14'].nunique():,} structures, {len(frame):,} spectra")
    peaks = tax.read_peaks(frame["row"].to_numpy())
    spectra = spectra_by_key(frame, peaks)
    smiles_of = frame.groupby(["ingest_lib", "inchikey14"])["normalized_smiles"].first().to_dict()
    distinct = sorted(set(smiles_of.values()))
    features = featurize_many(distinct)
    stamp(f"featurized {len(distinct):,} structures")
    nl = {False: np.zeros((len(NL_RULES), 2, 2)), True: np.zeros((len(NL_RULES), 2, 2))}  # [rule, present, seen]
    seen_cells, total_cells = np.zeros(CELLS), np.zeros(CELLS)
    lb_x, lb_y = {False: [], True: []}, {False: [], True: []}
    loss_index = {name: i for i, name in enumerate(LOSS_NAMES)}
    for (library, key), group in spectra.items():
        piece, flags = features.get(smiles_of[(library, key)], (None, None))
        for negative, mode_spectra in mode_groups(group).items():
            if flags is not None:
                seen = losses_seen(mode_spectra)
                for r, (name, modes, losses) in enumerate(NL_RULES):
                    if modes != "both" and (modes == "negative") != negative:
                        continue
                    nl[negative][r, int(flags[0][r]), int(any(seen[loss_index[l]] for l in losses))] += 1
                for s in mode_spectra:
                    value = survival(s)
                    if np.isfinite(value) and np.isfinite(s[5]):
                        lb_x[negative].append([1.0, s[5], flags[1], flags[2] / 1000.0])
                        lb_y[negative].append(logit(value))
            if piece is not None:
                mz, intensity = merged_peaks(mode_spectra)
                ions, cells, _ = ion_table(piece, mode_spectra, negative)
                hit = observed(ions, mz, intensity) > 0
                np.add.at(total_cells, cells, 1)
                np.add.at(seen_cells, cells[hit], 1)
    tables = {"nl": {}, "cells": None, "lb": {}}
    report["rules_on_train"] = {}
    for negative in (False, True):
        mode = "negative" if negative else "positive"
        rows = []
        weights = np.zeros((len(NL_RULES), 2, 2))
        for r, (name, modes, losses) in enumerate(NL_RULES):
            counts = nl[negative][r]
            if counts.sum() == 0:
                continue
            p_present = (counts[1, 1] + 0.5) / (counts[1].sum() + 1)
            p_absent = (counts[0, 1] + 0.5) / (counts[0].sum() + 1)
            weights[r, 1, 1], weights[r, 1, 0] = np.log(p_present), np.log(1 - p_present)
            weights[r, 0, 1], weights[r, 0, 0] = np.log(p_absent), np.log(1 - p_absent)
            rows.append({"rule": f"{name} -> {'/'.join(losses)}", "with_group": int(counts[1].sum()),
                         "seen_with": round(float(p_present), 3), "without_group": int(counts[0].sum()),
                         "seen_without": round(float(p_absent), 3),
                         "likelihood_ratio": round(float(p_present / p_absent), 2)})
        tables["nl"][negative] = weights
        report["rules_on_train"][f"nl_{mode}"] = rows
        x, y = np.array(lb_x[negative]), np.array(lb_y[negative])
        if len(y) > 20:
            coefficients, *_ = np.linalg.lstsq(x, y, rcond=None)
            residual = y - x @ coefficients
            tables["lb"][negative] = (coefficients, float(residual.std()))
            report["rules_on_train"][f"lability_{mode}"] = {
                "spectra": int(len(y)), "intercept": round(float(coefficients[0]), 3),
                "per_eV": round(float(coefficients[1]), 4), "per_labile_bond": round(float(coefficients[2]), 3),
                "per_kDa": round(float(coefficients[3]), 3),
                "r2": round(float(1 - residual.var() / y.var()), 3)}
    rate = (seen_cells + 0.5) / (total_cells + 1)
    tables["cells"] = rate
    summary = []  # the principles as train reads them: observed rate by bond class, charge, shift
    for klass, name in enumerate(BOND_CLASSES):
        for charge in range(3):
            for shift_code in range(3):
                select = np.array([cell_index(np.array([klass]), kind, charge, shift_code, carrier, negative)[0]
                                   for kind in range(3) for carrier in range(2) for negative in (False, True)])
                total = total_cells[select].sum()
                if total >= 50:
                    summary.append({"class": name, "charge": ["none", "other site", "likeliest site"][charge],
                                    "shift": tax.SHIFTS[shift_code], "ions": int(total),
                                    "seen": round(float(seen_cells[select].sum() / total), 4)})
    report["rules_on_train"]["cleavage_cells"] = summary
    stamp(f"rules on train: {json.dumps(report['rules_on_train'], default=str)[:3000]}")
    return tables


def score_member(smiles: str, spectra: list, tables: dict, features: dict) -> dict:
    out = {"nl": np.nan, "cdc_rules": np.nan, "cdc_counted": np.nan, "lb": np.nan}
    piece, flags = features.get(smiles, (None, None))
    groups = mode_groups(spectra)
    loss_index = {name: i for i, name in enumerate(LOSS_NAMES)}
    if flags is not None:
        total, read = 0.0, False
        for negative, mode_spectra in groups.items():
            weights = tables["nl"].get(negative)
            if weights is None:
                continue
            seen = losses_seen(mode_spectra)
            for r, (name, modes, losses) in enumerate(NL_RULES):
                if modes != "both" and (modes == "negative") != negative:
                    continue
                total += weights[r, int(flags[0][r]), int(any(seen[loss_index[l]] for l in losses))]
                read = True
        out["nl"] = total if read else np.nan
        misses = []
        for negative, mode_spectra in groups.items():
            if negative not in tables["lb"]:
                continue
            coefficients, spread = tables["lb"][negative]
            for s in mode_spectra:
                value = survival(s)
                if np.isfinite(value) and np.isfinite(s[5]):
                    predicted = coefficients @ np.array([1.0, s[5], flags[1], flags[2] / 1000.0])
                    misses.append(((logit(value) - predicted) / spread) ** 2)
        out["lb"] = -float(np.mean(misses)) if misses else np.nan
    if piece is not None:
        rules_total = counted_total = 0.0
        for negative, mode_spectra in groups.items():
            mz, intensity = merged_peaks(mode_spectra)
            if not len(mz):
                continue
            ions, cells, weights = ion_table(piece, mode_spectra, negative)
            counted = tables["cells"][cells]
            order = np.argsort(ions)
            ions, weights, counted = ions[order], weights[order], counted[order]
            tolerance = np.maximum(tax.TOLERANCE_DA, mz * tax.TOLERANCE_PPM * 1e-6)
            left = np.searchsorted(ions, mz - tolerance, side="left")
            right = np.searchsorted(ions, mz + tolerance, side="right")
            best_rule = np.full(len(mz), FLOOR_WEIGHT)
            best_count = np.full(len(mz), FLOOR_WEIGHT)
            for i in np.flatnonzero(right > left):
                best_rule[i] = max(FLOOR_WEIGHT, weights[left[i]:right[i]].max())
                best_count[i] = max(FLOOR_WEIGHT, counted[left[i]:right[i]].max())
            root = np.sqrt(intensity)
            rules_total += float(np.sum(root * np.log(best_rule)))
            counted_total += float(np.sum(root * np.log(best_count)))
        out["cdc_rules"], out["cdc_counted"] = rules_total, counted_total
    return out


def expected_rr(values: np.ndarray, answer: np.ndarray) -> float:
    """The answer's reciprocal rank by `values` (higher first, unscored last), ties broken at random: the mean of
    1 / (above + k) over k = 1 .. the size of the answer's tie"""
    values = np.where(np.isfinite(values), values, -np.inf)
    best = values[answer].max()
    above = int(np.sum(values > best))
    tied = int(np.sum(values == best))
    return float(np.mean(1.0 / (above + np.arange(1, tied + 1))))


def z(values: np.ndarray, ddof: int = 0) -> np.ndarray:
    known = np.isfinite(values)
    out = np.zeros(len(values))
    if known.sum() > 1:
        spread = float(np.std(values[known], ddof=ddof))
        if spread > 0:
            out[known] = (values[known] - values[known].mean()) / spread
    return out


def replay(window: pd.DataFrame, extra: dict) -> list[int]:
    """main's formula re-rank (238cf34: fused z + 0.5 fragment z; within a formula's slots z of that, ICEBERG and
    GLACIER, plus `extra` {column: weight}); returns the window's row positions in final order"""
    window = window.reset_index(drop=True)
    weight = z(window["fused"].to_numpy(float))
    fragments = window["fragment"].to_numpy(float)
    if np.isfinite(fragments).sum() > 1:
        known = np.isfinite(fragments)
        weight[known] += 0.5 * z(fragments[known])
    formulas = window["formula"].tolist()
    order = list(range(len(window)))
    for formula in set(f for f in formulas if isinstance(f, str)):
        slots = [i for i, f in enumerate(formulas) if f == formula]
        rank = dict(zip(slots, weight[slots]))
        columns = [(window[s].to_numpy(float)[slots], 1.0) for s in ("sim0", "sim1")]
        columns += [(window[s].to_numpy(float)[slots], w) for s, w in extra.items() if w]
        columns = [(c, w) for c, w in columns if np.isfinite(c).sum() > 1]
        if len(slots) > 1 and columns:
            final = z(weight[slots], ddof=1) + sum(w * z(c, ddof=1) for c, w in columns)
            rank = dict(zip(slots, np.round(final / 1e-9)))
        for slot, index in zip(slots, sorted(slots, key=lambda i: -rank[i])):
            order[slot] = index
    return order


FEATURES = ["nl", "cdc_rules", "cdc_counted", "lb"]


def evaluate(members: pd.DataFrame, windows: dict, report: dict) -> None:
    references = ["fused", "sim0", "sim1", "fragment"]
    summary = {}
    for split in PANEL_SPLITS:
        part = members[members["split"] == split]
        if part.empty:
            continue
        among = {name: [] for name in FEATURES + references + ["main"]}
        pairs = {name: {"confusion": [], "safe": []} for name in FEATURES}
        cuts = {name: {m: [] for m in CUT_MARGINS} for name in FEATURES}
        for molecule, group in part.groupby("molecule"):
            group = group.sort_values("main_rank")
            answer = group["is_answer"].to_numpy()
            if not answer.any():
                continue
            first = int(np.flatnonzero(answer)[0])
            among["main"].append(1.0 / (first + 1))
            for name in FEATURES + references:
                among[name].append(expected_rr(group[name].to_numpy(float), answer))
            rivals = list(range(first)) if first else [i for i in range(1, min(2, len(group))) if not answer[i]]
            kind = "confusion" if first else "safe"
            relation = group["relation"].to_numpy()
            for name in FEATURES:
                values = group[name].to_numpy(float)
                for i in rivals:
                    if np.isfinite(values[first]) and np.isfinite(values[i]):
                        pairs[name][kind].append((relation[i], values[first] > values[i], values[first] == values[i]))
                if np.isfinite(values).sum() < 2:
                    continue
                zs = z(values)
                best = zs[np.isfinite(values)].max()
                for margin in CUT_MARGINS:
                    kept = ~np.isfinite(values) | (zs >= best - margin)
                    cuts[name][margin].append((bool(kept[answer].any()), float(1 - kept.mean())))
        entry = {"molecules": len(among["main"]),
                 "mrr_among_isomers": {k: round(float(np.mean(v)), 4) for k, v in among.items() if v}}
        for name in FEATURES:
            entry[f"pairs_{name}"] = {}
            for kind in ("confusion", "safe"):
                rows = pairs[name][kind]
                if rows:
                    frame = pd.DataFrame(rows, columns=["relation", "right", "tie"])
                    entry[f"pairs_{name}"][kind] = {
                        "n": int(len(frame)), "answer_preferred": round(float(frame["right"].mean()), 3),
                        "tied": round(float(frame["tie"].mean()), 3),
                        "by_relation": {r: [int(len(g)), round(float(g["right"].mean()), 3),
                                            round(float(g["tie"].mean()), 3)] for r, g in frame.groupby("relation")}}
            entry[f"cut_{name}"] = {str(m): {"answer_kept": round(float(np.mean([k for k, _ in v])), 3),
                                             "members_cut": round(float(np.mean([c for _, c in v])), 3)}
                                    for m, v in cuts[name].items() if v}
        summary[split] = entry
        stamp(f"{split}: {json.dumps(entry)[:3000]}")
    report["among_isomers"] = summary
    replays = {}
    for split in PANEL_SPLITS:
        part = members[members["split"] == split]
        base_rr, changes, identical, total = [], {}, 0, 0
        for molecule, window in windows.get(split, {}).items():
            scored = part[part["molecule"] == molecule]
            if scored.empty:
                continue
            window = window.copy()
            for name in FEATURES:
                window[name] = window["smiles"].map(dict(zip(scored["smiles"], scored[name])))
            answers = window["smiles"].map(dict(zip(scored["smiles"], scored["is_answer"]))).eq(True).to_numpy()

            def rr(order):
                flags = answers[np.array(order)][:25]
                return 1.0 / (int(np.flatnonzero(flags)[0]) + 1) if flags.any() else 0.0
            base_order = replay(window, {})
            identical += int(base_order == list(range(len(window))))
            total += 1
            base = rr(base_order)
            base_rr.append(base)
            variants = {f"{name}@{w}": {name: w} for name in FEATURES for w in REPLAY_WEIGHTS}
            variants.update({f"nl+cdc_rules@{w}": {"nl": w, "cdc_rules": w} for w in REPLAY_WEIGHTS})
            variants.update({f"nl+cdc_rules+lb@{w}": {"nl": w, "cdc_rules": w, "lb": w} for w in REPLAY_WEIGHTS})
            for label, extra in variants.items():
                changes.setdefault(label, []).append(rr(replay(window, extra)) - base)
        if base_rr:
            replays[split] = {"molecules": len(base_rr), "base_mrr": round(float(np.mean(base_rr)), 4),
                              "replay_reproduces_dump": f"{identical}/{total}",
                              "changes": {k: [round(float(np.mean(v)), 4), int(np.sum(np.array(v) > 1e-9)),
                                              int(np.sum(np.array(v) < -1e-9))] for k, v in changes.items()}}
            stamp(f"replay {split}: {json.dumps(replays[split])}")
    report["replay"] = replays


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"smoke": SMOKE}
    started = time.time()
    stamp("reading train's metadata")
    meta = tax.read_meta()
    run = tax.located("candidates.parquet")
    molecules = pd.read_parquet(run / "molecules.parquet")
    window = pq.read_table(run / "candidates.parquet", filters=[("source", "=", "window")]).to_pandas()
    window = window[window["split"].isin(PANEL_SPLITS)]
    panel = meta[meta["ingest_lib"] == "enveda-np-examples"]
    excluded = set(panel["inchikey14"]) | set(window["key"].astype(str))
    stamp(f"left out of the counts: {len(excluded):,} structures (the panel's answers and window members)")
    tables = count_rules(meta, excluded, report)
    report["counting_seconds"] = round(time.time() - started, 1)
    (OUT / "isomer_features.json").write_text(json.dumps(report, indent=1, default=str))

    answers = panel.groupby("inchikey14")["normalized_smiles"].first()
    peaks = tax.read_peaks(panel["row"].to_numpy())
    panel_spectra = {key: spectra for (library, key), spectra in spectra_by_key(panel, peaks).items()}
    plans, needed, windows = [], [], {}
    for split in PANEL_SPLITS:
        chosen = molecules[molecules["split"] == split]
        if MOLECULES_PER_SPLIT:
            chosen = chosen.head(MOLECULES_PER_SPLIT)
        for molecule, answer_key in zip(chosen["molecule"], chosen["inchikey14"]):
            rows = window[(window["split"] == split) & (window["molecule_id"] == molecule)].sort_values("reranked")
            answer = answers.get(answer_key)
            if answer is None or rows.empty:
                continue
            windows.setdefault(split, {})[molecule] = rows.reset_index(drop=True)
            plans.append((split, molecule, answer_key, answer, rows))
            needed.append(answer)
            needed.extend(rows["smiles"].tolist())
    keys = tax.keyed(needed)
    stamp(f"metric keys of {len(keys):,} SMILES")
    member_rows, to_score = [], set()
    for split, molecule, answer_key, answer, rows in plans:
        target = keys.get(answer)
        hits = [i for i, s in enumerate(rows["smiles"]) if keys.get(s) == target]
        if not hits:
            continue
        formula = rows["formula"].iloc[hits[0]]
        mates = rows[rows["formula"] == formula]
        a = tax.describe(answer)
        for rank, (smiles, fused, sim0, sim1, fragment) in enumerate(zip(mates["smiles"], mates["fused"],
                                                                         mates["sim0"], mates["sim1"],
                                                                         mates["fragment"])):
            b = tax.describe(smiles)
            member_rows.append({"split": split, "molecule": molecule, "answer_key": answer_key, "smiles": smiles,
                                "main_rank": rank, "is_answer": keys.get(smiles) == target, "fused": fused,
                                "sim0": sim0, "sim1": sim1, "fragment": fragment,
                                "relation": tax.relation(a, b) if a and b else "unknown"})
            to_score.add(smiles)
    stamp(f"featurizing {len(to_score):,} panel window structures")
    features = featurize_many(sorted(to_score))
    stamp("scoring")
    scored = {}
    for row in member_rows:
        cache_key = (row["answer_key"], row["smiles"])
        if cache_key not in scored:
            scored[cache_key] = score_member(row["smiles"], panel_spectra.get(row["answer_key"], []), tables,
                                             features)
        row.update(scored[cache_key])
    members = pd.DataFrame(member_rows)
    members.to_parquet(OUT / "isomer_feature_members.parquet")
    stamp(f"scored {len(members):,} members of {members.groupby(['split', 'molecule']).ngroups} windows")
    evaluate(members, windows, report)
    report["total_seconds"] = round(time.time() - started, 1)
    (OUT / "isomer_features.json").write_text(json.dumps(report, indent=1, default=str))
    stamp("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
