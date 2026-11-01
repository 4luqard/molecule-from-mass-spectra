"""Fragment-explanation features of candidate structures against a molecule's MS/MS spectra.

The fragmenter is main.py's (_cut_masses, _fragment_masses, _fragment_carriers): the pieces a candidate's heavy atoms,
each with its hydrogens, fall into with no bond, any one bond, or any two bonds cut. A peak is explained at depth L
when its m/z, less a carrier its adduct allows and -2..+3 hydrogens, is within 0.005 Da of a piece made with at most L
cuts. Per spectrum a candidate gets explained shares (intensity-weighted and by count, at depth 1 and 2, with small
or any hydrogen shifts, of the top peaks, of the heavy half); a molecule's features are the mean over its first
SPECTRA spectra, and group features standardize each over the candidates of one list. Self-contained, so the
notebook layer and the offline training run the same code.
"""
from __future__ import annotations

from functools import lru_cache

import numba
import numpy as np
from rdkit import Chem
from scipy.stats import rankdata

TOLERANCE = 0.005
H_SHIFTS = (-2, -1, 0, 1, 2, 3)
PAIR_BONDS = 100
DECIMALS = 5
SPECTRA = 8
ATOM_MASSES = {"H": 1.00782503207, "C": 12.0, "N": 14.0030740048, "O": 15.9949146196, "F": 18.99840322,
               "P": 30.97376163, "S": 31.97207100, "Cl": 34.96885268, "Br": 78.9183371, "I": 126.904473}
ELEMENT_MASSES = np.array([ATOM_MASSES.get(Chem.GetPeriodicTable().GetElementSymbol(n),
                                           Chem.GetPeriodicTable().GetMostCommonIsotopeMass(n)) for n in range(119)])
ELECTRON = 0.00054857990
PROTON = 1.00727646677
IONS = {"NH4+": ATOM_MASSES["N"] + 4 * ATOM_MASSES["H"] - ELECTRON, "Na+": 22.9897692809 - ELECTRON,
        "K+": 38.96370668 - ELECTRON, "HCOO-": ATOM_MASSES["C"] + 2 * ATOM_MASSES["H"] + 2 * ATOM_MASSES["O"] - PROTON,
        "Cl-": ATOM_MASSES["Cl"] + ELECTRON}
CARRIERS = {"[M+H]+": (PROTON,), "[M-H2O+H]+": (PROTON,), "[M-2H2O+H]+": (PROTON,),
            "[M+NH4]+": (PROTON, IONS["NH4+"]), "[M+Na]+": (PROTON, IONS["Na+"]), "[M+K]+": (PROTON, IONS["K+"]),
            "[M-H]-": (-PROTON,), "[M-H2O-H]-": (-PROTON,), "[M+CH2O2-H]-": (-PROTON, IONS["HCOO-"]),
            "[M+Cl]-": (-PROTON, IONS["Cl-"])}
SPECTRUM_FEATURES = ("ex2", "ex1", "ex2_low", "cnt2", "top1", "top3", "top10", "heavy2", "ex2_c0")
FEATURES = SPECTRUM_FEATURES + ("log_pieces", "log_pieces1")


@numba.njit(nogil=True)
def _root(parent, atom):
    while parent[atom] != atom:
        parent[atom] = parent[parent[atom]]
        atom = parent[atom]
    return atom


@numba.njit(nogil=True)
def _join(atom_masses, begins, ends, kept, parent, sums):
    for atom in range(len(atom_masses)):
        parent[atom], sums[atom] = atom, 0.0
    for bond in range(len(begins)):
        if kept[bond]:
            b, e = _root(parent, begins[bond]), _root(parent, ends[bond])
            if b != e:
                parent[b] = e
    for atom in range(len(atom_masses)):
        sums[_root(parent, atom)] += atom_masses[atom]


@numba.njit(nogil=True)
def _record(parent, sums, atoms, masses, cuts, count):
    for index in range(len(atoms)):
        root = _root(parent, atoms[index])
        new = True
        for earlier in range(index):
            new = new and _root(parent, atoms[earlier]) != root
        if new:
            masses[count], cuts[count] = sums[root], len(atoms) // 2
            count += 1
    return count


@numba.njit(nogil=True)
def _cut_masses(atom_masses, begins, ends, pairs):
    n_atoms, n_bonds = len(atom_masses), len(begins)
    masses = np.empty(1 + n_atoms + 2 * n_bonds + (2 * n_bonds * (n_bonds - 1) if pairs else 0))
    cuts = np.empty(len(masses), dtype=np.int8)
    parent = np.empty(n_atoms, dtype=np.int64)
    sums = np.empty(n_atoms)
    kept = np.ones(n_bonds, dtype=np.bool_)
    bridges = np.zeros(n_bonds, dtype=np.bool_)
    bond_atoms, pair_atoms = np.empty(2, dtype=np.int64), np.empty(4, dtype=np.int64)
    masses[0], cuts[0] = 0.0, 0
    for atom in range(n_atoms):
        masses[0] += atom_masses[atom]
    count = np.int64(1)
    _join(atom_masses, begins, ends, kept, parent, sums)
    for atom in range(n_atoms):
        if parent[atom] == atom:
            masses[count], cuts[count] = sums[atom], 0
            count += 1
    for bond in range(n_bonds):
        kept[bond] = False
        _join(atom_masses, begins, ends, kept, parent, sums)
        kept[bond] = True
        bond_atoms[0], bond_atoms[1] = begins[bond], ends[bond]
        bridges[bond] = _root(parent, begins[bond]) != _root(parent, ends[bond])
        count = _record(parent, sums, bond_atoms, masses, cuts, count)
    if not pairs:
        return masses[:count], cuts[:count]
    _join(atom_masses, begins, ends, ~bridges, parent, sums)
    systems = np.empty(n_atoms, dtype=np.int64)
    for atom in range(n_atoms):
        systems[atom] = _root(parent, atom)
    for first in range(n_bonds):
        for second in range(first + 1, n_bonds):
            if bridges[first] != bridges[second]:
                continue
            if not bridges[first] and systems[begins[first]] != systems[begins[second]]:
                continue
            kept[first] = kept[second] = False
            _join(atom_masses, begins, ends, kept, parent, sums)
            kept[first] = kept[second] = True
            pair_atoms[0], pair_atoms[1], pair_atoms[2], pair_atoms[3] = begins[first], ends[first], begins[second], ends[second]
            count = _record(parent, sums, pair_atoms, masses, cuts, count)
    return masses[:count], cuts[:count]


@lru_cache(maxsize=300_000)
def fragment_masses(smiles: str):
    """Distinct piece masses of a SMILES, ascending, with the fewest cuts making each; None if RDKit cannot read it."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    atoms = [molecule.GetAtomWithIdx(i) for i in range(molecule.GetNumAtoms())]
    numbers = np.array([a.GetAtomicNum() for a in atoms], dtype=np.int64)
    hydrogens = np.array([a.GetTotalNumHs(includeNeighbors=True) for a in atoms], dtype=np.int64)
    bonds = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in molecule.GetBonds()], dtype=np.int64).reshape(-1, 2)
    heavy = numbers != 1
    if not heavy.any():
        return None
    bonds = (np.cumsum(heavy) - 1)[bonds[heavy[bonds].all(axis=1)]]
    atom_masses = ELEMENT_MASSES[numbers[heavy]] + ATOM_MASSES["H"] * hydrogens[heavy]
    begins, ends = np.ascontiguousarray(bonds.T) if len(bonds) else (np.zeros(0, np.int64), np.zeros(0, np.int64))
    masses, cuts = _cut_masses(atom_masses, np.ascontiguousarray(begins), np.ascontiguousarray(ends), len(bonds) <= PAIR_BONDS)
    keys = np.rint(masses * 10.0 ** DECIMALS).astype(np.int64)
    order = np.lexsort((cuts, keys))
    keys, cuts = keys[order], cuts[order]
    first = np.ones(len(keys), dtype=bool)
    first[1:] = keys[1:] != keys[:-1]
    masses, cuts = keys[first] / 10.0 ** DECIMALS, cuts[first]
    masses.flags.writeable = cuts.flags.writeable = False
    return masses, cuts


def carriers(adduct, mode):
    adduct = adduct.strip() if isinstance(adduct, str) else ""
    if adduct in CARRIERS:
        return CARRIERS[adduct]
    sign = adduct[-1:] if adduct[-1:] in ("+", "-") else {"positive": "+", "negative": "-"}.get(mode, "")
    if sign == "+":
        return (PROTON,)
    if sign == "-":
        return (-PROTON,)
    return PROTON, -PROTON


class Query:
    """A molecule's spectra prepared once: each spectrum's targets (peak m/z less each carrier and hydrogen shift)."""

    def __init__(self, spectra):
        """spectra: (m/z array, intensity array, adduct, ionization mode, precursor m/z) per spectrum."""
        shifts = ATOM_MASSES["H"] * np.array(H_SHIFTS)
        low = np.abs(np.array(H_SHIFTS)) <= 1
        self.items = []
        for mzs, intensities, adduct, mode, precursor in spectra[:SPECTRA]:
            mzs = np.asarray(mzs, dtype=np.float64)
            w = np.asarray(intensities, dtype=np.float64)
            kept = np.isfinite(w) & (w > 0) & np.isfinite(mzs)
            if precursor is not None and np.isfinite(precursor):
                kept &= mzs <= precursor + 0.5  # the precursor's isotopes and noise above it carry no fragment
            if kept.sum() == 0:
                continue
            mzs, w = mzs[kept], w[kept]
            car = np.asarray(carriers(adduct, mode))
            offsets = np.add.outer(car, shifts)  # (carriers, shifts)
            lowmask = np.broadcast_to(low, offsets.shape).ravel()
            targets = mzs[:, None] - offsets.ravel()[None, :]  # (peaks, offsets)
            order = np.argsort(-w)
            rank = np.empty(len(w), int)
            rank[order] = np.arange(len(w))
            heavy = mzs >= (np.nanmax(mzs) if precursor is None or not np.isfinite(precursor) else precursor) / 2
            self.items.append(dict(t=targets, low=lowmask, w=w / w.sum(), rank=rank, heavy=heavy,
                                   precursor=precursor))

    def explain(self, smiles):
        """The candidate's spectrum features (mean over spectra) and piece counts; None if RDKit cannot read it."""
        pieces = fragment_masses(smiles)
        if pieces is None:
            return None
        masses, cuts = pieces
        out = np.zeros(len(SPECTRUM_FEATURES))
        if not self.items:
            return np.concatenate([out, [np.log1p(len(masses)), np.log1p(int((cuts <= 1).sum()))]])
        for item in self.items:
            t = item["t"]
            first = np.searchsorted(masses, t - TOLERANCE, side="left")
            last = np.searchsorted(masses, t + TOLERANCE, side="right")
            made1 = np.concatenate(([0], np.cumsum(cuts <= 1)))
            made0 = np.concatenate(([0], np.cumsum(cuts <= 0)))
            hit2 = last > first
            hit1 = made1[last] > made1[first]
            hit0 = made0[last] > made0[first]
            p2, p1, p0 = hit2.any(1), hit1.any(1), hit0.any(1)
            plow = hit2[:, item["low"]].any(1)
            w, rank = item["w"], item["rank"]
            top1, top3, top10 = rank < 1, rank < 3, rank < 10
            heavy = item["heavy"]
            hw = w[heavy].sum()
            out += np.array([
                (w * p2).sum(), (w * p1).sum(), (w * plow).sum(), p2.mean(),
                p2[top1].mean(), p2[top3].mean(), p2[top10].mean(),
                (w * p2)[heavy].sum() / hw if hw > 0 else 0.0,
                (w * p0).sum()])
        out /= len(self.items)
        return np.concatenate([out, [np.log1p(len(masses)), np.log1p(int((cuts <= 1).sum()))]])


def group_features(values: np.ndarray) -> np.ndarray:
    """Per-list features: each raw feature, its z-score over the list, its gap to the list's best, its rank share."""
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    mean, std = values.mean(0), values.std(0)
    z = (values - mean) / np.where(std > 1e-9, std, 1.0)
    gap = values - values.max(0)
    ranks = (rankdata(values, method="average", axis=0) - 1) / max(n - 1, 1)  # ties share a rank: no order leaks
    return np.hstack([values, z, gap, ranks, np.full((n, 1), np.log(n))])


GROUP_FEATURES = [f"{f}" for f in FEATURES] + [f"{f}_z" for f in FEATURES] + [f"{f}_gap" for f in FEATURES] + \
    [f"{f}_rank" for f in FEATURES] + ["log_group"]
