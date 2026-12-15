"""A few de novo guesses per molecule from its first formulas, chosen by the cosine of their predicted spectra.

A walking skeleton of guessing the molecules a library does not hold:
1. formulas: formula_lists lists a molecule's candidate formulas and
   formula_scoring cuts them by its spectra; its FORMULAS first, the kept
   formulas closest to its measured mass first, are taken;
2. SMILES: molecules of those formulas, two halves of library molecules
   joined at an acyclic amide or sulfonamide bond. Each formula's SPLITS
   best ways into a head's and a tail's formula are taken, those whose two
   cleavage ions (the head's acylium or sulfonylium, the tail's protonated
   amine) the molecule's most intense peaks hold most first, then those
   whose halves the most library molecules hold, each with up to ISOMERS
   isomers of each half;
3. spectra: one spectrum predicted for each, the ions of cutting each
   acyclic single bond, the joining bond's the strongest;
4. ranking: the GUESSES candidates whose predicted spectra are most
   cosine-similar to the molecule's spectra are guessed, the measure
   pipeline.py ranks the library's molecules by.

Each CV fold reads its formula rules and halves from the other folds, as
pipeline.py's library is: the formula lists' rules from their spectra, the
fragment tolerances, genuineness and keep margins from their calibration
molecules (formula_scoring's), the halves from their molecules. The holdout
is guessed from all folds and test from all of train.
"""
import hashlib
import inspect
import pickle
import time
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdMolDescriptors
from scipy import sparse

from casmi26 import formula_from_mass as ffm
from casmi26 import formula_from_spectrum as fs
from casmi26 import formula_lists as fl
from casmi26 import formula_scoring as fsc
from casmi26 import pipeline as main

RDLogger.DisableLog("rdApp.*")
LINKS = {"amide": "[CX3;!R](=O)-!@[NX3]", "sulfonamide": "[SX4;!R](=O)(=O)-!@[NX3]"}  # cut bond: first to last atom
EVIDENCE_PEAKS = 10  # most intense peaks of each positive-mode spectrum cleavage ions are looked for among
EVIDENCE_PPM = 15.0  # ppm a cleavage ion may lie from a peak
EVIDENCE_FLOOR = 0.002  # Da it may always lie from one
LINK_WEIGHT = 1.0  # intensity of the joining bond's predicted ions
BOND_WEIGHT = 0.25  # of other acyclic single bonds' ions
PRECURSOR_WEIGHT = 0.5  # of the precursor ion
FORMULAS = 3  # a molecule's first formulas its candidates are made of
SPLITS = 3  # best ways each formula splits into a head's and a tail's formula
ISOMERS = 4  # commonest isomers of each half per split
GUESSES = 25  # candidates of highest predicted cosine guessed per molecule; all but the best take free places only
PROFILE_MOLECULES = 3  # library molecules holding a half whose spectra make its profile
PROFILE_SPECTRA = 2  # positive-mode spectra of each
PROFILE_MARGIN = 0.5  # Da past a half's cleavage ion its profile keeps
SPLIT_CHUNK = 2_000  # molecules per task of the process pool that splits them
HYDROGEN = main.MONOISOTOPIC_MASSES["H"]
ELECTRON = main.ELECTRON_MASS
KEY_LIMITS = (1 << ffm.KEY_BITS) - 1  # most atoms of each element a formula key holds
_PATTERNS = {kind: Chem.MolFromSmarts(smarts) for kind, smarts in LINKS.items()}


def _log(message: str) -> None:
    ffm._log(message)


def _cache_dir(data_dir: Path) -> Path:
    """Where caches of data_dir's data are kept: next to it, or in /tmp when it is Kaggle's read-only input."""
    return Path("/tmp/cache") if data_dir.resolve().is_relative_to(main.KAGGLE_INPUT) else data_dir.parent / "cache"


# ---- Halves ----

def _side(molecule: Chem.Mol, start: int, banned: int) -> set[int]:
    """Atoms reached from `start` without passing `banned`."""
    seen, stack = {start}, [start]
    while stack:
        for neighbour in molecule.GetAtomWithIdx(stack.pop()).GetNeighbors():
            j = neighbour.GetIdx()
            if j != banned and j not in seen:
                seen.add(j)
                stack.append(j)
    return seen


def splits(smiles: str) -> list[tuple[str, str, str]]:
    """Each LINKS bond of a molecule cut: its kind, the head (the carbonyl or sulfonyl side, its cut atom mapped 1)
    and the tail (the N side, mapped 2), as SMILES whose cut atoms keep their hydrogens in the molecule."""
    molecule = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if molecule is None:
        return []
    out = []
    for kind, pattern in _PATTERNS.items():
        for match in molecule.GetSubstructMatches(pattern):
            head_atom, tail_atom = match[0], match[-1]
            head = _side(molecule, head_atom, tail_atom)
            if tail_atom in head:
                continue
            molecule.GetAtomWithIdx(head_atom).SetAtomMapNum(1)
            molecule.GetAtomWithIdx(tail_atom).SetAtomMapNum(2)
            out.append((kind, Chem.MolFragmentToSmiles(molecule, atomsToUse=sorted(head)),
                        Chem.MolFragmentToSmiles(molecule, atomsToUse=[
                            i for i in range(molecule.GetNumAtoms()) if i not in head])))
            molecule.GetAtomWithIdx(head_atom).SetAtomMapNum(0)
            molecule.GetAtomWithIdx(tail_atom).SetAtomMapNum(0)
    return out


def half_counts(smiles: str) -> tuple[int, ...]:
    """A half's atoms of each of ffm.ELEMENTS, hydrogens included; () for another element or a charged atom
    other than N or O, as a formula key cannot hold it."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return ()
    counts = dict.fromkeys(ffm.ELEMENTS, 0)
    for atom in molecule.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol not in counts or (atom.GetFormalCharge() and symbol not in ("N", "O")):
            return ()
        counts[symbol] += 1
        counts["H"] += atom.GetTotalNumHs()
    return tuple(counts.values())


def join(head: str, tail: str) -> str | None:
    """The molecule of a head and a tail bonded at their cut atoms, as canonical SMILES; None if it fails."""
    a, b = Chem.MolFromSmiles(head), Chem.MolFromSmiles(tail)
    if a is None or b is None:
        return None
    molecule = Chem.RWMol(Chem.CombineMols(a, b))
    ends = {atom.GetAtomMapNum(): atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetAtomMapNum()}
    if sorted(ends) != [1, 2]:
        return None
    molecule.AddBond(ends[1], ends[2], Chem.BondType.SINGLE)
    for index in ends.values():
        molecule.GetAtomWithIdx(index).SetAtomMapNum(0)
        molecule.GetAtomWithIdx(index).SetNumRadicalElectrons(0)
    try:
        Chem.SanitizeMol(molecule)
    except Chem.rdchem.MolSanitizeException:
        return None
    return Chem.MolToSmiles(molecule)


def _split_chunk(smiles: list[str]) -> list[list[tuple[str, str, str]]]:
    return [splits(s) for s in smiles]


def _count_chunk(smiles: list[str]) -> list[tuple[int, ...]]:
    return [half_counts(s) for s in smiles]


def _pooled(function, items: list, chunk: int) -> list:
    """function over chunks of `items` on main.N_JOBS forked processes, in order."""
    chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    if main.N_JOBS == 1 or len(chunks) == 1:
        return [out for part in map(function, chunks) for out in part]
    with get_context("fork").Pool(main.N_JOBS) as pool:
        return [out for part in pool.map(function, chunks) for out in part]


@dataclass(frozen=True)
class Halves:
    """Every train molecule's splits, and each distinct half once with its atoms, key and mass."""

    molecule: np.ndarray  # InChIKey14 code (TrainData.molecule_codes) of each split's molecule
    kind: np.ndarray  # place in LINKS
    head: np.ndarray  # index of each split's head in smiles
    tail: np.ndarray
    smiles: np.ndarray  # each distinct half
    counts: np.ndarray  # its atoms of each ffm.ELEMENTS
    keys: np.ndarray  # ffm.KEY_WEIGHTS key of counts
    masses: np.ndarray  # Da, monoisotopic


def halves_of(molecules: np.ndarray, smiles: list[str]) -> Halves:
    """Splits each of the molecules (InChIKey14 codes, and their SMILES) at its LINKS bonds, on main.N_JOBS
    processes; splits with a half a formula key cannot hold are dropped."""
    found = _pooled(_split_chunk, list(smiles), SPLIT_CHUNK)
    rows = [(code, kind, head, tail) for code, cut in zip(molecules, found) for kind, head, tail in cut]
    frame = pd.DataFrame(rows, columns=["molecule", "kind", "head", "tail"])
    distinct, index = np.unique(np.concatenate([frame["head"].to_numpy(str), frame["tail"].to_numpy(str)]),
                                return_inverse=True)
    counts = _pooled(_count_chunk, distinct.tolist(), 4 * SPLIT_CHUNK)
    matrix = np.array([c if c else (0,) * len(ffm.ELEMENTS) for c in counts], np.int64).reshape(-1, len(ffm.ELEMENTS))
    usable = np.array([bool(c) for c in counts], bool) & (matrix <= KEY_LIMITS).all(axis=1)
    head, tail = index[:len(frame)], index[len(frame):]
    keep = usable[head] & usable[tail]
    return Halves(molecule=frame["molecule"].to_numpy(np.int64)[keep],
                  kind=frame["kind"].map({kind: k for k, kind in enumerate(LINKS)}).to_numpy(np.int64)[keep],
                  head=head[keep], tail=tail[keep], smiles=distinct, counts=matrix, keys=matrix @ ffm.KEY_WEIGHTS,
                  masses=matrix @ ffm.ELEMENT_MASSES)


def _halves_key(molecules: np.ndarray, smiles: list[str]) -> str:
    """What halves_of of the molecules and their SMILES depends on: them, the code that splits and counts them,
    the bonds it cuts, the formula keys' elements, limits, weights and masses, and RDKit's version."""
    code = "".join(inspect.getsource(part) for part in (Halves, _side, splits, half_counts, halves_of, _split_chunk,
                                                        _count_chunk, _pooled))
    digest = hashlib.sha256()
    for part in (code.encode(), repr(LINKS).encode(), repr(ffm.ELEMENTS).encode(), KEY_LIMITS.tobytes(),
                 ffm.KEY_WEIGHTS.tobytes(), ffm.ELEMENT_MASSES.tobytes(), rdBase.rdkitVersion.encode(),
                 np.asarray(molecules, np.int64).tobytes(), "\n".join(smiles).encode()):
        digest.update(part)
    return digest.hexdigest()


def halves(data: ffm.TrainData, data_dir: Path) -> Halves:
    """halves_of every train molecule, each from its first train row's SMILES.

    Splitting takes over a minute, so its output is kept in cache/halves/
    next to data_dir by its _halves_key, which any change to what it depends
    on changes.
    """
    started = time.time()
    first = pd.Series(np.arange(len(data.molecule_codes))).groupby(data.molecule_codes).first()
    first = first[first.index >= 0]
    smiles = pd.read_parquet(data_dir / "train.parquet", columns=["normalized_smiles"])["normalized_smiles"]
    molecules, texts = first.index.to_numpy(), smiles.to_numpy()[first.to_numpy()].tolist()
    path = _cache_dir(data_dir) / "halves" / f"{_halves_key(molecules, texts)}.pickle"
    cached = path.is_file()
    if cached:
        out = pickle.loads(path.read_bytes())
    else:
        out = halves_of(molecules, texts)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL))
        temporary.replace(path)
    _log(f"Split {len(first):,} train molecules into {len(out.head):,} pairs of {len(out.smiles):,} halves "
         f"in {time.time() - started:.0f} s" + (f", read from {path.parent}" if cached else ""))
    return out


@dataclass(frozen=True)
class Blocks:
    """A library's halves: per LINKS kind and side, each formula key's commonest half and how many library
    molecules hold that half, the keys ascending; and every half of each key, commonest first."""

    halves: Halves
    sides: tuple  # per kind: (head keys, head half, its molecules, tail keys, tail half, its molecules)
    isomers: tuple  # per kind: the same six arrays over every half, by key then commonness


def blocks(halves: Halves, library_molecules: np.ndarray) -> Blocks:
    """The Blocks of the library holding `library_molecules` (InChIKey14 codes)."""
    mine = np.isin(halves.molecule, library_molecules)
    sides, isomers = [], []
    for k in range(len(LINKS)):
        kind = mine & (halves.kind == k)
        side, every = [], []
        for column in (halves.head, halves.tail):
            held = pd.DataFrame({"half": column[kind], "molecule": halves.molecule[kind]}).drop_duplicates()
            molecules = held.groupby("half").size()
            frame = pd.DataFrame({"half": molecules.index.to_numpy(), "n": molecules.to_numpy()})
            frame["key"] = halves.keys[frame["half"].to_numpy()]
            frame = frame.sort_values(["key", "n", "half"], ascending=[True, False, True])
            top = frame.drop_duplicates("key")
            side += [top["key"].to_numpy(), top["half"].to_numpy(), top["n"].to_numpy()]
            every += [frame["key"].to_numpy(), frame["half"].to_numpy(), frame["n"].to_numpy()]
        sides.append(tuple(side))
        isomers.append(tuple(every))
    return Blocks(halves, tuple(sides), tuple(isomers))


def _held(ions: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    """Whether each ion lies within EVIDENCE_PPM, or EVIDENCE_FLOOR, of one of the ascending `peaks`."""
    if not len(peaks):
        return np.zeros(len(ions), bool)
    place = np.searchsorted(peaks, ions)
    nearest = np.minimum(np.abs(peaks[np.minimum(place, len(peaks) - 1)] - ions),
                         np.abs(peaks[np.maximum(place - 1, 0)] - ions))
    return nearest <= np.maximum(ions * EVIDENCE_PPM * 1e-6, EVIDENCE_FLOOR)


def candidates(blocks: Blocks, formula: np.ndarray, peaks: np.ndarray, partitions: int, isomers: int
               ) -> list[tuple[int, int, int, float]]:
    """Pairs making `formula`: the `partitions` best ways to split it into a head's and a tail's formula of one
    LINKS kind, those whose two cleavage ions `peaks` (ascending m/z of positive-mode peaks) hold most first, then
    those whose commonest halves the most library molecules hold; each with up to `isomers` of its heads and of
    its tails, the commonest first. A split's head can only hold as many atoms of each element as the formula.

    Returns:
        Each pair's head, tail, how many of its two cleavage ions `peaks` hold, and the log of how many library
        molecules hold each half, summed; the best split's pairs first.
    """
    halves, key, splits = blocks.halves, int(np.asarray(formula) @ ffm.KEY_WEIGHTS), []
    for (head_keys, head_half, head_n, tail_keys, tail_half, tail_n), every in zip(blocks.sides, blocks.isomers):
        if not len(head_keys) or not len(tail_keys):
            continue
        fits = np.flatnonzero((halves.counts[head_half] <= formula).all(axis=1))
        wanted = key - head_keys[fits]
        place = np.minimum(np.searchsorted(tail_keys, wanted), len(tail_keys) - 1)
        found = tail_keys[place] == wanted
        heads, tails = fits[found], place[found]
        evidence = (_held(halves.masses[head_half[heads]] - ELECTRON, peaks).astype(int)
                    + _held(halves.masses[tail_half[tails]] + 2 * HYDROGEN - ELECTRON, peaks))
        prior = np.log(head_n[heads]) + np.log(tail_n[tails])
        splits += [(e, p, head_keys[h], tail_keys[t], every) for e, p, h, t in zip(evidence, prior, heads, tails)]
    splits.sort(key=lambda split: (-split[0], -split[1]))
    pairs = []
    for evidence, _, head_key, tail_key, (all_head_keys, all_heads, all_head_n, all_tail_keys, all_tails,
                                           all_tail_n) in splits[:partitions]:
        h = slice(np.searchsorted(all_head_keys, head_key), np.searchsorted(all_head_keys, head_key, "right"))
        t = slice(np.searchsorted(all_tail_keys, tail_key), np.searchsorted(all_tail_keys, tail_key, "right"))
        for head, n_head in list(zip(all_heads[h], all_head_n[h]))[:isomers]:
            for tail, n_tail in list(zip(all_tails[t], all_tail_n[t]))[:isomers]:
                pairs.append((int(head), int(tail), int(evidence), float(np.log(n_head) + np.log(n_tail))))
    return pairs


# ---- Predicted spectra ----

def predicted(smiles: str, positive: bool) -> tuple[np.ndarray, np.ndarray]:
    """m/z and intensities of one spectrum predicted for a molecule.

    Cutting an acyclic single bond leaves either side charged, as itself
    (an acylium) or with two more hydrogens (a protonated amine, the other
    side leaving one short); a negative ion weighs two protons less. The
    joining bond's ions weigh LINK_WEIGHT, other bonds' BOND_WEIGHT, and the
    [M+H]+ or [M-H]- ion PRECURSOR_WEIGHT.
    """
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return np.zeros(0), np.zeros(0)
    links = {molecule.GetBondBetweenAtoms(match[0], match[-1]).GetIdx()
             for pattern in _PATTERNS.values() for match in molecule.GetSubstructMatches(pattern)}
    atom_masses = np.array([main.MONOISOTOPIC_MASSES[atom.GetSymbol()] + atom.GetTotalNumHs() * HYDROGEN
                            for atom in molecule.GetAtoms()])
    total = atom_masses.sum()
    offset = -ELECTRON if positive else -ELECTRON - 2 * (HYDROGEN - ELECTRON)
    mzs, weights = [total + HYDROGEN + offset], [PRECURSOR_WEIGHT]
    for bond in molecule.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        side = atom_masses[list(_side(molecule, bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))].sum()
        weight = LINK_WEIGHT if bond.GetIdx() in links else BOND_WEIGHT
        for part in (side, total - side):
            mzs += [part + offset, part + 2 * HYDROGEN + offset]
            weights += [weight, weight]
    return np.array(mzs), np.array(weights)


def vectors(spectra: list[tuple[np.ndarray, np.ndarray]]) -> sparse.csr_matrix:
    """main._vectors of predicted spectra: unit vectors of square-rooted intensities in BIN_WIDTH bins."""
    mzs = np.concatenate([mz for mz, _ in spectra] + [np.zeros(0)])
    intensities = np.concatenate([w for _, w in spectra] + [np.zeros(0)])
    indptr = np.concatenate([[0], np.cumsum([len(mz) for mz, _ in spectra])])
    bins = np.clip(mzs / main.BIN_WIDTH, 0, main.N_BINS - 1).astype(np.int32)
    out = sparse.csr_matrix((np.sqrt(intensities, dtype=np.float32), bins, indptr),
                            shape=(len(spectra), main.N_BINS))
    out.sum_duplicates()
    norms = np.repeat(sparse.linalg.norm(out, axis=1), np.diff(out.indptr))
    out.data /= np.where(norms > 0, norms, 1).astype(np.float32)
    return out


def holders(halves: Halves, spectra_of: pd.Series) -> dict:
    """Each half's first PROFILE_MOLECULES library molecules (InChIKey14 codes) with spectra in `spectra_of`."""
    out = {}
    for side in (halves.head, halves.tail):
        frame = pd.DataFrame({"half": side, "molecule": halves.molecule}).drop_duplicates()
        frame = frame[frame["molecule"].isin(spectra_of.index)]
        for half, molecules in frame.groupby("half")["molecule"]:
            out[half] = molecules.to_numpy()[:PROFILE_MOLECULES]
    return out


def profile(spectra: sparse.csr_matrix, ion: float) -> sparse.csr_matrix:
    """A half's profile: the mean of its holders' `spectra` (main._vectors), cut at its cleavage `ion` plus
    PROFILE_MARGIN, where the fragments of its other half begin to dominate."""
    keep = spectra.indices <= (ion + PROFILE_MARGIN) / main.BIN_WIDTH
    out = sparse.csr_matrix((spectra.data[keep] / spectra.shape[0], spectra.indices[keep], [0, int(keep.sum())]),
                            shape=(1, main.N_BINS))
    out.sum_duplicates()
    return out


def halfwise(parts: list, mass: float, positive: bool) -> sparse.csr_matrix:
    """One spectrum predicted for a molecule from its halves' profiles (None for a half without one) and its
    [M+H]+ or [M-H]- ion at PRECURSOR_WEIGHT of their strongest bin, as a unit vector."""
    parts = [part for part in parts if part is not None and part.nnz]
    total = sum(parts[1:], parts[0]) if parts else sparse.csr_matrix((1, main.N_BINS), dtype=np.float32)
    ion = mass + (HYDROGEN - ELECTRON if positive else ELECTRON - HYDROGEN)
    strongest = float(total.data.max()) if total.nnz else 1.0
    total = total + sparse.csr_matrix(([PRECURSOR_WEIGHT * strongest], ([0], [min(int(ion / main.BIN_WIDTH),
                                                                                  main.N_BINS - 1)])),
                                      shape=(1, main.N_BINS))
    total = sparse.csr_matrix(total, dtype=np.float32)
    total.sum_duplicates()
    total.data /= np.float32(np.linalg.norm(total.data))
    total.indices = total.indices.astype(np.int32)
    return total


# ---- Formulas ----

@dataclass(frozen=True)
class Rules:
    """What guessing one fold's molecules reads from train: formula lists, their cut's calibration, and blocks."""

    tolerances: dict
    genuine_table: np.ndarray
    margins: np.ndarray
    blocks: Blocks
    holders: dict  # each half's library molecules whose spectra make its profile
    spectra_of: pd.Series  # each library molecule's first PROFILE_SPECTRA positive-mode train rows


@dataclass(frozen=True)
class Learned:
    """Every fold's Rules, and what they share: the train data, the lists of each fold, and the peaks read."""

    data: ffm.TrainData
    libraries: dict
    policies: dict
    lists: dict
    ions: dict
    peaks: fs.Peaks
    rules: dict


def learn(data_dir: Path, data: ffm.TrainData, folds: tuple[int, ...], guessed_rows: np.ndarray,
          query_peaks: fs.Peaks | None = None) -> Learned:
    """Each of `folds`' Rules: a CV fold's from the other CV folds, the holdout's (-1) from all of them and
    ffm.QUERY_FOLD's from all of train, holdout included.

    Args:
        data_dir: Holds train.parquet.
        data: ffm._train_data, with any query rows of QUERY_FOLD.
        folds: Folds to guess molecules of.
        guessed_rows: Train rows of the molecules to guess; their peaks are read with the calibration ones.
        query_peaks: Peaks of the query rows, already read.
    """
    started = time.time()
    path = (_cache_dir(data_dir) / "learned" / f"{_learned_key(data, folds, guessed_rows)}.pickle"
            if query_peaks is None else None)
    if path is not None and path.is_file():
        libraries, policies, lists, ions, rules = pickle.loads(path.read_bytes())
        fl.set_adducts(data.train["adduct"].cat.categories)  # what fl.fit sets, its hypotheses refer to them
        peaks = _peaks(data_dir, data, ions, guessed_rows, query_peaks)
        _log(f"Read the de novo rules of folds {list(folds)} from {path.parent} in {time.time() - started:.0f} s")
        return Learned(data, libraries, policies, lists, ions, peaks, rules)
    halves_ = halves(data, data_dir)  # first: its processes fork before any thread starts
    cv = np.arange(main.N_FOLDS)
    library_rows = {fold: np.flatnonzero((data.folds >= 0) & (data.folds != fold)) if fold in cv
                    else np.flatnonzero(data.folds >= (0 if fold == -1 else -1)) for fold in (*cv, *folds)}
    libraries = {fold: ffm._library_of(data, rows) for fold, rows in library_rows.items()}
    with_formula = np.isfinite(data.mass) & (data.formula_codes >= 0)
    with_formula[with_formula] = data.formula_usable[data.formula_codes[with_formula]]
    cv_spectra = fl._spectra(data, np.flatnonzero(with_formula & (data.folds >= 0)))
    all_spectra = fl._spectra(data, np.flatnonzero(with_formula & (data.folds >= -1))) \
        if ffm.QUERY_FOLD in folds else None
    policies = {fold: fl.fit(data, all_spectra if fold == ffm.QUERY_FOLD else cv_spectra, libraries[fold], fold)
                for fold in libraries}
    lists = {fold: fsc._fold_lists(policies[fold], np.maximum(libraries[fold]["bounds"], fs.BOUND_FLOORS))
             for fold in libraries}
    _log(f"Formula rules of folds {sorted(libraries)} in {time.time() - started:.0f} s")
    ions = fsc._reading_ions(data.train["adduct"].cat.categories)
    calibration_rows, _ = fsc._scored_rows(data, ions)
    peaks = _peaks(data_dir, data, ions, guessed_rows, query_peaks)
    adduct_codes = data.train["adduct"].cat.codes.to_numpy()
    positive = data.train["ionization_mode"].to_numpy().astype(str) == "positive"
    single = np.array([fs._ion(adduct) is not None and fs._ion(adduct)[0] == 1
                       for adduct in data.train["adduct"].cat.categories] + [False])
    rules = {}
    for fold in folds:
        calibrating = calibration_rows[data.folds[calibration_rows] != fold] if fold in cv else calibration_rows
        tolerance_rows = calibrating[single[adduct_codes[calibrating]]]
        calibration = fsc._calibration_errors(
            peaks, tolerance_rows, data.train["adduct"].to_numpy()[tolerance_rows].astype(str),
            data.formula_counts[data.formula_codes[tolerance_rows]], data.family[tolerance_rows],
            data.train["ionization_mode"].to_numpy()[tolerance_rows].astype(str), ions)
        tolerances = fs._tolerances(calibration, data.train["ionization_mode"].cat.categories)
        calibrators = fsc._molecules(data, libraries, policies, ions, tolerances, calibrating)
        selected = fsc._selected(calibrators, peaks)
        genuine_table = fsc._genuine_table(fsc._genuineness(calibrators, selected))
        calibrated = fsc._score_all(calibrators, selected, lists, genuine_table,
                                    np.zeros((len(fsc.VARIANTS), len(fsc.KEEP_SHARES))))
        library_molecules = np.unique(data.molecule_codes[library_rows[fold]])
        library = library_rows[fold][positive[library_rows[fold]]]
        spectra_of = (pd.DataFrame({"row": library, "molecule": data.molecule_codes[library]})
                      .groupby("molecule").head(PROFILE_SPECTRA).groupby("molecule")["row"].apply(np.asarray))
        rules[fold] = Rules(tolerances, genuine_table, fsc._margins(calibrated["gap"]),
                            blocks(halves_, library_molecules[library_molecules >= 0]),
                            holders(halves_, spectra_of), spectra_of)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(pickle.dumps((libraries, policies, lists, ions, rules), protocol=pickle.HIGHEST_PROTOCOL))
        temporary.replace(path)
        _log(f"Kept the de novo rules in {path.parent}, {path.stat().st_size / 1e6:.0f} MB")
    _log(f"Learned the de novo rules of folds {list(folds)} in {time.time() - started:.0f} s")
    return Learned(data, libraries, policies, lists, ions, peaks, rules)


def _peaks(data_dir: Path, data: ffm.TrainData, ions, guessed_rows: np.ndarray, query_peaks: fs.Peaks | None
           ) -> fs.Peaks:
    """The peaks learn reads: of the calibration rows and `guessed_rows`, then the query rows'."""
    calibration_rows, _ = fsc._scored_rows(data, ions)
    peaks = fsc._read_peaks(data_dir, np.union1d(calibration_rows, guessed_rows), data.mz,
                            cache=_cache_dir(data_dir) / "peaks")  # the same rows each validation run
    if query_peaks is not None:
        peaks = fs.Peaks(np.concatenate([peaks.rows, query_peaks.rows]),
                         np.concatenate([peaks.mzs, query_peaks.mzs]),
                         np.concatenate([peaks.intensities, query_peaks.intensities]),
                         np.concatenate([peaks.offsets[:-1], peaks.offsets[-1] + query_peaks.offsets]))
    return peaks


LEARN_FREE = {"GUESSES", "FORMULAS", "SPLITS", "ISOMERS", "EVIDENCE_PEAKS", "EVIDENCE_PPM", "EVIDENCE_FLOOR",
              "LINK_WEIGHT", "BOND_WEIGHT", "PRECURSOR_WEIGHT", "PROFILE_MARGIN"}  # constants only guesses reads


def _learned_key(data: ffm.TrainData, folds: tuple[int, ...], guessed_rows: np.ndarray) -> str:
    """What learn's rules depend on: its code and the formula modules', the constants they read, and the train
    data's sources, folds and molecules, the folds learned and the rows guessed."""
    digest = hashlib.sha256()
    for part in (Rules, Learned, learn, _peaks, halves, halves_of, blocks, holders, splits, _side, half_counts,
                 main._formula_mass, main._molecule_mass, main._dots, main._vectors):
        digest.update(inspect.getsource(part).encode())
    for module in (ffm, fs, fl, fsc):
        digest.update(Path(module.__file__).read_bytes())
        digest.update(repr(sorted((key, value) for key, value in vars(module).items() if key.isupper()
                                  and isinstance(value, (bool, int, float, str)))).encode())
    digest.update(repr(sorted((key, value) for key, value in globals().items() if key.isupper() and key[0] != "_"
                              and key not in LEARN_FREE and isinstance(value, (bool, int, float, str, dict)))).encode())
    digest.update(repr((main.BIN_WIDTH, main.ELECTRON_MASS, main.MONOISOTOPIC_MASSES, main.MZ_TOLERANCE_PCT,
                        main.N_BINS, main.N_FOLDS, main.SEED, rdBase.rdkitVersion, folds, len(data.train))).encode())
    for array in (data.sources, data.folds, data.molecule_codes, guessed_rows):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def ranked_formulas(learned: Learned, fold: int, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each molecule's fsc.FIRST_FORMULAS first formulas among the given rows of `fold`, grouped by source.

    Returns:
        Each molecule's source, its first formulas' atoms of each ffm.ELEMENTS, as its cut ranks them, and
        whether it has each.
    """
    rules = learned.rules[fold]
    molecules = fsc._molecules(learned.data, learned.libraries, learned.policies, learned.ions, rules.tolerances,
                               rows)
    out = fsc._score_all(molecules, fsc._selected(molecules, learned.peaks), learned.lists, rules.genuine_table,
                         rules.margins)
    return molecules.frame["source"].to_numpy(), out["top"].astype(np.int64), out["top_found"]


@lru_cache(maxsize=262_144)
def _made_of(smiles: str) -> tuple[tuple[tuple[str, str], ...], float]:
    """A molecule's splits, as splits gives them, by their head's and tail's SMILES, and its monoisotopic mass;
    no splits and NaN if RDKit cannot read it."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return (), float("nan")
    return tuple((head, tail) for _, head, tail in splits(smiles)), rdMolDescriptors.CalcExactMolWt(molecule)


def guesses(learned: Learned, fold: int, rows: np.ndarray, queries: sparse.csr_matrix, query_rows: dict,
            molecule_of_source: dict, row_vectors, extra: dict | None = None) -> dict:
    """Each molecule's GUESSES de novo guesses, best first, and their cosines to the molecule's spectra.

    A molecule's candidates are the pairs of its FORMULAS first formulas'
    SPLITS best splits, up to ISOMERS isomers of each half (candidates).
    Each is joined and its spectrum predicted from its halves' profiles
    (halfwise), or by cutting its bonds (predicted) when neither half has
    one; the GUESSES of highest cosine to the molecule's spectra are kept,
    earlier candidates first on a tie. Every profile's spectra are embedded
    at once, by `row_vectors`.

    Args:
        learned: learn's output, holding `fold`.
        fold: The fold of `rows`.
        rows: TrainData rows of the molecules' spectra.
        queries: main._vectors of the spectra main ranks the molecules by.
        query_rows: Each molecule's rows in `queries`, by molecule id.
        molecule_of_source: The molecule id of each source of `rows`.
        row_vectors: main._vectors of ascending train rows.
        extra: More candidates of each molecule id, as SMILES, the analogs main makes; each made after its de novo
            ones, its spectrum predicted the same way, from the profiles of its halves when library halves make it.

    Returns:
        Per molecule id with a candidate: its guesses' SMILES and cosines.
    """
    started = time.time()
    data, peaks, rules = learned.data, learned.peaks, learned.rules[fold]
    halves_ = rules.blocks.halves
    sources, formulas, found = ranked_formulas(learned, fold, rows)
    by_source = pd.Series(rows).groupby(data.sources[rows]).apply(np.asarray)
    positive = data.train["ionization_mode"].to_numpy().astype(str) == "positive"
    planned = []  # per molecule: its id, whether it is read in positive mode, and its candidates
    index = {half: i for i, half in enumerate(halves_.smiles)} if extra else {}
    extras = 0
    for source, ranked, has in zip(sources, formulas, found):
        tops = []
        for row in by_source[source]:
            place = np.searchsorted(peaks.rows, row)
            if positive[row] and place < len(peaks.rows) and peaks.rows[place] == row:
                mz, intensity = peaks.of(row)
                tops.append(mz[np.argsort(-intensity, kind="stable")[:EVIDENCE_PEAKS]])
        top = np.sort(np.concatenate(tops)) if tops else np.zeros(0)
        made = {}  # each candidate's SMILES once, in candidate order, with its halves and mass
        for formula in ranked[:FORMULAS][has[:FORMULAS]]:
            for head, tail, _, _ in candidates(rules.blocks, formula, top, SPLITS, ISOMERS):
                smiles = join(halves_.smiles[head], halves_.smiles[tail])
                if smiles is not None and smiles not in made:
                    made[smiles] = (head, tail, float(formula @ ffm.ELEMENT_MASSES))
        for smiles in (extra or {}).get(molecule_of_source[source], ()):
            cuts, mass = _made_of(smiles)
            if smiles in made or not np.isfinite(mass):
                continue
            head, tail = next(((index[h], index[t]) for h, t in cuts if h in index and t in index), (-1, -1))
            made[smiles] = (head, tail, mass)
            extras += 1
        if made:
            planned.append((molecule_of_source[source], bool(positive[by_source[source][0]]), made))
    halves_used = {half for _, _, made in planned for head, tail, _ in made.values() for half in (head, tail)
                   if half >= 0}
    library_rows = np.unique(np.concatenate(
        [rules.spectra_of[m] for half in halves_used for m in rules.holders.get(half, [])] + [np.zeros(0, np.int64)]))
    library = row_vectors(library_rows) if len(library_rows) else None
    heads = {head for _, _, made in planned for head, _, _ in made.values()}
    profiles = {}
    for half in halves_used:
        own = [rules.spectra_of[m] for m in rules.holders.get(half, [])]
        if own:  # the head's acylium or sulfonylium, the tail's protonated amine
            ion = halves_.masses[half] + (0 if half in heads else 2 * HYDROGEN) - ELECTRON
            profiles[half] = profile(library[np.searchsorted(library_rows, np.concatenate(own))], ion)
    novel, candidates_made = {}, 0
    for molecule_id, positive_mode, made in planned:
        smiles = list(made)
        made_vectors = []
        for candidate, (head, tail, mass) in zip(smiles, made.values()):
            parts = [profiles.get(head), profiles.get(tail)]
            made_vectors.append(halfwise(parts, mass, positive_mode) if any(part is not None for part in parts)
                                else vectors([predicted(candidate, positive_mode)]))
        guessed = sparse.vstack(made_vectors, format="csr")
        guessed.indices = guessed.indices.astype(np.int32)
        guessed.data = guessed.data.astype(np.float32)
        own = np.asarray(query_rows[molecule_id])
        cosines = main._dots(guessed, queries, np.repeat(np.arange(len(smiles)), len(own)),
                             np.tile(own, len(smiles))).reshape(len(smiles), len(own)).max(axis=1)
        best = np.argsort(-cosines, kind="stable")[:GUESSES]
        novel[molecule_id] = [(smiles[i], float(cosines[i])) for i in best]
        candidates_made += len(smiles)
    _log(f"Guessed {len(novel):,} of {len(sources):,} molecules de novo from {candidates_made:,} candidates "
         f"({extras:,} of them analogs) and "
         f"{len(profiles):,} half profiles ({int(found[:, 0].sum()):,} with a first formula) in "
         f"{time.time() - started:.0f} s")
    return novel
