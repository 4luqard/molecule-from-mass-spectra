"""One de novo guess per molecule from its first formula, ranked by the cosine of one predicted spectrum.

A walking skeleton of guessing the molecules a library does not hold:
1. formula: formula_lists lists a molecule's candidate formulas and
   formula_scoring cuts them by its spectra; the first, the kept formula
   closest to its measured mass, is taken;
2. SMILES: one molecule of that formula, two halves of library molecules
   joined at an acyclic amide or sulfonamide bond. Of the pairs whose
   formulas add up to it, the one whose two cleavage ions (the head's
   acylium or sulfonylium, the tail's protonated amine) are most often among
   the molecule's most intense peaks is taken, then the one whose halves
   the most library molecules hold;
3. spectrum: one spectrum predicted for it, the ions of cutting each
   acyclic single bond, the joining bond's the strongest;
4. ranking: its cosine to the molecule's spectra, the measure main.py
   ranks the library's molecules by.

Each CV fold reads its formula rules and halves from the other folds, as
main.py's library is: the formula lists' rules from their spectra, the
fragment tolerances, genuineness and keep margins from their calibration
molecules (formula_scoring's), the halves from their molecules. The holdout
is guessed from all folds and test from all of train.
"""
import time
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy import sparse

import formula_from_mass as ffm
import formula_from_spectrum as fs
import formula_lists as fl
import formula_scoring as fsc
import main

RDLogger.DisableLog("rdApp.*")
LINKS = {"amide": "[CX3;!R](=O)-!@[NX3]", "sulfonamide": "[SX4;!R](=O)(=O)-!@[NX3]"}  # cut bond: first to last atom
EVIDENCE_PEAKS = 10  # most intense peaks of each positive-mode spectrum cleavage ions are looked for among
EVIDENCE_PPM = 15.0  # ppm a cleavage ion may lie from a peak
EVIDENCE_FLOOR = 0.002  # Da it may always lie from one
LINK_WEIGHT = 1.0  # intensity of the joining bond's predicted ions
BOND_WEIGHT = 0.25  # of other acyclic single bonds' ions
PRECURSOR_WEIGHT = 0.5  # of the precursor ion
SPLIT_CHUNK = 2_000  # molecules per task of the process pool that splits them
HYDROGEN = main.MONOISOTOPIC_MASSES["H"]
ELECTRON = main.ELECTRON_MASS
KEY_LIMITS = (1 << ffm.KEY_BITS) - 1  # most atoms of each element a formula key holds
_PATTERNS = {kind: Chem.MolFromSmarts(smarts) for kind, smarts in LINKS.items()}


def _log(message: str) -> None:
    ffm._log(message)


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


def halves(data: ffm.TrainData, data_dir: Path) -> Halves:
    """halves_of every train molecule, each from its first train row's SMILES."""
    started = time.time()
    first = pd.Series(np.arange(len(data.molecule_codes))).groupby(data.molecule_codes).first()
    first = first[first.index >= 0]
    smiles = pd.read_parquet(data_dir / "train.parquet", columns=["normalized_smiles"])["normalized_smiles"]
    out = halves_of(first.index.to_numpy(), smiles.to_numpy()[first.to_numpy()].tolist())
    _log(f"Split {len(first):,} train molecules into {len(out.head):,} pairs of {len(out.smiles):,} halves "
         f"in {time.time() - started:.0f} s")
    return out


@dataclass(frozen=True)
class Blocks:
    """A library's halves: per LINKS kind and side, each formula key's commonest half and how many library
    molecules hold that half, the keys ascending."""

    halves: Halves
    sides: tuple  # per kind: (head keys, head half, its molecules, tail keys, tail half, its molecules)


def blocks(halves: Halves, library_molecules: np.ndarray) -> Blocks:
    """The Blocks of the library holding `library_molecules` (InChIKey14 codes)."""
    mine = np.isin(halves.molecule, library_molecules)
    sides = []
    for k in range(len(LINKS)):
        kind = mine & (halves.kind == k)
        side = []
        for column in (halves.head, halves.tail):
            held = pd.DataFrame({"half": column[kind], "molecule": halves.molecule[kind]}).drop_duplicates()
            molecules = held.groupby("half").size()
            frame = pd.DataFrame({"half": molecules.index.to_numpy(), "n": molecules.to_numpy()})
            frame["key"] = halves.keys[frame["half"].to_numpy()]
            top = frame.sort_values(["key", "n", "half"], ascending=[True, False, True]).drop_duplicates("key")
            side += [top["key"].to_numpy(), top["half"].to_numpy(), top["n"].to_numpy()]
        sides.append(tuple(side))
    return Blocks(halves, tuple(sides))


def _held(ions: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    """Whether each ion lies within EVIDENCE_PPM, or EVIDENCE_FLOOR, of one of the ascending `peaks`."""
    if not len(peaks):
        return np.zeros(len(ions), bool)
    place = np.searchsorted(peaks, ions)
    nearest = np.minimum(np.abs(peaks[np.minimum(place, len(peaks) - 1)] - ions),
                         np.abs(peaks[np.maximum(place - 1, 0)] - ions))
    return nearest <= np.maximum(ions * EVIDENCE_PPM * 1e-6, EVIDENCE_FLOOR)


def pick(blocks: Blocks, formula: np.ndarray, peaks: np.ndarray) -> tuple[int, int] | None:
    """The head and tail, indices into blocks.halves.smiles, of the pair making `formula` whose cleavage ions
    `peaks` (ascending m/z of positive-mode peaks) hold most, then whose halves most library molecules hold.

    None when no head and tail of one kind add up to the formula.
    """
    halves, key, best = blocks.halves, int(np.asarray(formula) @ ffm.KEY_WEIGHTS), None
    for head_keys, head_half, head_n, tail_keys, tail_half, tail_n in blocks.sides:
        if not len(head_keys) or not len(tail_keys):
            continue
        fits = np.flatnonzero((halves.counts[head_half] <= formula).all(axis=1))  # no element borrows a bit
        wanted = key - head_keys[fits]
        place = np.minimum(np.searchsorted(tail_keys, wanted), len(tail_keys) - 1)
        found = tail_keys[place] == wanted
        heads, tails = fits[found], place[found]
        if not len(heads):
            continue
        evidence = (_held(halves.masses[head_half[heads]] - ELECTRON, peaks).astype(int)
                    + _held(halves.masses[tail_half[tails]] + 2 * HYDROGEN - ELECTRON, peaks))
        prior = np.log(head_n[heads]) + np.log(tail_n[tails])
        i = np.lexsort((-prior, -evidence))[0]
        if best is None or (evidence[i], prior[i]) > best[:2]:
            best = (evidence[i], prior[i], int(head_half[heads[i]]), int(tail_half[tails[i]]))
    return None if best is None else best[2:]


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


# ---- Formulas ----

@dataclass(frozen=True)
class Rules:
    """What guessing one fold's molecules reads from train: formula lists, their cut's calibration, and blocks."""

    tolerances: dict
    genuine_table: np.ndarray
    margins: np.ndarray
    blocks: Blocks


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
    peaks = fsc._read_peaks(data_dir, np.union1d(calibration_rows, guessed_rows), data.mz)
    if query_peaks is not None:
        peaks = fs.Peaks(np.concatenate([peaks.rows, query_peaks.rows]),
                         np.concatenate([peaks.mzs, query_peaks.mzs]),
                         np.concatenate([peaks.intensities, query_peaks.intensities]),
                         np.concatenate([peaks.offsets[:-1], peaks.offsets[-1] + query_peaks.offsets]))
    adduct_codes = data.train["adduct"].cat.codes.to_numpy()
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
        rules[fold] = Rules(tolerances, genuine_table, fsc._margins(calibrated["gap"]),
                            blocks(halves_, library_molecules[library_molecules >= 0]))
    _log(f"Learned the de novo rules of folds {list(folds)} in {time.time() - started:.0f} s")
    return Learned(data, libraries, policies, lists, ions, peaks, rules)


def first_formulas(learned: Learned, fold: int, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each molecule's first formula among the given rows of `fold`, grouped by source.

    Returns:
        Each molecule's source, its first formula's atoms of each ffm.ELEMENTS, and whether it has one.
    """
    rules = learned.rules[fold]
    molecules = fsc._molecules(learned.data, learned.libraries, learned.policies, learned.ions, rules.tolerances,
                               rows)
    out = fsc._score_all(molecules, fsc._selected(molecules, learned.peaks), learned.lists, rules.genuine_table,
                         rules.margins)
    return molecules.frame["source"].to_numpy(), out["top"].astype(np.int64), out["top_found"]


def guesses(learned: Learned, fold: int, rows: np.ndarray, queries: sparse.csr_matrix, query_rows: dict,
            molecule_of_source: dict) -> dict:
    """Each molecule's de novo guess and its cosine to the molecule's spectra.

    Args:
        learned: learn's output, holding `fold`.
        fold: The fold of `rows`.
        rows: TrainData rows of the molecules' spectra.
        queries: main._vectors of the spectra main ranks the molecules by.
        query_rows: Each molecule's rows in `queries`, by molecule id.
        molecule_of_source: The molecule id of each source of `rows`.

    Returns:
        Per molecule id with a guess: its SMILES and cosine.
    """
    started = time.time()
    data, peaks, blocks_ = learned.data, learned.peaks, learned.rules[fold].blocks
    sources, formulas, found = first_formulas(learned, fold, rows)
    by_source = pd.Series(rows).groupby(data.sources[rows]).apply(np.asarray)
    positive = data.train["ionization_mode"].to_numpy().astype(str) == "positive"
    made, predicted_spectra, ids = [], [], []
    for source, formula, has in zip(sources, formulas, found):
        if not has:
            continue
        tops = []
        for row in by_source[source]:
            place = np.searchsorted(peaks.rows, row)
            if positive[row] and place < len(peaks.rows) and peaks.rows[place] == row:
                mz, intensity = peaks.of(row)
                tops.append(mz[np.argsort(-intensity, kind="stable")[:EVIDENCE_PEAKS]])
        pair = pick(blocks_, formula, np.sort(np.concatenate(tops)) if tops else np.zeros(0))
        smiles = None if pair is None else join(blocks_.halves.smiles[pair[0]], blocks_.halves.smiles[pair[1]])
        if smiles is None:
            continue
        made.append(smiles)
        predicted_spectra.append(predicted(smiles, bool(positive[by_source[source][0]])))
        ids.append(molecule_of_source[source])
    novel = {}
    if made:
        guessed = vectors(predicted_spectra)
        for i, (molecule_id, smiles) in enumerate(zip(ids, made)):
            own = query_rows[molecule_id]
            cosine = main._dots(guessed, queries, np.full(len(own), i), np.asarray(own)).max()
            novel[molecule_id] = (smiles, float(cosine))
    _log(f"Guessed {len(novel):,} of {len(sources):,} molecules de novo ({int(found.sum()):,} with a first formula) "
         f"in {time.time() - started:.0f} s")
    return novel
