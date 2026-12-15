#!/usr/bin/env python3
"""The de novo guess's parts: halves, the pair picked for a formula and the predicted spectrum."""
import inspect
import os
import sys
import types

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from casmi26 import denovo
from casmi26 import formula_from_mass as ffm
from casmi26 import pipeline as main

HYDROGEN, ELECTRON = main.MONOISOTOPIC_MASSES["H"], main.ELECTRON_MASS
LINKED = [  # an amide, a tertiary amide, a sulfonamide and a urea, cut at each of its bonds
    "CCc1noc(C)c1C(=O)N1CCN(c2nc(C)cc(OC)n2)CC1", "O=C(CCS(=O)(=O)c1cccc(Br)c1)NC1CCC1",
    "Cc1ccc(S(=O)(=O)NC2CC2)cc1", "Cc1cc(C)cc(CC(C)NC(=O)NC2CCC(=O)N(C)C2)c1",
]
LIBRARY = [  # acetyl twice, cyclohexylamine, propionyl and cyclopentylamine once each
    "CC(=O)NCc1ccccc1", "O=C(NC1CCCCC1)c1ccccc1", "CCC(=O)NCc1ccccc1", "O=C(NC1CCCC1)c1ccccc1",
    "CC(=O)NCCc1ccccc1",
]
C8H15NO = np.array([8, 15, 1, 1, 0, 0, 0, 0, 0, 0])


def _inchikey14(smiles):
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))[:14]


def _counts(smiles):
    formula = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smiles))
    return ffm._parse(pd.Index([formula]))[0][0]


def test_halves_join_back_into_their_molecule():
    """Each split's head and tail bond back into the molecule, and their atoms add up to its formula"""
    for smiles in LINKED:
        cuts = denovo.splits(smiles)
        assert cuts
        for _, head, tail in cuts:
            assert _inchikey14(denovo.join(head, tail)) == _inchikey14(smiles)
            assert (np.add(denovo.half_counts(head), denovo.half_counts(tail)) == _counts(smiles)).all()
    assert len(denovo.splits(LINKED[3])) == 2  # a urea cuts on either side of its carbonyl


def test_halves_are_cached_by_the_molecules_they_split(tmp_path, monkeypatch):
    """A second split of the same train molecules reads the first's from cache/halves/; other SMILES split anew"""
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    pd.DataFrame({"normalized_smiles": LINKED + LIBRARY}).to_parquet(data_dir / "train.parquet")
    data = types.SimpleNamespace(molecule_codes=np.arange(len(LINKED + LIBRARY)))
    messages = []
    monkeypatch.setattr(denovo, "_log", messages.append)
    first, again = denovo.halves(data, data_dir), denovo.halves(data, data_dir)
    assert ["read from" in message for message in messages] == [False, True]
    assert again.smiles.tolist() == first.smiles.tolist()
    np.testing.assert_array_equal(again.head, first.head)
    np.testing.assert_array_equal(again.counts, first.counts)
    pd.DataFrame({"normalized_smiles": LIBRARY + LINKED}).to_parquet(data_dir / "train.parquet")
    denovo.halves(data, data_dir)
    monkeypatch.setattr(denovo, "LINKS", {**denovo.LINKS, "ester": "[CX3;!R](=O)-!@[OX2]"})
    denovo.halves(data, data_dir)  # other bonds cut split anew
    assert ["read from" in message for message in messages[2:]] == [False, False]
    assert len(list((tmp_path / "cache/halves").glob("*.pickle"))) == 3


def test_halves_keep_their_cache_when_other_code_changes():
    """Splitting's key reads only the code that splits, so a change to how candidates are guessed keeps it"""
    key = denovo._halves_key(np.arange(2), LIBRARY[:2])
    assert "def guesses(" not in "".join(inspect.getsource(part) for part in (
        denovo.Halves, denovo._side, denovo.splits, denovo.half_counts, denovo.halves_of))
    assert key == denovo._halves_key(np.arange(2), LIBRARY[:2]) != denovo._halves_key(np.arange(2), LIBRARY[1:3])


def test_skips_ring_amides():
    """A lactam's amide bond is in a ring, so nothing splits it"""
    assert denovo.splits("O=C1CCCCN1") == []


def _blocks():
    return denovo.blocks(denovo.halves_of(np.arange(len(LIBRARY)), LIBRARY), np.arange(len(LIBRARY)))


def _first(blocks, formula, peaks):
    """The SMILES' InChIKey14 of the first candidate making `formula`, or None"""
    pairs = denovo.candidates(blocks, formula, peaks, partitions=1, isomers=1)
    return _inchikey14(denovo.join(blocks.halves.smiles[pairs[0][0]], blocks.halves.smiles[pairs[0][1]])) \
        if pairs else None


def test_takes_the_commonest_halves_first_without_peaks():
    """With no peaks, C8H15NO is first acetyl, held by two library molecules, on cyclohexylamine, not propionyl on
    cyclopentylamine, each held by one"""
    assert _first(_blocks(), C8H15NO, np.zeros(0)) == _inchikey14("CC(=O)NC1CCCCC1")


def test_takes_first_the_pair_whose_cleavage_ions_the_peaks_hold():
    """Peaks at propionyl's acylium and cyclopentylamine's protonated ion make C8H15NO N-cyclopentylpropanamide"""
    peaks = np.array([57.03349, 86.09643])  # C3H5O+, C5H12N+
    assert _first(_blocks(), C8H15NO, peaks) == _inchikey14("CCC(=O)NC1CCCC1")


def test_makes_nothing_no_pair_makes():
    """No two library halves make C2H6O"""
    assert _first(_blocks(), np.array([2, 6, 0, 1, 0, 0, 0, 0, 0, 0]), np.zeros(0)) is None


def test_reads_only_the_library_molecules_halves():
    """Without the molecules holding propionyl and cyclopentylamine, peaks at their ions cannot pick them"""
    blocks = denovo.blocks(denovo.halves_of(np.arange(len(LIBRARY)), LIBRARY), np.array([0, 1, 4]))
    assert _first(blocks, C8H15NO, np.array([57.03349, 86.09643])) == _inchikey14("CC(=O)NC1CCCCC1")


def test_lists_every_pair_of_the_best_splits():
    """C8H15NO splits as acetyl and cyclohexylamine or propionyl and cyclopentylamine; the split whose ions the peaks
    hold comes first, and each split lists its one head and tail"""
    blocks = _blocks()
    pairs = denovo.candidates(blocks, C8H15NO, np.array([57.03349, 86.09643]), partitions=5, isomers=3)
    made = [_inchikey14(denovo.join(blocks.halves.smiles[h], blocks.halves.smiles[t])) for h, t, _, _ in pairs]
    assert made == [_inchikey14("CCC(=O)NC1CCCC1"), _inchikey14("CC(=O)NC1CCCCC1")]
    assert [evidence for _, _, evidence, _ in pairs] == [2, 0]


def test_lists_isomeric_halves_commonest_first():
    """Two isomeric heads of one formula, methyl-benzoyl held twice and phenylacetyl once, both join the tail"""
    library = ["Cc1ccc(C(=O)NC2CC2)cc1", "Cc1ccc(C(=O)NCC)cc1", "O=C(Cc1ccccc1)NCCC"]
    blocks = denovo.blocks(denovo.halves_of(np.arange(3), library), np.arange(3))
    formula = _counts("Cc1ccc(C(=O)NC2CC2)cc1")  # C11H13NO
    pairs = denovo.candidates(blocks, formula, np.zeros(0), partitions=5, isomers=5)
    made = [_inchikey14(denovo.join(blocks.halves.smiles[h], blocks.halves.smiles[t])) for h, t, _, _ in pairs]
    assert made[:2] == [_inchikey14("Cc1ccc(C(=O)NC2CC2)cc1"), _inchikey14("O=C(Cc1ccccc1)NC1CC1")]


def test_predicts_the_cleavage_ions_of_an_amide():
    """N-cyclopentylacetamide's joining bond gives the acetyl acylium and protonated cyclopentylamine, the strongest
    predicted ions after [M+H]+; a negative ion weighs two protons less"""
    mzs, weights = denovo.predicted("CC(=O)NC1CCCC1", positive=True)
    link = mzs[weights == denovo.LINK_WEIGHT]
    assert np.isclose(link, 43.01784, atol=1e-4).any() and np.isclose(link, 86.09643, atol=1e-4).any()
    assert np.isclose(mzs[0], 128.10699, atol=1e-4) and weights[0] == denovo.PRECURSOR_WEIGHT
    assert (weights[1:] <= denovo.LINK_WEIGHT).all() and (weights == denovo.BOND_WEIGHT).any()
    negative, _ = denovo.predicted("CC(=O)NC1CCCC1", positive=False)
    np.testing.assert_allclose(negative, mzs - 2 * (HYDROGEN - ELECTRON))


def _embedded(*spectra):
    """main._vectors of spectra given as {m/z: intensity}"""
    return main._vectors(pa.table({"ms2_mzs": [list(s) for s in spectra],
                                   "ms2_normalized_intensities": [list(s.values()) for s in spectra]}))


def test_profiles_a_half_by_its_holders_spectra_below_its_ion():
    """A half's profile is the mean of its holders' spectra, without what lies past its ion and PROFILE_MARGIN"""
    spectra = _embedded({57.03: 1.0, 86.10: 0.5, 150.0: 0.8}, {57.03: 0.5, 120.0: 1.0})
    found = denovo.profile(spectra, ion=86.0)
    expected = np.asarray(spectra.mean(axis=0)).ravel()
    expected[int((86.0 + denovo.PROFILE_MARGIN) / main.BIN_WIDTH) + 1:] = 0
    np.testing.assert_allclose(found.toarray().ravel(), expected, rtol=1e-6)
    assert found.indices.max() * main.BIN_WIDTH <= 86.0 + denovo.PROFILE_MARGIN


def test_predicts_a_molecule_from_its_halves_profiles_and_its_ion():
    """Two profiles and the [M+H]+ ion at half the strongest bin make one unit vector; a half without a profile
    adds nothing"""
    head = denovo.profile(_embedded({57.03: 1.0}), ion=57.03)
    tail = denovo.profile(_embedded({86.10: 1.0, 69.07: 0.25}), ion=86.10)
    mass = main._formula_mass("C8H15NO")
    found = denovo.halfwise([head, None, tail], mass, positive=True).toarray().ravel()
    expected = (head + tail).toarray().ravel()
    expected[int((mass + HYDROGEN - ELECTRON) / main.BIN_WIDTH)] += denovo.PRECURSOR_WEIGHT * expected.max()
    np.testing.assert_allclose(found, expected / np.linalg.norm(expected), rtol=1e-6)


def test_holds_each_half_by_library_molecules_with_spectra():
    """A half's holders are the library molecules holding it that have spectra, at most PROFILE_MOLECULES"""
    halves = denovo.halves_of(np.arange(len(LIBRARY)), LIBRARY)
    spectra_of = pd.Series({0: np.array([10]), 1: np.array([11]), 4: np.array([14, 15])})
    holders = denovo.holders(halves, spectra_of)
    acetyl = int(np.flatnonzero(halves.smiles == "C[C:1]=O")[0])
    assert sorted(holders[acetyl].tolist()) == [0, 4]
    assert all(set(m.tolist()) <= {0, 1, 4} and len(m) <= denovo.PROFILE_MOLECULES for m in holders.values())


def test_predicted_spectra_embed_as_main_embeds_spectra():
    """A predicted spectrum's vector is main._vectors' of the same peaks"""
    spectra = [denovo.predicted(smiles, positive=True) for smiles in LIBRARY[:3]]
    expected = main._vectors(pa.table({"ms2_mzs": [mz.tolist() for mz, _ in spectra],
                                       "ms2_normalized_intensities": [w.tolist() for _, w in spectra]}))
    found = denovo.vectors(spectra)
    np.testing.assert_array_equal(found.indptr, expected.indptr)
    np.testing.assert_array_equal(found.indices, expected.indices)
    np.testing.assert_allclose(found.data, expected.data, rtol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
