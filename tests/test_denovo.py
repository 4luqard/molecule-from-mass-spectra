#!/usr/bin/env python3
"""The de novo guess's parts: halves, the pair picked for a formula and the predicted spectrum."""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import denovo
import formula_from_mass as ffm
import main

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


def test_skips_ring_amides():
    """A lactam's amide bond is in a ring, so nothing splits it"""
    assert denovo.splits("O=C1CCCCN1") == []


def _blocks():
    return denovo.blocks(denovo.halves_of(np.arange(len(LIBRARY)), LIBRARY), np.arange(len(LIBRARY)))


def test_picks_the_commonest_halves_without_peaks():
    """With no peaks, C8H15NO is acetyl, held by two library molecules, on cyclohexylamine, not propionyl on
    cyclopentylamine, each held by one"""
    blocks = _blocks()
    head, tail = denovo.pick(blocks, C8H15NO, np.zeros(0))
    assert _inchikey14(denovo.join(blocks.halves.smiles[head], blocks.halves.smiles[tail])) == \
        _inchikey14("CC(=O)NC1CCCCC1")


def test_picks_the_pair_whose_cleavage_ions_the_peaks_hold():
    """Peaks at propionyl's acylium and cyclopentylamine's protonated ion make C8H15NO N-cyclopentylpropanamide"""
    blocks = _blocks()
    peaks = np.array([57.03349, 86.09643])  # C3H5O+, C5H12N+
    head, tail = denovo.pick(blocks, C8H15NO, peaks)
    assert _inchikey14(denovo.join(blocks.halves.smiles[head], blocks.halves.smiles[tail])) == \
        _inchikey14("CCC(=O)NC1CCCC1")


def test_picks_nothing_no_pair_makes():
    """No two library halves make C2H6O"""
    assert denovo.pick(_blocks(), np.array([2, 6, 0, 1, 0, 0, 0, 0, 0, 0]), np.zeros(0)) is None


def test_reads_only_the_library_molecules_halves():
    """Without the molecules holding propionyl and cyclopentylamine, peaks at their ions cannot pick them"""
    halves = denovo.halves_of(np.arange(len(LIBRARY)), LIBRARY)
    blocks = denovo.blocks(halves, np.array([0, 1, 4]))
    head, tail = denovo.pick(blocks, C8H15NO, np.array([57.03349, 86.09643]))
    assert _inchikey14(denovo.join(halves.smiles[head], halves.smiles[tail])) == _inchikey14("CC(=O)NC1CCCCC1")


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
