#!/usr/bin/env python3
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from casmi26.pipeline import SUBSTITUENTS, _analogs, _formula_mass, _substituent_mass

BENZENE = "c1ccccc1"
PHENOL = "Oc1ccccc1"
ANISOLE = "COc1ccccc1"
CRESOLS = ["Cc1ccccc1O", "Cc1cccc(O)c1", "Cc1ccc(O)cc1"]  # o-, m- and p-cresol
METHYLANISOLE = "COc1ccc(C)cc1"  # 4-methylanisole
ACETOPHENONE = "CC(=O)c1ccccc1"
INDOLE = "c1ccc2[nH]ccc2c1"
METHYLINDOLE = "Cn1ccc2ccccc21"  # N-methylindole


def _canonical(*smiles):
    """RDKit's canonical form of each SMILES, as main writes analogs"""
    return [Chem.CanonSmiles(molecule) for molecule in smiles]


def _analog_smiles(smiles, modification):
    """SMILES of the molecule's analogs exactly as main makes them"""
    return [analog for analog, _ in _analogs(smiles, modification)]


def _mass(smiles):
    """Monoisotopic mass of a molecule's formula"""
    return _formula_mass(rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smiles)))


def test_gains_a_group_at_every_atom_holding_a_hydrogen():
    """Phenol gains a methyl on its oxygen or on each ring carbon: anisole and the three cresols"""
    assert sorted(_analog_smiles(PHENOL, ("methyl", 1))) == sorted(_canonical(ANISOLE, *CRESOLS))


def test_gives_each_analog_once_with_its_inchikey14():
    """Benzene's six equivalent carbons give phenol once, with phenol's InChIKey14"""
    assert list(_analogs(BENZENE, ("hydroxy", 1))) == [(Chem.CanonSmiles(PHENOL), "ISWSIDIOOBJBQZ")]


def test_loses_a_group_wherever_it_hangs():
    """4-Methylanisole loses either of its methyls, giving p-cresol or anisole"""
    assert sorted(_analog_smiles(METHYLANISOLE, ("methyl", -1))) == sorted(_canonical(CRESOLS[2], ANISOLE))


def test_loses_only_a_whole_hanging_group():
    """Acetophenone's carbonyl oxygen is no hydroxy, so acetophenone loses none"""
    assert _analog_smiles(ACETOPHENONE, ("hydroxy", -1)) == []


def test_ring_nitrogen_gains_and_loses_a_group():
    """Indole's ring N-H is methylated like its C-Hs, and N-methylindole loses its methyl back to indole"""
    assert Chem.CanonSmiles(METHYLINDOLE) in _analog_smiles(INDOLE, ("methyl", 1))
    assert _analog_smiles(METHYLINDOLE, ("methyl", -1)) == _canonical(INDOLE)


def test_analogs_weigh_their_parent_and_their_substituent():
    """Benzene gaining each substituent weighs benzene plus that substituent's mass"""
    gains = {name: _mass(_analog_smiles(BENZENE, (name, 1))[0]) - _mass(BENZENE) for name in SUBSTITUENTS}
    assert gains == pytest.approx({name: _substituent_mass(smiles) for name, smiles in SUBSTITUENTS.items()})


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
