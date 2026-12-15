#!/usr/bin/env python3
import pytest
import pandas as pd
import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from casmi26.pipeline import CATEGORICAL_COLUMNS, MZ_TOLERANCE_PCT, _matchers, _shortlist

GLUCOSE = ("OCC1OC(O)C(O)C(O)C1O", "WQZGKKKJIJFFOK", "C6H12O6")
FRUCTOSE = ("O=C(CO)C(O)C(O)C(O)CO", "BJHIKXHVCXFQLS", "C6H12O6")
INOSITOL = ("OC1C(O)C(O)C(O)C(O)C1O", "CDAISMWEOUEBRE", "C6H12O6")
GLUCONOLACTONE = ("O=C1OC(CO)C(O)C(O)C1O", "PHOQVHQSTUBQQK", "C6H10O6")
DEPSIPEPTIDE = (
    "CC(C)C1OC(=O)C(Cc2ccc(O)cc2)N(C)C(=O)C(C(C)C)OC(=O)C(Cc2ccccc2)N(C)C(=O)"
    "C(C(C)C)OC(=O)C(Cc2ccccc2)N(C)C1=O",
    "KDXYYRZHRDVSQM",
    "C45H57N3O10",
)
FLAVONOIDS = [  # 30 C15H10O5 train molecules seen as [M+H]+ at m/z 271.06
    ("O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12", "FXNFHKRTJBSTCS", "C15H10O5"),
    ("O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12", "KZNIFHPLKGYRTM", "C15H10O5"),
    ("Cc1cc(O)c2c(c1)C(=O)c1cc(O)cc(O)c1C2=O", "RHMXXJGYXNZAPX", "C15H10O5"),
    ("O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12", "TZBJGXHYKVUXJN", "C15H10O5"),
    ("O=c1c(-c2ccc(O)cc2)coc2c(O)c(O)ccc12", "BMZFZTMWBCFKSS", "C15H10O5"),
    ("O=c1c(Oc2ccccc2)coc2cc(O)cc(O)c12", "BTXMPQREBZRAKM", "C15H10O5"),
    ("O=c1cc(-c2ccc(O)c(O)c2)oc2ccc(O)cc12", "BYVNWEGWXASECK", "C15H10O5"),
    ("O=c1c(-c2ccc(O)c(O)c2)coc2cc(O)ccc12", "DDKGKOOLFLYZDL", "C15H10O5"),
    ("[O-]c1cc(-c2ccc3c(O)cc(O)cc3[o+]2)ccc1O", "GDNIGMNXEKGFIP", "C15H10O5"),
    ("O=c1c(-c2ccc(O)cc2)coc2cc(O)c(O)cc12", "GYLUFQJZYAJQDI", "C15H10O5"),
    ("O=c1cc(-c2ccc(O)cc2)oc2c(O)c(O)ccc12", "HJCIUNMVLYBADX", "C15H10O5"),
    ("O=c1cc(-c2ccccc2O)oc2c(O)c(O)ccc12", "JHGZYXRWZXMYBZ", "C15H10O5"),
    ("O=c1c(O)c(-c2ccc(O)c(O)c2)oc2ccccc12", "KPGMHZQXQVDYNT", "C15H10O5"),
    ("O=c1cc(-c2ccc(O)c(O)c2)oc2cccc(O)c12", "KXPQYWKYYDYOCQ", "C15H10O5"),
    ("O=c1c(O)c(-c2cccc(O)c2)oc2ccc(O)cc12", "LRMWPUURCIXKOC", "C15H10O5"),
    ("O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)ccc12", "OBWHQJYOOCRPST", "C15H10O5"),
    ("O=c1cc(-c2ccccc2O)oc2cc(O)cc(O)c12", "OFYPDAKTVZXXPC", "C15H10O5"),
    ("O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)ccc12", "PVFGJHYLIHMCQD", "C15H10O5"),
    ("O=c1c(O)c(-c2ccc(O)cc2)oc2ccc(O)cc12", "QUPHEKFURGDWME", "C15H10O5"),
    ("O=C1C(=Cc2ccc(O)c(O)c2)Oc2cc(O)ccc21", "RGNXWPVNPFAADO", "C15H10O5"),
    ("O=c1c(O)c(-c2ccccc2)oc2cc(O)cc(O)c12", "VCCRNZQBSJXYJD", "C15H10O5"),
    ("O=c1cc(-c2cccc(O)c2O)oc2ccc(O)cc12", "WAOMPPQDRVQLSX", "C15H10O5"),
    ("O=c1oc(-c2ccc(O)c(O)c2)cc2cccc(O)c12", "WHZXJVJVGGWZQI", "C15H10O5"),
    ("O=C1c2cccc(O)c2C(=O)c2c(O)cc(CO)cc21", "YDQWDHRMZQUTBA", "C15H10O5"),
    ("O=c1cc(-c2cccc(O)c2)oc2cc(O)c(O)cc12", "YLQLFNHURAYJDR", "C15H10O5"),
    ("O=c1cc(-c2ccccc2)oc2c(O)c(O)cc(O)c12", "ZFKKRRMUPBBYRS", "C15H10O5"),
    ("O=c1cc(-c2cccc(O)c2)oc2c(O)c(O)ccc12", "ZJZSQGDOCUHCCW", "C15H10O5"),
    ("Cc1cc(O)c2c(=O)c3c(O)cccc3c(=O)oc2c1", "GXBVJTTXZBEHQB", "C15H10O5"),
    ("O=c1cc(-c2ccc(O)c(O)c2O)oc2ccccc12", "JJAXTFSPCLZPIW", "C15H10O5"),
    ("O=C(O)COc1ccc2c(=O)c3ccccc3oc2c1", "VMCWSBGOSTUMTF", "C15H10O5"),
]
GLUCOSE_IONS = {  # m/z of glucose ions of the common adducts other than [M+H]+
    "[M-H]-": 179.0561,
    "[M+Na]+": 203.0526,
    "[2M+Na]+": 383.1160,
    "[M+CH2O2-H]-": 225.0616,
    "[M+NH4]+": 198.0972,
    "[M+Cl]-": 215.0328,
    "[M-H2O+H]+": 163.0601,
    "[M+2H]2+": 91.0390,
}


def _train(rows):
    """Train spectra, typed as main reads them, from
    ((normalized_smiles, inchikey14, molecular_formula), adduct, precursor_mz) rows"""
    return pd.DataFrame(
        [(*molecule, adduct, mz) for molecule, adduct, mz in rows],
        columns=["normalized_smiles", "inchikey14", "molecular_formula", "adduct", "precursor_mz"],
    ).astype(dict.fromkeys(CATEGORICAL_COLUMNS, "category"))


def _spectra(*rows):
    """Test spectra of one molecule from (adduct, precursor_mz) rows"""
    return pd.DataFrame(rows, columns=["adduct", "precursor_mz"])


def _shifted(mz, tolerances):
    """mz moved by the given number of m/z tolerances"""
    return mz * (1 + tolerances * MZ_TOLERANCE_PCT / 100)


def _shortlisted(train, spectra):
    """SMILES of the train spectra shortlisted, as they are, for the spectra exactly as main shortlists them"""
    return train["normalized_smiles"].iloc[_shortlist(_matchers(train)[None], spectra)].tolist()


def test_same_adduct_within_tolerance():
    """Glucose [M+H]+ measured half a tolerance away is shortlisted"""
    train = _train([(GLUCOSE, "[M+H]+", _shifted(181.0707, 0.5))])
    assert _shortlisted(train, _spectra(("[M+H]+", 181.0707))) == [GLUCOSE[0]]


def test_outside_tolerance():
    """Glucose [M+H]+ measured two tolerances away is not shortlisted"""
    train = _train([(GLUCOSE, "[M+H]+", 181.0707)])
    assert _shortlisted(train, _spectra(("[M+H]+", _shifted(181.0707, 2)))) == []


def test_other_adduct_at_the_same_mz():
    """Gluconolactone [M+H]+ within tolerance of an [M-H]- spectrum is skipped"""
    train = _train([(GLUCONOLACTONE, "[M+H]+", 179.0550), (INOSITOL, "[M-H]-", 179.0560)])
    assert _shortlisted(train, _spectra(("[M-H]-", 179.0560))) == [INOSITOL[0]]


def test_tolerance_is_a_percentage_of_the_mz():
    """The same Da offset is within tolerance at m/z 800 but not at m/z 181"""
    offset = 800.4130 * MZ_TOLERANCE_PCT / 100 / 2
    train = _train([(GLUCOSE, "[M+H]+", 181.0707), (DEPSIPEPTIDE, "[M+H]+", 800.4130)])
    assert _shortlisted(train, _spectra(("[M+H]+", 800.4130 + offset))) == [DEPSIPEPTIDE[0]]
    assert _shortlisted(train, _spectra(("[M+H]+", 181.0707 + offset))) == []


def test_keeps_train_order():
    """Matches come in train order, not ranked by their m/z error"""
    train = _train([(FRUCTOSE, "[M+H]+", _shifted(181.0707, 0.9)), (GLUCOSE, "[M+H]+", 181.0707)])
    assert _shortlisted(train, _spectra(("[M+H]+", 181.0707))) == [FRUCTOSE[0], GLUCOSE[0]]


def test_finds_every_match():
    """All 30 flavonoid isomers at the same m/z are shortlisted, not just 25"""
    train = _train([(flavonoid, "[M+H]+", 271.0601) for flavonoid in FLAVONOIDS])
    assert _shortlisted(train, _spectra(("[M+H]+", 271.0601))) == [smiles for smiles, _, _ in FLAVONOIDS]


def test_matches_any_spectrum_of_the_molecule():
    """A molecule measured as [M-H]- and [M+H]+ gets the matches of both, in train order"""
    train = _train([
        (INOSITOL, "[M+H]+", 181.0707), (FRUCTOSE, "[M-H]-", 179.0560), (GLUCONOLACTONE, "[M+Na]+", 201.0370)
    ])
    spectra = _spectra(("[M-H]-", 179.0560), ("[M+H]+", 181.0707))
    assert _shortlisted(train, spectra) == [INOSITOL[0], FRUCTOSE[0]]


def test_same_molecule_mass_under_another_adduct():
    """Glucose seen as [M+H]+ in train is shortlisted for glucose spectra of each other common adduct"""
    train = _train([(GLUCOSE, "[M+H]+", 181.0707)])
    shortlisted = {adduct: _shortlisted(train, _spectra((adduct, mz))) for adduct, mz in GLUCOSE_IONS.items()}
    assert shortlisted == dict.fromkeys(GLUCOSE_IONS, [GLUCOSE[0]])


def test_mass_of_the_molecule_not_of_its_train_spectrum():
    """Glucose whose train spectrum was measured two tolerances off is still shortlisted by its formula's mass"""
    train = _train([(GLUCOSE, "[M+H]+", _shifted(181.0707, 2))])
    assert _shortlisted(train, _spectra(("[M+H]+", 181.0707))) == [GLUCOSE[0]]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
