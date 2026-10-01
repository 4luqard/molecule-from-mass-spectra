#!/usr/bin/env python3
import pytest
import pandas as pd
import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from main import CATEGORICAL_COLUMNS, MZ_TOLERANCE_PCT, _mz_index, _shortlist

GLUCOSE = ("OCC1OC(O)C(O)C(O)C1O", "WQZGKKKJIJFFOK")
FRUCTOSE = ("O=C(CO)C(O)C(O)C(O)CO", "BJHIKXHVCXFQLS")
INOSITOL = ("OC1C(O)C(O)C(O)C(O)C1O", "CDAISMWEOUEBRE")
GLUCONOLACTONE = ("O=C1OC(CO)C(O)C(O)C1O", "PHOQVHQSTUBQQK")
DEPSIPEPTIDE = (
    "CC(C)C1OC(=O)C(Cc2ccc(O)cc2)N(C)C(=O)C(C(C)C)OC(=O)C(Cc2ccccc2)N(C)C(=O)"
    "C(C(C)C)OC(=O)C(Cc2ccccc2)N(C)C1=O",
    "KDXYYRZHRDVSQM",
)
FLAVONOIDS = [  # 30 C15H10O5 train molecules seen as [M+H]+ at m/z 271.06
    ("O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12", "FXNFHKRTJBSTCS"),
    ("O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12", "KZNIFHPLKGYRTM"),
    ("Cc1cc(O)c2c(c1)C(=O)c1cc(O)cc(O)c1C2=O", "RHMXXJGYXNZAPX"),
    ("O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12", "TZBJGXHYKVUXJN"),
    ("O=c1c(-c2ccc(O)cc2)coc2c(O)c(O)ccc12", "BMZFZTMWBCFKSS"),
    ("O=c1c(Oc2ccccc2)coc2cc(O)cc(O)c12", "BTXMPQREBZRAKM"),
    ("O=c1cc(-c2ccc(O)c(O)c2)oc2ccc(O)cc12", "BYVNWEGWXASECK"),
    ("O=c1c(-c2ccc(O)c(O)c2)coc2cc(O)ccc12", "DDKGKOOLFLYZDL"),
    ("[O-]c1cc(-c2ccc3c(O)cc(O)cc3[o+]2)ccc1O", "GDNIGMNXEKGFIP"),
    ("O=c1c(-c2ccc(O)cc2)coc2cc(O)c(O)cc12", "GYLUFQJZYAJQDI"),
    ("O=c1cc(-c2ccc(O)cc2)oc2c(O)c(O)ccc12", "HJCIUNMVLYBADX"),
    ("O=c1cc(-c2ccccc2O)oc2c(O)c(O)ccc12", "JHGZYXRWZXMYBZ"),
    ("O=c1c(O)c(-c2ccc(O)c(O)c2)oc2ccccc12", "KPGMHZQXQVDYNT"),
    ("O=c1cc(-c2ccc(O)c(O)c2)oc2cccc(O)c12", "KXPQYWKYYDYOCQ"),
    ("O=c1c(O)c(-c2cccc(O)c2)oc2ccc(O)cc12", "LRMWPUURCIXKOC"),
    ("O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)ccc12", "OBWHQJYOOCRPST"),
    ("O=c1cc(-c2ccccc2O)oc2cc(O)cc(O)c12", "OFYPDAKTVZXXPC"),
    ("O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)ccc12", "PVFGJHYLIHMCQD"),
    ("O=c1c(O)c(-c2ccc(O)cc2)oc2ccc(O)cc12", "QUPHEKFURGDWME"),
    ("O=C1C(=Cc2ccc(O)c(O)c2)Oc2cc(O)ccc21", "RGNXWPVNPFAADO"),
    ("O=c1c(O)c(-c2ccccc2)oc2cc(O)cc(O)c12", "VCCRNZQBSJXYJD"),
    ("O=c1cc(-c2cccc(O)c2O)oc2ccc(O)cc12", "WAOMPPQDRVQLSX"),
    ("O=c1oc(-c2ccc(O)c(O)c2)cc2cccc(O)c12", "WHZXJVJVGGWZQI"),
    ("O=C1c2cccc(O)c2C(=O)c2c(O)cc(CO)cc21", "YDQWDHRMZQUTBA"),
    ("O=c1cc(-c2cccc(O)c2)oc2cc(O)c(O)cc12", "YLQLFNHURAYJDR"),
    ("O=c1cc(-c2ccccc2)oc2c(O)c(O)cc(O)c12", "ZFKKRRMUPBBYRS"),
    ("O=c1cc(-c2cccc(O)c2)oc2c(O)c(O)ccc12", "ZJZSQGDOCUHCCW"),
    ("Cc1cc(O)c2c(=O)c3c(O)cccc3c(=O)oc2c1", "GXBVJTTXZBEHQB"),
    ("O=c1cc(-c2ccc(O)c(O)c2O)oc2ccccc12", "JJAXTFSPCLZPIW"),
    ("O=C(O)COc1ccc2c(=O)c3ccccc3oc2c1", "VMCWSBGOSTUMTF"),
]


def _train(rows):
    """Train spectra from ((normalized_smiles, inchikey14), adduct, precursor_mz) rows, typed as main reads them"""
    return pd.DataFrame(
        [(*molecule, adduct, mz) for molecule, adduct, mz in rows],
        columns=["normalized_smiles", "inchikey14", "adduct", "precursor_mz"],
    ).astype(dict.fromkeys(CATEGORICAL_COLUMNS, "category"))


def _spectra(*rows):
    """Test spectra of one molecule from (adduct, precursor_mz) rows"""
    return pd.DataFrame(rows, columns=["adduct", "precursor_mz"])


def _shifted(mz, tolerances):
    """mz moved by the given number of m/z tolerances"""
    return mz * (1 + tolerances * MZ_TOLERANCE_PCT / 100)


def _guesses(train, spectra):
    """Shortlist the spectra against train exactly as main does"""
    return _shortlist(train, _mz_index(train), spectra)


def test_same_adduct_within_tolerance():
    """Glucose [M+H]+ measured half a tolerance away is shortlisted"""
    train = _train([(GLUCOSE, "[M+H]+", _shifted(181.0707, 0.5))])
    assert _guesses(train, _spectra(("[M+H]+", 181.0707))) == [GLUCOSE[0]]


def test_outside_tolerance():
    """Glucose [M+H]+ measured two tolerances away is not shortlisted"""
    train = _train([(GLUCOSE, "[M+H]+", _shifted(181.0707, 2))])
    assert _guesses(train, _spectra(("[M+H]+", 181.0707))) == []


def test_other_adduct_at_the_same_mz():
    """Gluconolactone [M+H]+ within tolerance of an [M-H]- spectrum is skipped"""
    train = _train([(GLUCONOLACTONE, "[M+H]+", 179.0550), (INOSITOL, "[M-H]-", 179.0560)])
    assert _guesses(train, _spectra(("[M-H]-", 179.0560))) == [INOSITOL[0]]


def test_tolerance_is_a_percentage_of_the_mz():
    """The same Da offset is within tolerance at m/z 800 but not at m/z 181"""
    offset = 800.4130 * MZ_TOLERANCE_PCT / 100 / 2
    train = _train([(GLUCOSE, "[M+H]+", 181.0707 + offset), (DEPSIPEPTIDE, "[M+H]+", 800.4130 + offset)])
    assert _guesses(train, _spectra(("[M+H]+", 800.4130))) == [DEPSIPEPTIDE[0]]
    assert _guesses(train, _spectra(("[M+H]+", 181.0707))) == []


def test_keeps_train_order():
    """Matches come in train order, not ranked by their m/z error"""
    train = _train([(FRUCTOSE, "[M+H]+", _shifted(181.0707, 0.9)), (GLUCOSE, "[M+H]+", 181.0707)])
    assert _guesses(train, _spectra(("[M+H]+", 181.0707))) == [FRUCTOSE[0], GLUCOSE[0]]


def test_deduplicates_by_inchikey14():
    """Creatinine spectra under two tautomeric SMILES give one guess, the first SMILES"""
    train = _train([
        (("CN1CC(=O)N=C1N", "DDRJAANPRJIHGJ"), "[M+H]+", 114.0662),
        (("CN1CC(=O)NC1=N", "DDRJAANPRJIHGJ"), "[M+H]+", 114.0663),
    ])
    assert _guesses(train, _spectra(("[M+H]+", 114.0662))) == ["CN1CC(=O)N=C1N"]


def test_caps_at_25_guesses():
    """30 flavonoid isomers at the same m/z give the first 25"""
    train = _train([(flavonoid, "[M+H]+", 271.0601) for flavonoid in FLAVONOIDS])
    assert _guesses(train, _spectra(("[M+H]+", 271.0601))) == [smiles for smiles, _ in FLAVONOIDS[:25]]


def test_matches_any_spectrum_of_the_molecule():
    """A molecule measured as [M-H]- and [M+H]+ gets the matches of both, in train order"""
    train = _train([(INOSITOL, "[M+H]+", 181.0707), (FRUCTOSE, "[M-H]-", 179.0560), (GLUCOSE, "[M+Na]+", 203.0526)])
    spectra = _spectra(("[M-H]-", 179.0560), ("[M+H]+", 181.0707))
    assert _guesses(train, spectra) == [INOSITOL[0], FRUCTOSE[0]]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
