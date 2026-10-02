#!/usr/bin/env python3
import pytest
import pandas as pd
from functools import partial
import pyarrow as pa
import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from main import CATEGORICAL_COLUMNS, _guesses, _row_vectors, _vectors

APIGENIN = ("O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12", "KZNIFHPLKGYRTM", "C15H10O5")
GENISTEIN = ("O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12", "TZBJGXHYKVUXJN", "C15H10O5")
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
SUGARS = [  # 5 train sugars with the m/z of their [M+H]+ ions
    (("OCC1OC(O)C(O)C(O)C1O", "WQZGKKKJIJFFOK", "C6H12O6"), 181.0707),
    (("O=C(CO)C(O)C(O)C(O)CO", "BJHIKXHVCXFQLS", "C6H12O6"), 181.0707),
    (("OCC1OC(O)C(O)C1O", "HMFHBZSHGGEWLO", "C5H10O5"), 151.0601),
    (("OCC1OC(OC2(CO)OC(CO)C(O)C2O)C(O)C(O)C1O", "CZMRCDWAGMRECN", "C12H22O11"), 343.1235),
    (("OCC1OC(OC2C(CO)OC(O)C(O)C2O)C(O)C(O)C1O", "GUBGYTABKSRVRQ", "C12H22O11"), 343.1235),
]

# [M+H]+ MS/MS spectra as {fragment m/z: intensity relative to the base peak}
APIGENIN_SPECTRUM = {119.0491: 0.45, 153.0182: 1.0, 271.0601: 0.3}
GENISTEIN_SPECTRUM = {153.0182: 0.35, 215.0703: 1.0, 271.0601: 0.6}
FLAVONOID_SPECTRUM = {119.0491: 0.45, 153.0182: 1.0}
SUGAR_SPECTRUM = {85.0284: 0.6, 127.0390: 1.0, 145.0495: 0.4}
DEPSIPEPTIDE_SPECTRUM = {72.0808: 0.3, 134.0964: 1.0, 800.4130: 0.15}


def _peaks(spectra):
    """Peaks table, typed as main reads it, of spectra given as {fragment m/z: intensity}"""
    return pa.table({
        "ms2_mzs": [list(spectrum) for spectrum in spectra],
        "ms2_normalized_intensities": [list(spectrum.values()) for spectrum in spectra],
    })


def _guessed(train, library, spectra):
    """Guesses, exactly as main makes them, for one molecule's (adduct, precursor_mz, spectrum) spectra,
    from ((normalized_smiles, inchikey14, molecular_formula), adduct, precursor_mz, spectrum) train rows
    of which only the `library` rows may be guessed"""
    frame = pd.DataFrame(
        [(*molecule, adduct, mz) for molecule, adduct, mz, _ in train],
        columns=["normalized_smiles", "inchikey14", "molecular_formula", "adduct", "precursor_mz"],
    ).astype(dict.fromkeys(CATEGORICAL_COLUMNS, "category"))
    molecule = pd.DataFrame(
        [("m_0014ef", adduct, mz) for adduct, mz, _ in spectra], columns=["molecule_id", "adduct", "precursor_mz"]
    )
    guesses = _guesses(
        frame,
        frame.iloc[list(library)],
        molecule,
        _vectors(_peaks([spectrum for _, _, spectrum in spectra])),
        partial(_row_vectors, [_peaks([spectrum for _, _, _, spectrum in train])]),
    )
    return guesses["m_0014ef"]


def test_never_guesses_outside_the_library():
    """Apigenin left out of the library is not guessed, even for its own spectrum"""
    train = [(APIGENIN, "[M+H]+", 271.0601, APIGENIN_SPECTRUM), (GENISTEIN, "[M+H]+", 271.0601, GENISTEIN_SPECTRUM)]
    assert _guessed(train, [1], [("[M+H]+", 271.0601, APIGENIN_SPECTRUM)]) == [GENISTEIN[0]]


def test_random_guesses_come_from_the_library():
    """An unmatched molecule gets 25 random guesses from the 30 library flavonoids, none from the 5 sugars left out"""
    train = [(flavonoid, "[M+H]+", 271.0601, FLAVONOID_SPECTRUM) for flavonoid in FLAVONOIDS]
    train += [(sugar, "[M+H]+", mz, SUGAR_SPECTRUM) for sugar, mz in SUGARS]
    guesses = _guessed(train, range(30), [("[M+H]+", 800.4130, DEPSIPEPTIDE_SPECTRUM)])
    assert len(guesses) == 25
    assert set(guesses) <= {smiles for smiles, _, _ in FLAVONOIDS}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
