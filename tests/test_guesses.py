#!/usr/bin/env python3
import pytest
import pandas as pd
from functools import partial
import pyarrow as pa
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import main
from main import CATEGORICAL_COLUMNS, TOP_K, _analogs, _legacy_guesses, _placed, _row_vectors, _vectors
from warm_kernels import main_kernels as warm_up  # noqa: F401 (conftest.py compiles these tests' kernels with it)

APIGENIN = ("O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12", "KZNIFHPLKGYRTM", "C15H10O5")
GENISTEIN = ("O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12", "TZBJGXHYKVUXJN", "C15H10O5")
ACACETIN = ("COc1ccc(-c2cc(=O)c3c(O)cc(O)cc3o2)cc1", "DANYIYRPLHHOCZ", "C16H12O5")  # apigenin 4'-methyl ether
BIOCHANIN_A = ("COc1ccc(-c2coc3cc(O)cc(O)c3c2=O)cc1", "WUADCCWRTIWANL", "C16H12O5")  # genistein 4'-methyl ether
LUTEOLIN = ("O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "IQPNAANSBPBGFQ", "C15H10O6")  # 3'-hydroxyapigenin
PYRIDINE = ("c1ccncc1", "JUJWROOIHBZHMG", "C5H5N")
PYRIDONE = ("O=c1cccc[nH]1", "UBQKCCHYAOITMY", "C5H5NO")  # 2-pyridone, a tautomer of 2-hydroxypyridine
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
ACACETIN_SPECTRUM = {133.0648: 0.4, 153.0182: 1.0, 285.0757: 0.3}  # apigenin's A ring, and its B ring with a methyl
BIOCHANIN_A_SPECTRUM = {152.0110: 0.3, 253.0495: 0.5, 270.0522: 1.0}
LUTEOLIN_SPECTRUM = {135.0440: 0.4, 153.0182: 1.0, 287.0550: 0.3}  # apigenin's A ring, and its B ring with an oxygen
PYRIDINE_SPECTRUM = {52.0182: 0.6, 53.0386: 0.4, 80.0495: 1.0}
PYRIDONE_SPECTRUM = {68.0495: 1.0, 78.0338: 0.5, 96.0444: 0.7}


def _peaks(spectra):
    """Peaks table, typed as main reads it, of spectra given as {fragment m/z: intensity}"""
    return pa.table({
        "ms2_mzs": [list(spectrum) for spectrum in spectra],
        "ms2_normalized_intensities": [list(spectrum.values()) for spectrum in spectra],
    })


def _formula(smiles):
    """Molecular formula of a SMILES"""
    return rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smiles))


def _analog_smiles(smiles, modification):
    """SMILES of the molecule's analogs exactly as main makes them"""
    return [analog for analog, _ in _analogs(smiles, modification)]


@pytest.fixture(autouse=True)
def ungated(monkeypatch):
    """main without analogs or PubChem guesses, and merging analogs ungated in the order they are made when a test
    turns them on, as these tests were written for; the gate, tie order and PubChem guesses have tests of their own"""
    monkeypatch.setattr(main, "PUBCHEM", False)
    monkeypatch.setattr(main, "ANALOGS", False)
    monkeypatch.setattr(main, "ANALOGS_BELOW", 1.01)
    monkeypatch.setattr(main, "ANALOG_TIES", "none")
    monkeypatch.setattr(main, "ANALOG_GROUPS", "base")


@pytest.fixture
def analogs(monkeypatch):
    """main with ANALOGS, as these tests of analog guesses need"""
    monkeypatch.setattr(main, "ANALOGS", True)


def _guessed(train, library, spectra, novel=None):
    """Guesses, exactly as main makes them, for one molecule's (adduct, precursor_mz, spectrum) spectra,
    from ((normalized_smiles, inchikey14, molecular_formula), adduct, precursor_mz, spectrum) train rows
    of which only the `library` rows may be guessed, with its de novo guess and cosine `novel`, if any"""
    frame = pd.DataFrame(
        [(*molecule, adduct, mz) for molecule, adduct, mz, _ in train],
        columns=["normalized_smiles", "inchikey14", "molecular_formula", "adduct", "precursor_mz"],
    ).astype(dict.fromkeys(CATEGORICAL_COLUMNS, "category"))
    molecule = pd.DataFrame(
        [("m_0014ef", adduct, mz) for adduct, mz, _ in spectra], columns=["molecule_id", "adduct", "precursor_mz"]
    )
    guesses = _legacy_guesses(
        frame,
        frame.iloc[list(library)],
        molecule,
        _vectors(_peaks([spectrum for _, _, spectrum in spectra])),
        partial(_row_vectors, [_peaks([spectrum for _, _, _, spectrum in train])]),
        None if novel is None else {"m_0014ef": novel},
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


def test_the_mass_difference_picks_the_substituent(analogs):
    """Luteolin, an oxygen heavier than apigenin, its only library match, is guessed among apigenin's hydroxy analogs"""
    train = [(APIGENIN, "[M+H]+", 271.0601, APIGENIN_SPECTRUM)]
    guesses = _guessed(train, [0], [("[M+H]+", 287.0550, LUTEOLIN_SPECTRUM)])
    assert Chem.CanonSmiles(LUTEOLIN[0]) in guesses
    assert {_formula(guess) for guess in guesses} == {"C15H10O6"}


def test_analogs_can_lose_a_substituent(analogs):
    """Apigenin, one methyl lighter than acacetin, its only library match, is guessed as acacetin without its methyl"""
    train = [(ACACETIN, "[M+H]+", 285.0757, ACACETIN_SPECTRUM)]
    assert _guessed(train, [0], [("[M+H]+", 271.0601, APIGENIN_SPECTRUM)]) == [Chem.CanonSmiles(APIGENIN[0])]


def test_analogs_rank_with_the_library_matches(analogs):
    """Apigenin's methyl analogs, acacetin among them, come before biochanin A, an isomer of acacetin whose spectrum
    shares no peak with acacetin's, as apigenin's spectrum moved a methyl up shares three"""
    train = [(APIGENIN, "[M+H]+", 271.0601, APIGENIN_SPECTRUM), (BIOCHANIN_A, "[M+H]+", 285.0757, BIOCHANIN_A_SPECTRUM)]
    guesses = _guessed(train, [0, 1], [("[M+H]+", 285.0757, ACACETIN_SPECTRUM)])
    assert guesses == _analog_smiles(APIGENIN[0], ("methyl", 1)) + [BIOCHANIN_A[0]]
    assert Chem.CanonSmiles(ACACETIN[0]) in guesses


def test_analogs_displace_library_matches_less_like_the_molecule(analogs):
    """Luteolin's analogs an oxygen lighter, apigenin among them, come before thirty flavonoids of apigenin's mass,
    as luteolin's spectrum moved an oxygen down is more like apigenin's than theirs are"""
    train = [(flavonoid, "[M+H]+", 271.0601, GENISTEIN_SPECTRUM) for flavonoid in FLAVONOIDS]
    train += [(LUTEOLIN, "[M+H]+", 287.0550, LUTEOLIN_SPECTRUM)]
    guesses = _guessed(train, range(31), [("[M+H]+", 271.0601, APIGENIN_SPECTRUM)])
    analogs = dict(_analogs(LUTEOLIN[0], ("hydroxy", -1)))
    flavonoids = [smiles for smiles, inchikey14, _ in FLAVONOIDS if inchikey14 not in analogs.values()]
    assert guesses == list(analogs) + flavonoids[:25 - len(analogs)]
    assert Chem.CanonSmiles(APIGENIN[0]) in guesses


def test_guesses_at_most_25_analogs(analogs):
    """Thirty flavonoids an oxygen lighter than luteolin give 25 guesses, though they have many more hydroxy analogs"""
    train = [(flavonoid, "[M+H]+", 271.0601, FLAVONOID_SPECTRUM) for flavonoid in FLAVONOIDS]
    guesses = _guessed(train, range(30), [("[M+H]+", 287.0550, LUTEOLIN_SPECTRUM)])
    assert len(guesses) == 25
    assert {_formula(guess) for guess in guesses} == {"C15H10O6"}


def test_a_library_match_is_not_guessed_again_as_an_analog(analogs):
    """2-Pyridone in the library comes first for its own spectrum, and 2-hydroxypyridine, its tautomer among
    pyridine's hydroxy analogs, is not guessed again, leaving 4- and 3-hydroxypyridine"""
    train = [(PYRIDINE, "[M+H]+", 80.0495, PYRIDINE_SPECTRUM), (PYRIDONE, "[M+H]+", 96.0444, PYRIDONE_SPECTRUM)]
    guesses = _guessed(train, [0, 1], [("[M+H]+", 96.0444, PYRIDONE_SPECTRUM)])
    assert guesses == [PYRIDONE[0], Chem.CanonSmiles("Oc1ccncc1"), Chem.CanonSmiles("Oc1cccnc1")]


def test_analogs_take_free_places_when_a_library_match_reaches_the_gate(analogs, monkeypatch):
    """Biochanin A's cosine to acacetin's spectrum reaches a gate of 0, so apigenin's methyl analogs, which
    otherwise come first, only follow it"""
    monkeypatch.setattr(main, "ANALOGS_BELOW", 0.0)
    train = [(APIGENIN, "[M+H]+", 271.0601, APIGENIN_SPECTRUM), (BIOCHANIN_A, "[M+H]+", 285.0757, BIOCHANIN_A_SPECTRUM)]
    guesses = _guessed(train, [0, 1], [("[M+H]+", 285.0757, ACACETIN_SPECTRUM)])
    assert guesses == [BIOCHANIN_A[0]] + _analog_smiles(APIGENIN[0], ("methyl", 1))


def test_an_analog_held_back_by_the_gate_leaves_its_library_molecule_its_place(analogs, monkeypatch):
    """Acacetin, a methyl analog of apigenin, keeps its place as a library molecule, right after the copy of the
    spectrum that closes the gate, rather than taking an analog's place behind it"""
    monkeypatch.setattr(main, "ANALOGS_BELOW", 0.7)
    train = [(BIOCHANIN_A, "[M+H]+", 285.0757, ACACETIN_SPECTRUM), (APIGENIN, "[M+H]+", 271.0601, APIGENIN_SPECTRUM),
             (ACACETIN, "[M+H]+", 285.0757, BIOCHANIN_A_SPECTRUM)]
    guesses = _guessed(train, [0, 1, 2], [("[M+H]+", 285.0757, ACACETIN_SPECTRUM)])
    assert guesses[:2] == [BIOCHANIN_A[0], ACACETIN[0]]
    assert len({Chem.MolToInchiKey(Chem.MolFromSmiles(guess))[:14] for guess in guesses}) == len(guesses)


def test_the_prior_orders_tied_analogs_by_their_environments_in_the_library(analogs, monkeypatch):
    """Apigenin's methyl analogs tie on its cosine; ordered by the prior, acacetin, whose 4-methoxyphenyl ring
    biochanin A holds, comes first, the same guesses are made, and biochanin A keeps its place"""
    monkeypatch.setattr(main, "ANALOG_TIES", "prior")
    train = [(APIGENIN, "[M+H]+", 271.0601, APIGENIN_SPECTRUM), (BIOCHANIN_A, "[M+H]+", 285.0757, BIOCHANIN_A_SPECTRUM)]
    guesses = _guessed(train, [0, 1], [("[M+H]+", 285.0757, ACACETIN_SPECTRUM)])
    made = _analog_smiles(APIGENIN[0], ("methyl", 1))
    assert Chem.CanonSmiles(guesses[0]) == Chem.CanonSmiles(ACACETIN[0])
    assert sorted(guesses[:-1]) == sorted(made) and guesses[-1] == BIOCHANIN_A[0]


def test_guesses_no_analog_without_analogs():
    """Without ANALOGS, luteolin's only library match apigenin, an oxygen lighter, gives no guess but random ones"""
    train = [(APIGENIN, "[M+H]+", 271.0601, APIGENIN_SPECTRUM)] + [
        (flavonoid, "[M+H]+", 271.0601, FLAVONOID_SPECTRUM) for flavonoid in FLAVONOIDS]
    guesses = _guessed(train, range(31), [("[M+H]+", 287.0550, LUTEOLIN_SPECTRUM)])
    assert Chem.CanonSmiles(LUTEOLIN[0]) not in {Chem.CanonSmiles(guess) for guess in guesses}
    assert {_formula(guess) for guess in guesses} == {"C15H10O5"}


def test_places_a_de_novo_guess_by_its_cosine(monkeypatch):
    """Luteolin guessed de novo at cosine 0.6 comes between apigenin (cosine 1) and genistein (0.55) for apigenin's
    spectrum, after both at 0.5, by the "cosine" rule"""
    monkeypatch.setattr(main, "PLACEMENT", "cosine")
    train = [(GENISTEIN, "[M+H]+", 271.0601, GENISTEIN_SPECTRUM), (APIGENIN, "[M+H]+", 271.0601, APIGENIN_SPECTRUM)]
    spectra = [("[M+H]+", 271.0601, APIGENIN_SPECTRUM)]
    assert _guessed(train, [0, 1], spectra, [(LUTEOLIN[0], 0.6)]) == [APIGENIN[0], LUTEOLIN[0], GENISTEIN[0]]
    assert _guessed(train, [0, 1], spectra, [(LUTEOLIN[0], 0.5)]) == [APIGENIN[0], GENISTEIN[0], LUTEOLIN[0]]


def test_a_de_novo_guess_comes_first_below_a_close_library_match(monkeypatch):
    """Under the "after" rule luteolin comes first for a spectrum whose best library match, genistein, is only
    0.55 alike, and right after apigenin, an exact match, however low its own cosine"""
    monkeypatch.setattr(main, "PLACEMENT", "after")
    train = [(GENISTEIN, "[M+H]+", 271.0601, GENISTEIN_SPECTRUM)]
    assert _guessed(train, [0], [("[M+H]+", 271.0601, APIGENIN_SPECTRUM)], [(LUTEOLIN[0], 0.1)]) == \
        [LUTEOLIN[0], GENISTEIN[0]]
    train.append((APIGENIN, "[M+H]+", 271.0601, APIGENIN_SPECTRUM))
    assert _guessed(train, [0, 1], [("[M+H]+", 271.0601, APIGENIN_SPECTRUM)], [(LUTEOLIN[0], 0.1)]) == \
        [APIGENIN[0], LUTEOLIN[0], GENISTEIN[0]]


def test_a_de_novo_guess_displaces_library_guesses_only_when_confident(monkeypatch):
    """Under the "confident" rule, behind apigenin, an exact match, luteolin comes second at cosine 0.75, and
    after genistein, in the place the library leaves free, at 0.5"""
    monkeypatch.setattr(main, "PLACEMENT", "confident")
    train = [(GENISTEIN, "[M+H]+", 271.0601, GENISTEIN_SPECTRUM), (APIGENIN, "[M+H]+", 271.0601, APIGENIN_SPECTRUM)]
    spectra = [("[M+H]+", 271.0601, APIGENIN_SPECTRUM)]
    assert _guessed(train, [0, 1], spectra, [(LUTEOLIN[0], 0.75)]) == [APIGENIN[0], LUTEOLIN[0], GENISTEIN[0]]
    assert _guessed(train, [0, 1], spectra, [(LUTEOLIN[0], 0.5)]) == [APIGENIN[0], GENISTEIN[0], LUTEOLIN[0]]


def test_a_de_novo_guess_displaces_only_the_library_guesses_it_beats():
    """Under the default rule, behind apigenin, a copy of the spectrum, luteolin comes second when its cosine
    beats genistein's 0.55, and after genistein, in the place the library leaves free, when it does not"""
    train = [(GENISTEIN, "[M+H]+", 271.0601, GENISTEIN_SPECTRUM), (APIGENIN, "[M+H]+", 271.0601, APIGENIN_SPECTRUM)]
    spectra = [("[M+H]+", 271.0601, APIGENIN_SPECTRUM)]
    assert _guessed(train, [0, 1], spectra, [(LUTEOLIN[0], 0.6)]) == [APIGENIN[0], LUTEOLIN[0], GENISTEIN[0]]
    assert _guessed(train, [0, 1], spectra, [(LUTEOLIN[0], 0.5)]) == [APIGENIN[0], GENISTEIN[0], LUTEOLIN[0]]


def test_never_guesses_a_library_match_again_de_novo():
    """A de novo guess that is already a library match, as a tautomer-free InChIKey14, adds nothing"""
    train = [(GENISTEIN, "[M+H]+", 271.0601, GENISTEIN_SPECTRUM), (APIGENIN, "[M+H]+", 271.0601, APIGENIN_SPECTRUM)]
    spectra = [("[M+H]+", 271.0601, APIGENIN_SPECTRUM)]
    assert _guessed(train, [0, 1], spectra, [(Chem.CanonSmiles(GENISTEIN[0]), 0.9)]) == [APIGENIN[0], GENISTEIN[0]]


def test_a_de_novo_guess_comes_first_before_random_ones():
    """Luteolin with no library match of its mass gets its de novo guess first, then 24 random library molecules"""
    train = [(flavonoid, "[M+H]+", 271.0601, FLAVONOID_SPECTRUM) for flavonoid in FLAVONOIDS]
    without = _guessed(train, range(30), [("[M+H]+", 800.4130, DEPSIPEPTIDE_SPECTRUM)])
    guesses = _guessed(train, range(30), [("[M+H]+", 800.4130, DEPSIPEPTIDE_SPECTRUM)], [(LUTEOLIN[0], 0.1)])
    assert guesses == [LUTEOLIN[0]] + without[:TOP_K - 1]


def test_places_several_de_novo_guesses_behind_a_close_match_once_each(monkeypatch):
    """Under the "after" rule two de novo guesses follow apigenin, an exact match, in their order; one that is
    genistein, a library match, and a repeat of the first are not placed"""
    monkeypatch.setattr(main, "PLACEMENT", "after")
    train = [(GENISTEIN, "[M+H]+", 271.0601, GENISTEIN_SPECTRUM), (APIGENIN, "[M+H]+", 271.0601, APIGENIN_SPECTRUM)]
    novel = [(LUTEOLIN[0], 0.3), (Chem.CanonSmiles(GENISTEIN[0]), 0.2), (ACACETIN[0], 0.1), (LUTEOLIN[0], 0.05)]
    assert _guessed(train, [0, 1], [("[M+H]+", 271.0601, APIGENIN_SPECTRUM)], novel) == \
        [APIGENIN[0], LUTEOLIN[0], ACACETIN[0], GENISTEIN[0]]


@pytest.mark.parametrize("second, place", [(0.55, 1), (0.9, 24)])
def test_places_a_de_novo_guess_after_a_copy_only_before_a_far_match(monkeypatch, second, place):
    """By the "copies" rule, behind a copy of the spectrum (cosine 1.0), a de novo guess comes second when the next
    library guess is 0.55 alike, and last when it is 0.9 alike"""
    monkeypatch.setattr(main, "PLACEMENT", "copies")
    scored = [("CO", "KEY00000000000", 1.0)] + [(f"C{'C' * i}O", f"KEY{i:011d}", second - 0.01 * i)
                                                 for i in range(1, TOP_K)]
    placed = _placed([smiles for smiles, _, _ in scored], scored, [("c1ccccc1", 0.2)])
    assert len(placed) == TOP_K and placed.index("c1ccccc1") == place and placed[0] == "CO"


@pytest.mark.parametrize("placement, below, after, cosine, place", [
    ("cosine", 0.75, 2, 0.655, 5), ("cosine", 0.75, 2, 0.1, 25), ("last", 0.75, 2, 0.95, 24),
    ("below", 0.6, 2, 0.655, 5), ("below", 0.75, 2, 0.0, 0), ("after", 0.6, 1, 0.1, 1), ("after", 0.6, 2, 0.1, 2),
    ("after", 0.75, 2, 0.1, 0), ("copies", 0.75, 2, 0.1, 0), ("copies", 0.6, 2, 0.1, 24),
    ("confident", 0.75, 2, 0.1, 0), ("confident", 0.6, 2, 0.75, 1), ("confident", 0.6, 2, 0.5, 25),
    ("beaten", 0.75, 2, 0.7, 0), ("beaten", 0.75, 2, 0.69, 25),
])
def test_placement_rules(monkeypatch, placement, below, after, cosine, place):
    """PLACEMENT puts a de novo guess by its cosine (dropped past the last place), last, or first when the best
    library guess's cosine, 0.7, is below NOVEL_FIRST_BELOW and else by its cosine ("below"), after the
    NOVEL_AFTER best ("after"), last ("copies", none of these library guesses being a copy), second from
    NOVEL_CONFIDENT on and else in free places only ("confident"), or first when it beats the best library guess and
    else in free places only ("beaten")"""
    monkeypatch.setattr(main, "PLACEMENT", placement)
    monkeypatch.setattr(main, "NOVEL_FIRST_BELOW", below)
    monkeypatch.setattr(main, "NOVEL_AFTER", after)
    scored = [(f"C{'C' * i}O", f"KEY{i:011d}", 0.7 - 0.01 * i) for i in range(TOP_K)]
    placed = _placed([smiles for smiles, _, _ in scored], scored, [("c1ccccc1", cosine)])
    assert len(placed) == TOP_K
    assert (placed.index("c1ccccc1") if "c1ccccc1" in placed else TOP_K) == place


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
