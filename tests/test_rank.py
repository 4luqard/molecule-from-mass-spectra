#!/usr/bin/env python3
import pytest
import numpy as np
from functools import partial
import pandas as pd
import pyarrow as pa
import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from main import _dots, _rank, _row_vectors, _vectors
from warm_kernels import main_kernels as warm_up  # noqa: F401 (conftest.py compiles these tests' kernels with it)

APIGENIN = ("O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12", "KZNIFHPLKGYRTM")
GENISTEIN = ("O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12", "TZBJGXHYKVUXJN")
BAICALEIN = ("O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12", "FXNFHKRTJBSTCS")
CREATININE = ("CN1CC(=O)N=C1N", "DDRJAANPRJIHGJ")
CREATININE_TAUTOMER = ("CN1CC(=O)NC1=N", "DDRJAANPRJIHGJ")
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

# [M+H]+ MS/MS spectra as {fragment m/z: intensity relative to the base peak}
APIGENIN_SPECTRUM = {119.0491: 0.45, 153.0182: 1.0, 271.0601: 0.3}
APIGENIN_LOW_ENERGY = {153.0182: 0.2, 271.0601: 1.0}
APIGENIN_HIGH_ENERGY = {65.0386: 0.5, 91.0542: 1.0, 119.0491: 0.3}
GENISTEIN_SPECTRUM = {153.0182: 0.35, 215.0703: 1.0, 271.0601: 0.6}
GENISTEIN_LOW_ENERGY = {153.0182: 0.1, 215.0703: 0.15, 271.0601: 1.0}
BAICALEIN_SPECTRUM = {123.0077: 1.0, 253.0495: 0.4, 271.0601: 0.2}
ACACETIN_SPECTRUM = {133.0648: 0.4, 153.0182: 1.0, 285.0757: 0.3}  # apigenin's A ring, and its B ring with a methyl
CREATININE_SPECTRUM = {44.0495: 0.6, 86.0713: 1.0, 114.0662: 0.4}
CREATININE_LOW_ENERGY = {86.0713: 0.2, 114.0662: 1.0}
FLAVONOID_FRAGMENTS = {119.0491: 0.45, 153.0182: 1.0}
FLAVONOID_TRAIN = [  # less precursor left along train order, so later isomers match FLAVONOID_FRAGMENTS better
    (flavonoid, {153.0182: 1.0, 271.0601: (30 - i) / 30}) for i, flavonoid in enumerate(FLAVONOIDS)
]


def _peaks(spectra):
    """Peaks table, typed as main reads it, of spectra given as {fragment m/z: intensity}"""
    return pa.table({
        "ms2_mzs": [list(spectrum) for spectrum in spectra],
        "ms2_normalized_intensities": [list(spectrum.values()) for spectrum in spectra],
    })


def _guesses(row_groups, molecules, **options):
    """Each molecule's SMILES ranked exactly as main ranks them, with any of _rank's options, from train row groups
    of ((normalized_smiles, inchikey14), spectrum) rows and {molecule_id: (spectra, train rows shortlisted as they
    are)}"""
    train = [molecule for row_group in row_groups for molecule, _ in row_group]
    test = pd.DataFrame(
        [(molecule_id, spectrum) for molecule_id, (spectra, _) in molecules.items() for spectrum in spectra],
        columns=["molecule_id", "spectrum"],
    )
    ranked = _rank(
        partial(_row_vectors, [_peaks([spectrum for _, spectrum in row_group]) for row_group in row_groups]),
        pd.Categorical([inchikey14 for _, inchikey14 in train]).codes,
        _vectors(_peaks(test["spectrum"])),
        test.groupby("molecule_id", sort=False).indices,
        {molecule_id: {None: np.array(shortlist, dtype=int)} for molecule_id, (_, shortlist) in molecules.items()},
        **options,
    )
    return {molecule_id: [train[row][0] for row, _ in pairs] for molecule_id, pairs in ranked.items()}


def _ranked(train, spectra, shortlist):
    """SMILES ranked for one molecule with the given spectra and shortlisted train rows"""
    return _guesses([train], {"m_0014ef": (spectra, shortlist)})["m_0014ef"]


def test_ranks_by_cosine_similarity():
    """Isomers come best spectral match first, not in train order"""
    train = [(BAICALEIN, BAICALEIN_SPECTRUM), (GENISTEIN, GENISTEIN_SPECTRUM), (APIGENIN, APIGENIN_SPECTRUM)]
    assert _ranked(train, [APIGENIN_SPECTRUM], [0, 1, 2]) == [APIGENIN[0], GENISTEIN[0], BAICALEIN[0]]


def test_ignores_train_spectra_outside_the_shortlist():
    """Apigenin is not guessed when it is not shortlisted, even with an identical spectrum"""
    train = [(APIGENIN, APIGENIN_SPECTRUM), (GENISTEIN, GENISTEIN_SPECTRUM)]
    assert _ranked(train, [APIGENIN_SPECTRUM], [1]) == [GENISTEIN[0]]


def test_ranks_nothing_without_a_shortlist():
    """A molecule with nothing shortlisted gets no ranked guesses, leaving main to draw random ones"""
    train = [(APIGENIN, APIGENIN_SPECTRUM), (GENISTEIN, GENISTEIN_SPECTRUM)]
    assert _ranked(train, [APIGENIN_SPECTRUM], []) == []


def test_scores_the_best_pair_of_spectra():
    """Apigenin wins through its best train and test spectrum pair, though its others favor genistein"""
    train = [(APIGENIN, APIGENIN_HIGH_ENERGY), (GENISTEIN, GENISTEIN_LOW_ENERGY), (APIGENIN, APIGENIN_SPECTRUM)]
    assert _ranked(train, [APIGENIN_LOW_ENERGY, APIGENIN_SPECTRUM], [0, 1, 2]) == [APIGENIN[0], GENISTEIN[0]]


def test_deduplicates_by_inchikey14():
    """Creatinine spectra under two tautomeric SMILES give one guess, the SMILES of the better match"""
    train = [(CREATININE, CREATININE_LOW_ENERGY), (CREATININE_TAUTOMER, CREATININE_SPECTRUM)]
    assert _ranked(train, [CREATININE_SPECTRUM], [0, 1]) == [CREATININE_TAUTOMER[0]]


def test_keeps_the_25_best():
    """30 flavonoid isomers give the 25 most similar, best first, rather than the first 25"""
    expected = [smiles for smiles, _ in FLAVONOIDS[:4:-1]]
    assert _ranked(FLAVONOID_TRAIN, [FLAVONOID_FRAGMENTS], range(30)) == expected


def test_ranks_across_row_groups():
    """Train read as two row groups ranks as when read as one"""
    molecules = {"m_0014ef": ([FLAVONOID_FRAGMENTS], range(30))}
    guesses = _guesses([FLAVONOID_TRAIN[:10], FLAVONOID_TRAIN[10:]], molecules)
    assert guesses == {"m_0014ef": [smiles for smiles, _ in FLAVONOIDS[:4:-1]]}


def test_ranks_each_molecule_by_its_own_spectra():
    """Apigenin and genistein ranked together each come first for their own spectrum"""
    train = [(GENISTEIN, GENISTEIN_SPECTRUM), (APIGENIN, APIGENIN_SPECTRUM)]
    molecules = {"m_0014ef": ([APIGENIN_SPECTRUM], [0, 1]), "m_004d06": ([GENISTEIN_SPECTRUM], [0, 1])}
    assert _guesses([train], molecules) == {
        "m_0014ef": [APIGENIN[0], GENISTEIN[0]],
        "m_004d06": [GENISTEIN[0], APIGENIN[0]],
    }


def test_ranks_a_chunk_of_molecules_at_a_time():
    """Three molecules ranked two shortlisted rows at a time each come first for their own spectrum"""
    train = [(GENISTEIN, GENISTEIN_SPECTRUM), (APIGENIN, APIGENIN_SPECTRUM), (BAICALEIN, BAICALEIN_SPECTRUM)]
    molecules = {
        "m_0014ef": ([APIGENIN_SPECTRUM], [0, 1]),
        "m_004d06": ([GENISTEIN_SPECTRUM], [0, 1]),
        "m_005e53": ([BAICALEIN_SPECTRUM], [0, 2]),
    }
    assert _guesses([train], molecules, chunk_rows=2) == {
        "m_0014ef": [APIGENIN[0], GENISTEIN[0]],
        "m_004d06": [GENISTEIN[0], APIGENIN[0]],
        "m_005e53": [BAICALEIN[0], GENISTEIN[0]],
    }


def test_ranks_a_parent_by_its_spectrum_moved_by_the_modification():
    """Apigenin ranks higher for acacetin's spectrum as the parent of methyl analogs than as it is, its spectrum moved
    a methyl up being more like that of acacetin, its 4'-methyl ether"""
    ranked = _rank(
        partial(_row_vectors, [_peaks([APIGENIN_SPECTRUM])]),
        np.array([0]),
        _vectors(_peaks([ACACETIN_SPECTRUM])),
        {"m_0014ef": np.array([0])},
        {"m_0014ef": {None: np.array([0]), ("methyl", 1): np.array([0])}},
    )
    assert ranked == {"m_0014ef": [(0, ("methyl", 1)), (0, None)]}


def test_dot_products_match_the_sparse_product():
    """Each pair of train and test spectra gets bit for bit the cosine of the sparse matrix product, summed alike"""
    train = _vectors(_peaks([APIGENIN_SPECTRUM, GENISTEIN_SPECTRUM, BAICALEIN_SPECTRUM, CREATININE_SPECTRUM]))
    test = _vectors(_peaks([APIGENIN_LOW_ENERGY, GENISTEIN_LOW_ENERGY, CREATININE_LOW_ENERGY]))
    train_rows, test_rows = np.divmod(np.arange(12), 3)
    assert np.array_equal(_dots(train, test, train_rows, test_rows), (train @ test.T).toarray().ravel())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
