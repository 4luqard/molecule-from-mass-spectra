#!/usr/bin/env python3
"""Exercise global candidate generation and ranking with real molecular edits."""

import os
import sys
from functools import partial

import pandas as pd
import pyarrow.parquet as pq
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from main import (
    CATEGORICAL_COLUMNS, _analog_records, _candidate_pools, _guesses, _row_vectors, _streamed_vectors, _vectors,
)
from reranker import ChemistryCache, canonical_key, rank_candidates
from warm_kernels import main_kernels as warm_up  # noqa: F401 (conftest.py compiles these tests' kernels with it)
from test_guesses import (
    ACACETIN, ACACETIN_SPECTRUM, APIGENIN, APIGENIN_SPECTRUM, FLAVONOIDS, FLAVONOID_SPECTRUM,
    LUTEOLIN, LUTEOLIN_SPECTRUM, _peaks,
)


@pytest.fixture(autouse=True)
def analogs(monkeypatch):
    """main with ANALOGS: every candidate pool here holds analogs"""
    import main
    monkeypatch.setattr(main, "ANALOGS", True)


@pytest.fixture(scope="module")
def chemistry_cache():
    with ChemistryCache() as cache:
        yield cache


def _molecule(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    return smiles, Chem.MolToInchiKey(molecule)[:14], rdMolDescriptors.CalcMolFormula(molecule)


def _inputs(train, queries, library=None):
    """Use the same metadata and sparse spectrum representation as production."""
    frame = pd.DataFrame(
        [(*molecule, adduct, mz) for molecule, adduct, mz, _ in train],
        columns=["normalized_smiles", "inchikey14", "molecular_formula", "adduct", "precursor_mz"],
    ).astype(dict.fromkeys(CATEGORICAL_COLUMNS, "category"))
    spectra = pd.DataFrame(
        [(name, adduct, mz) for name, entries in queries.items() for adduct, mz, _ in entries],
        columns=["molecule_id", "adduct", "precursor_mz"],
    )
    vectors = _vectors(_peaks([spectrum for entries in queries.values() for _, _, spectrum in entries]))
    row_vectors = partial(_row_vectors, [_peaks([spectrum for _, _, _, spectrum in train])])
    return frame, frame if library is None else frame.iloc[list(library)], spectra, vectors, row_vectors


def test_many_analog_candidates_cannot_crowd_out_a_strong_direct_match(chemistry_cache):
    """A large expanded pool leaves the final 25 slots to global candidate scores."""
    train = [(molecule, "[M+H]+", 271.0601, FLAVONOID_SPECTRUM) for molecule in FLAVONOIDS[:5]]
    train += [(LUTEOLIN, "[M+H]+", 287.0550, {**FLAVONOID_SPECTRUM, 135.0440: 0.03})]
    inputs = _inputs(train, {"luteolin": [("[M+H]+", 287.0550, FLAVONOID_SPECTRUM)]})
    pool = _candidate_pools(*inputs, chemistry_cache=chemistry_cache)["luteolin"]
    assert len(pool) > 25
    guesses = _guesses(*inputs, chemistry_cache=chemistry_cache)["luteolin"]
    assert len(guesses) == 25
    assert canonical_key(guesses[0]) == canonical_key(LUTEOLIN[0])


def test_tautomers_with_different_raw_keys_share_one_candidate(chemistry_cache):
    """Acetylacetone's keto/enol forms match the same official scoring identity."""
    keto, enol = _molecule("CC(=O)CC(C)=O"), _molecule("CC(O)=CC(C)=O")
    assert keto[1] != enol[1]
    spectrum = {43.0184: 1.0, 83.0491: 0.3, 101.0597: 0.2}
    train = [(molecule, "[M+H]+", 101.0597, spectrum) for molecule in [keto, enol]]
    inputs = _inputs(train, {"acetylacetone": [("[M+H]+", 101.0597, spectrum)]})
    pool = _candidate_pools(*inputs, chemistry_cache=chemistry_cache)["acetylacetone"]
    assert len(pool) == 1
    assert pool[0].key == canonical_key(keto[0]) == canonical_key(enol[0])
    assert len(pool[0].evidence) == 2
    assert len({evidence.parent_key for evidence in pool[0].evidence}) == 1
    assert len(_guesses(*inputs, chemistry_cache=chemistry_cache)["acetylacetone"]) == 1


def test_one_candidate_retains_direct_and_distinct_parent_support(chemistry_cache):
    """Anisole has its own spectrum and is reached from both phenol and methoxyphenol."""
    phenol, anisole, methoxyphenol = map(_molecule, ["Oc1ccccc1", "COc1ccccc1", "COc1ccc(O)cc1"])
    spectrum = {65.0386: 0.3, 77.0386: 1.0}
    train = [(molecule, "[M+H]+", mz, spectrum) for molecule, mz in
             [(phenol, 95.0491), (anisole, 109.0648), (methoxyphenol, 125.0597)]]
    inputs = _inputs(train, {"anisole": [("[M+H]+", 109.0648, spectrum)]})
    pool = _candidate_pools(*inputs, chemistry_cache=chemistry_cache)["anisole"]
    matching = [candidate for candidate in pool if candidate.key == canonical_key(anisole[0])]
    assert len(matching) == 1
    evidence = matching[0].evidence
    assert {entry.parent_key for entry in evidence} == {canonical_key(molecule[0]) for molecule in [phenol, anisole, methoxyphenol]}
    assert any(entry.direct for entry in evidence)
    assert any(entry.modification == "methyl" and entry.sign == 1 for entry in evidence)
    assert any(entry.modification == "hydroxy" and entry.sign == -1 for entry in evidence)


NONANES = [  # 30 of the 35 C9H20 isomers, by InChIKey14, the order equally scored parents take: the last is the 30th
    "CCC(C)CC(C)(C)C", "CCC(C)C(C)(C)CC", "CCCC(C)CC(C)C", "CCC(CC)(CC)CC", "CCCCCCCCC", "CCCCC(C)(C)CC",
    "CCCC(C)C(C)(C)C", "CCC(CC)C(C)(C)C", "CCCC(C)(CC)CC", "CCCC(C)(C)C(C)C", "CCCCC(C)CCC", "CCC(C)CC(C)CC",
    "CC(C)(C)CC(C)(C)C", "CC(C)CCC(C)(C)C", "CCC(C)CCC(C)C", "CC(C)C(C)(C)C(C)C", "CC(C)CCCC(C)C", "CCC(CC)CC(C)C",
    "CCCC(C)C(C)CC", "CCC(C)(CC)C(C)C", "CCCC(CC)C(C)C", "CC(C)CC(C)C(C)C", "CCC(C)C(CC)CC", "CCCCCC(C)(C)C",
    "CCCCC(CC)CC", "CCC(C)(C)C(C)(C)C", "CCC(C)C(C)C(C)C", "CCCCCC(C)CC", "CCC(C)(C)CC(C)C", "CCC(C(C)C)C(C)C",
]
NONANE_SPECTRUM = {57.0699: 1.0, 71.0855: 0.5}  # C4H9+ and C5H11+
NONANOL_SPECTRUM = {57.0699: 1.0, 71.0855: 0.5, 87.0804: 0.3}  # and C5H11O+, a peak moved by the oxygen gained


def test_analog_parent_budget_reaches_beyond_the_submission_limit(chemistry_cache):
    """A thirtieth parent can supply new products even though only 25 guesses are emitted. The parents are alkanes:
    their hydroxylated analogs, alcohols, have no tautomers for the metric's identity to enumerate (a polyphenol's
    take 0.1 s each, a flavonoid parent's ten of them a second)"""
    proton = 1.007276452321
    mz = {smiles: rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles)) + proton for smiles in ("C" * 9, "C" * 9 + "O")}
    train = [(_molecule(smiles), "[M+H]+", mz["C" * 9], NONANE_SPECTRUM) for smiles in NONANES]
    inputs = _inputs(train, {"nonanol": [("[M+H]+", mz["C" * 9 + "O"], NONANOL_SPECTRUM)]})
    first = _candidate_pools(*inputs, parent_limit=25, chemistry_cache=chemistry_cache)["nonanol"]
    expanded = _candidate_pools(*inputs, parent_limit=30, chemistry_cache=chemistry_cache)["nonanol"]
    assert {entry.parent_key for candidate in first for entry in candidate.evidence} == {
        canonical_key(smiles) for smiles in NONANES[:25]}
    last_parent = canonical_key(NONANES[-1])
    assert all(entry.parent_key != last_parent for candidate in first for entry in candidate.evidence)
    from_last = {candidate.key for candidate in expanded if any(entry.parent_key == last_parent for entry in candidate.evidence)}
    assert from_last - {candidate.key for candidate in first}
    assert len(expanded) > 25
    assert len(rank_candidates(expanded)) == 25


def test_candidate_evidence_and_order_are_independent_of_ranking_chunks(chemistry_cache):
    """Splitting query retrieval changes neither inherited scores nor ranked guesses."""
    train = [
        (APIGENIN, "[M+H]+", 271.0601, APIGENIN_SPECTRUM),
        (ACACETIN, "[M+H]+", 285.0757, ACACETIN_SPECTRUM),
        (LUTEOLIN, "[M+H]+", 287.0550, LUTEOLIN_SPECTRUM),
    ]
    queries = {
        "apigenin": [("[M+H]+", 271.0601, APIGENIN_SPECTRUM)],
        "acacetin": [("[M+H]+", 285.0757, ACACETIN_SPECTRUM)],
        "luteolin": [("[M+H]+", 287.0550, LUTEOLIN_SPECTRUM)],
    }
    inputs = _inputs(train, queries)
    whole = _candidate_pools(*inputs, chunk_rows=100, chemistry_cache=chemistry_cache, modified=True)
    chunks = _candidate_pools(*inputs, chunk_rows=1, chemistry_cache=chemistry_cache, modified=True)
    assert chunks == whole
    assert {name: rank_candidates(pool) for name, pool in chunks.items()} == {
        name: rank_candidates(pool) for name, pool in whole.items()
    }


def test_attachment_environment_distinguishes_methylation_sites(chemistry_cache):
    """Phenol can acquire a methyl on oxygen or on an aromatic carbon."""
    records = _analog_records("Oc1ccccc1", ("methyl", 1), chemistry_cache)
    by_key = {record[1]: record for record in records}
    anisole = by_key[canonical_key("COc1ccccc1")]
    cresol = by_key[canonical_key("Cc1ccc(O)cc1")]
    assert anisole[2:5] == [8, False, 1]
    assert cresol[2:5] == [6, True, 2]
    assert _analog_records("c1ccc(O)cc1", ("methyl", 1), chemistry_cache) == records


def test_shifted_fragment_evidence_improves_an_analog_parent_score(chemistry_cache):
    """Acacetin shares apigenin fragments and also fragments shifted by its methyl."""
    train = [(APIGENIN, "[M+H]+", 271.0601, APIGENIN_SPECTRUM)]
    inputs = _inputs(train, {"acacetin": [("[M+H]+", 285.0757, ACACETIN_SPECTRUM)]})
    pool = _candidate_pools(*inputs, chemistry_cache=chemistry_cache, modified=True)["acacetin"]
    candidate = next(candidate for candidate in pool if candidate.key == canonical_key(ACACETIN[0]))
    evidence = candidate.evidence[0]
    assert evidence.modified_available
    assert evidence.modified_score > evidence.score
    assert evidence.modified_score <= 1.0 + 1e-6


@pytest.mark.parametrize("adduct,molecules,charge", [("[2M+H]+", 2, 1), ("[M+2H]2+", 1, 2)])
def test_shifted_matching_excludes_multimers_and_multiple_charges(chemistry_cache, adduct, molecules, charge):
    """Their precursor shifts need not equal shifts of singly charged fragments."""
    proton_mass = 1.007276466621

    def precursor(smiles):
        neutral_mass = rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles))
        return (molecules * neutral_mass + charge * proton_mass) / charge

    train = [(APIGENIN, adduct, precursor(APIGENIN[0]), APIGENIN_SPECTRUM)]
    inputs = _inputs(train, {"acacetin": [(adduct, precursor(ACACETIN[0]), ACACETIN_SPECTRUM)]})
    pool = _candidate_pools(*inputs, chemistry_cache=chemistry_cache, modified=True)["acacetin"]
    candidate = next(candidate for candidate in pool if candidate.key == canonical_key(ACACETIN[0]))
    assert candidate.evidence
    assert all(entry.adduct_match and not entry.modified_available for entry in candidate.evidence)


def test_train_streamed_from_parquet_ranks_as_in_memory(tmp_path, chemistry_cache):
    """Train streamed from train.parquet's row groups, as the Kaggle run reads it, guesses as train held in memory"""
    train = [(molecule, "[M+H]+", 271.0601, FLAVONOID_SPECTRUM) for molecule in FLAVONOIDS[:5]]
    train += [(APIGENIN, "[M+H]+", 271.0601, APIGENIN_SPECTRUM)]
    frame, library, spectra, queries, row_vectors = _inputs(
        train, {"apigenin": [("[M+H]+", 271.0601, APIGENIN_SPECTRUM)]},
    )
    pq.write_table(_peaks([spectrum for *_, spectrum in train]), tmp_path / "train.parquet", row_group_size=2)
    streamed = partial(_streamed_vectors, tmp_path)
    expected = _guesses(frame, library, spectra, queries, row_vectors, chemistry_cache=chemistry_cache)
    assert _guesses(frame, library, spectra, queries, streamed, chemistry_cache=chemistry_cache) == expected


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
