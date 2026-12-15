#!/usr/bin/env python3
"""CANDIDATE_DUMP's record of the steps after the fused window (main._dump_windows, main._dump_final) and
scripts/validation/replay_final.py, which replays each molecule's final guesses from it without main or RDKit: the replay must
give the pipeline's own final lists and reciprocal ranks, molecule by molecule, and the record must change nothing."""
import sys
import zlib
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "validation"))

from casmi26 import pipeline as main  # noqa: E402
import replay_final  # noqa: E402

FLAVONES = ["O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12", "O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12",  # C15H10O5: apigenin,
            "O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12", "O=c1c(O)c(-c2ccccc2)oc2cc(O)cc(O)c12",  # genistein, baicalein,
            "Cc1cc(O)c2c(c1)C(=O)c1cc(O)cc(O)c1C2=O"]  # galangin, emodin
APIGENIN, GENISTEIN = FLAVONES[:2]
METHOXY = ["COc1ccc(-c2cc(=O)c3c(O)cc(O)cc3o2)cc1", "COc1ccc(-c2coc3cc(O)cc(O)c3c2=O)cc1",  # C16H12O5: acacetin,
           "COc1c(O)cc(O)c2c(=O)cc(-c3ccccc3)oc12", "COc1cc2c(cc1O)occ(-c1ccc(O)cc1)c2=O"]  # biochanin, wogonin, glycitein
BIOCHANIN = METHOXY[1]
KAEMPFEROL, LUTEOLIN = "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12", "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
CAFFEINE, UNREADABLE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "C1CC"  # RDKit reads no formula, mass or key of the last
OCTANOLS = ["OCCCCCCCC", "COCCCCCCC", "CCOCCCCCC", "CCCOCCCCC", "CCCCOCCCC", "CC(O)CCCCCC", "CCC(O)CCCCC",
            "CCCC(O)CCCC", "CC(C)CCCCCO", "CCC(C)CCCCO", "CCCC(C)CCCO", "CCCCC(C)CCO", "CCCCCC(C)CO", "CC(C)(C)CCCCO",
            "CCC(C)(C)CCCO", "CC(C)OCCCCC", "CC(C)COCCCC", "CCC(C)OCCCC", "CC(C)(C)OCCCC", "CCC(CC)CCCO",
            "OCC(CC)CCCC", "CCC(CC)(C)CCO"]  # C8H18O, enough members for a window past TOP_K
POOL = [*FLAVONES, *METHOXY, KAEMPFEROL, LUTEOLIN, CAFFEINE, UNREADABLE, *OCTANOLS]
KEYS = {smiles: f"K{zlib.crc32(smiles.encode()):013d}" for smiles in POOL}  # stand-in InChIKey14s
PROTON = 1.00727646677
SPLIT = "np"


def crc(text: str) -> int:
    return zlib.crc32(str(text).encode())


@pytest.fixture
def stand_ins(monkeypatch):
    """The re-rank's chemistry made deterministic and varied: fragment scores (some unread), chain scores (ties, some
    unread members, some formulas unread), apigenin vetoed by the isomer rules and biochanin by the adduct rule"""
    monkeypatch.setattr(main, "_fragment_scores", lambda spectra, candidates: [
        None if crc(smiles) % 5 == 0 else (crc(smiles) % 97) / 97 for smiles in candidates])
    monkeypatch.setattr(main, "_chain_scores", lambda members, formula, spectra: None if crc(formula) % 4 == 0 else
                        np.array([np.nan if crc(smiles) % 7 == 0 else float(crc(smiles) % 3) for smiles in members]))
    monkeypatch.setattr(main, "_isomer_vetoes", lambda names, spectra: np.array([name == APIGENIN for name in names]))
    monkeypatch.setattr(main, "_adduct_vetoes", lambda names, adducts: np.array([name == BIOCHANIN and bool(adducts)
                                                                                for name in names]))
    for name, value in (("FRAGMENT_RERANK", 0.5), ("CHAIN_RERANK", 0.25), ("ISOMER_VETOES", True),
                        ("ISOMER_VETO_ADDUCTS", True), ("SPECTRAL_VETO", True), ("SPECTRAL_LL_RERANK", 0.0),
                        ("NEIGHBOUR_YIELDS", True), ("METRIC_DISTINCT", False), ("ISOMER_RANKER", None),
                        ("MASS_BAND", {"ESI-QTOF": [-2.89, 2.77]}), ("PUBCHEM_BELOW", 0.7), ("POOL_ONLY", None),
                        ("SIMULATOR_SCALE", 1.0), ("_CANDIDATE_SPLIT", SPLIT)):
        monkeypatch.setattr(main, name, value)
    monkeypatch.setattr(main, "SIMULATORS", (("o", "s0", "r0.py", 1.0, 1.0, False), ("o", "s1", "r1.py", 1.0, 1.0, True)))
    monkeypatch.setattr(main, "CANDIDATES", [])


def molecules(seed: int = 7) -> dict:
    """Five molecules' inputs to the steps after the window: m0 and m1 alike (so that they claim the same leads and m1
    yields them), m2 another draw, m3 a window of one and m4 none; scores on coarse grids, so that terms tie"""
    rng = np.random.default_rng(seed)
    grid = lambda values, count: rng.choice(values, count)

    def window(members: list[str]) -> list[tuple[str, str, float]]:
        fused = sorted(grid([0.5, 0.25, 0.2, 0.125, 0.1], len(members)), reverse=True)
        return [(smiles, KEYS[smiles], float(score)) for smiles, score in zip(members, fused)]

    def scores(members: list[str], share: float) -> dict:
        return {smiles: float(grid([0.1, 0.2, 0.3], 1)[0]) for smiles in members if rng.random() < share}

    def readings(members: list[str]) -> dict:
        return {smiles: [[None, 0.5, 0.9, 0.95][crc(smiles + str(seed)) % 4], float(grid([-2.0, -1.0], 1)[0])]
                for smiles in members if rng.random() < 0.8}

    first = [str(smiles) for smiles in rng.permutation(POOL)]
    second = [str(smiles) for smiles in rng.permutation(POOL)][:30]
    windows = {"m0": window(first), "m1": window(first), "m2": window(second), "m3": window([CAFFEINE]), "m4": []}
    simulated = {"m0": [scores(first, 0.7), scores(first, 0.5)], "m2": [scores(second, 0.7), {}], "m3": [{}, {}]}
    simulated["m1"] = simulated["m0"]
    side = {"m0": readings(first), "m2": readings(second)}
    side["m1"] = side["m0"]
    spectral = {0: side, 1: {key: {smiles: [value[0] and value[0] - 0.05, value[1]] for smiles, value in found.items()}
                             for key, found in side.items()}}
    adducts = {"m0": {"[M+Cl]-"}, "m1": {"[M+Cl]-"}, "m2": set(), "m3": {"[M+H]+"}}
    band_mz = main._exact_mass(APIGENIN) * (1 + 1e-6) + PROTON  # the flavones' mass in band, every other out of it
    peaks = pd.DataFrame({"molecule_id": ["m0", "m1", "m2", "m3", "m4"], "adduct": ["[M+H]+"] * 5,
                          "precursor_mz": [band_mz] * 5,
                          "instrument_type": ["ESI-QTOF", "ESI-QTOF", "ESI-QTOF", "Orbitrap", "ESI-QTOF"]})
    scored = [(KAEMPFEROL, KEYS[KAEMPFEROL], 0.95), (CAFFEINE, KEYS[CAFFEINE], 0.6)]  # the first confident at 0.7
    placed = {molecule_id: [KAEMPFEROL, CAFFEINE, "CCO", UNREADABLE] for molecule_id in windows}  # the last two
    # unmatched, as a de novo or random guess is: one keyed by RDKit, one by its own SMILES
    external = {"m0": [(LUTEOLIN, "EXTERNAL000000")], "m2": [(GENISTEIN, KEYS[GENISTEIN])]}  # m2's a window member too
    return dict(windows=windows, simulated=simulated, spectral=spectral, adducts=adducts, peaks=peaks, scored=scored,
                placed=placed, external=external, library_keys={KEYS[KAEMPFEROL], KEYS[CAFFEINE]})


def steps(inputs: dict) -> dict:
    """main._legacy_guesses' steps after the window, as it runs them with CANDIDATES collecting, the dump added"""
    windows = inputs["windows"]
    margins = {molecule_id: {} for molecule_id in windows}
    records = {molecule_id: {} for molecule_id in windows}
    documented = {molecule_id: main._fragment_reranked(
        window, [], inputs["simulated"].get(molecule_id), None, inputs["adducts"].get(molecule_id),
        margins[molecule_id], [inputs["spectral"].get(number, {}).get(molecule_id, {})
                               for number in range(len(main.SIMULATORS))], records[molecule_id])
        for molecule_id, window in windows.items()}
    stages = {"reranked": documented}
    documented = main._neighbours_yielded(documented, margins)
    stages["yielded"] = documented
    documented = {molecule_id: found[:main.TOP_K] for molecule_id, found in documented.items()}
    stages["kept"] = documented
    documented = main._mass_banded(documented, inputs["peaks"])
    stages["banded"] = documented
    placements = {molecule_id: {} for molecule_id in windows}
    guesses = {molecule_id: main._documented_placed(inputs["placed"][molecule_id], inputs["scored"],
                                                    documented.get(molecule_id, []), inputs["library_keys"],
                                                    inputs["external"].get(molecule_id, []), placements[molecule_id])
               for molecule_id in windows}
    main._dump_windows(windows, records, stages, main._mass_bands(inputs["peaks"]), placements)
    return guesses


ANSWERS = {"m0": GENISTEIN, "m1": APIGENIN, "m2": "CCCC(O)CCCC", "m3": CAFFEINE, "m4": KAEMPFEROL}


def dumped_run(tmp_path: Path, inputs: dict) -> tuple[Path, dict]:
    """A run directory as _validate saves it under CANDIDATE_DUMP: the split's rows as _validation_ranks adds them
    (settings, the steps' rows, then the final ones with the metric's reading), and molecules.parquet's records"""
    main.CANDIDATES.append({"split": SPLIT, "source": "settings", "settings": main._dump_settings()})
    guesses = steps(inputs)
    memos = {name: {} for name in main.METRIC_MEMOS}
    main._score(guesses, ANSWERS, memos)
    ranks = main._reciprocal_ranks(guesses, ANSWERS, memos)
    main._dump_final(0, guesses, ANSWERS, {molecule_id: KEYS.get(smiles) for molecule_id, smiles in ANSWERS.items()},
                     memos)
    pd.DataFrame(main.CANDIDATES).to_parquet(tmp_path / "candidates.parquet", index=False)
    pd.DataFrame({"split": SPLIT, "molecule": ranks.index, "reciprocal_rank": ranks.to_numpy()}).to_parquet(
        tmp_path / "molecules.parquet", index=False)
    return tmp_path, guesses


def test_a_record_changes_nothing_the_rerank_returns(stand_ins):
    """_fragment_reranked returns the same order and margins with a record as without one"""
    inputs = molecules()
    for molecule_id, window in inputs["windows"].items():
        spectral = [inputs["spectral"].get(number, {}).get(molecule_id, {}) for number in range(2)]
        arguments = (window, [], inputs["simulated"].get(molecule_id), None, inputs["adducts"].get(molecule_id))
        plain, recorded, record = {}, {}, {}
        assert main._fragment_reranked(*arguments, plain, spectral) == \
            main._fragment_reranked(*arguments, recorded, spectral, record)
        assert plain == recorded
        if len(window) > 1:
            assert sorted(record["position"]) == list(range(1, len(window) + 1))


def test_the_replay_gives_the_pipeline_s_final_lists_and_reciprocal_ranks(stand_ins, tmp_path):
    """Every step after the window acts in the draw (a veto, a yield, the cut, a band move, a confident library guess,
    external leads), and the replay of the dump reproduces each molecule's final list and reciprocal rank"""
    run, guesses = dumped_run(tmp_path, molecules())
    rows = pd.read_parquet(run / "candidates.parquet")
    windows = rows[rows["source"] == "window"]
    assert windows["isomer_veto"].astype(bool).any() and windows["adduct_veto"].astype(bool).any()
    assert windows["spectral_veto"].astype(bool).any()
    assert (windows["yielded"] != windows["reranked"]).any()  # m1 yields the leads m0 claims as well
    assert windows["kept"].isna().any() and (windows["kept"].dropna() <= main.TOP_K).all()
    assert windows["out_of_band"].astype(bool).any() and (windows["banded"].dropna() != windows["kept"].dropna()).any()
    assert ((rows["source"] == "placed") & (rows["part"] == "external")).sum() == 2
    assert rows.loc[rows["source"] == "placed", "confident"].eq(True).any()
    assert rows.loc[rows["source"] == "final", "correct"].eq(True).any()
    dump = replay_final.load(run)
    summary, differing = replay_final.check(dump)
    assert differing.empty, differing.to_string()
    assert summary[["molecules", "final_match", "rr_match", "dumped_rr_match"]].iloc[0].tolist() == [5, 5, 5, 5]
    assert summary[["weight_drift", "score_drift"]].iloc[0].tolist() == [0.0, 0.0]  # the same arithmetic, bit for bit
    replayed = replay_final.replay_split(dump, SPLIT)
    assert {molecule_id: found["final"] for molecule_id, found in replayed.items()} == guesses


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_replay_holds_on_other_draws(stand_ins, tmp_path, seed):
    """Other draws of scores, ties among them included, replay as exactly"""
    run, _ = dumped_run(tmp_path, molecules(seed))
    summary, differing = replay_final.check(replay_final.load(run))
    assert differing.empty, differing.to_string()
    assert (summary["final_match"] == summary["molecules"]).all() and (summary["rr_match"] == summary["molecules"]).all()


def test_the_gate_placement_replays_too(stand_ins, tmp_path, monkeypatch):
    """PUBCHEM_PLACEMENT "gate" puts every library guess right after the external leads when any match is confident"""
    monkeypatch.setattr(main, "PUBCHEM_PLACEMENT", "gate")
    run, guesses = dumped_run(tmp_path, molecules())
    assert guesses["m1"][:4] == [KAEMPFEROL, CAFFEINE, "CCO", UNREADABLE] and guesses["m0"][0] == LUTEOLIN
    _, differing = replay_final.check(replay_final.load(run))
    assert differing.empty, differing.to_string()


def test_an_extra_column_moves_members_within_their_formula_only(stand_ins, tmp_path):
    """An extra within-formula column reorders a formula's members within its own slots: each slot keeps a member of
    the formula it held, and a strong enough column puts its best member of the formula first"""
    run, _ = dumped_run(tmp_path, molecules())
    dump = replay_final.load(run)
    windows = dump.windows
    formula = dict(zip(windows["key"], windows["formula"]))
    octanol = formula[KEYS["CCCC(O)CCCC"]]
    m2 = windows[windows["molecule_id"] == "m2"]
    kept = m2[(m2["formula"] == octanol) & ~m2[["isomer_veto", "adduct_veto", "spectral_veto"]].astype(bool).any(axis=1)]
    target = kept.sort_values("place")["key"].iat[-1]  # the last unvetoed member of the formula in m2's window
    windows = windows.assign(boost=(windows["key"] == target).astype(float))
    dump = replay_final.Dump(dump.settings, windows, dump.placed, dump.molecules, dump.final, dump.records)
    base, tried = replay_final.replay_split(dump, SPLIT), replay_final.replay_split(dump, SPLIT, {"boost": 100.0})
    for molecule_id in base:
        assert [formula[key] for key in base[molecule_id]["reranked"]] == \
            [formula[key] for key in tried[molecule_id]["reranked"]]
    assert next(key for key in tried["m2"]["reranked"] if formula[key] == octanol) == target


def test_the_metric_reading_strips_guesses_and_reads_tautomers_as_the_metric_does(monkeypatch):
    """_dump_final marks a guess correct exactly where metric.score would: another SMILES of the answer, stripped of
    blanks, but not another structure; and notes a final list the metric would split otherwise"""
    monkeypatch.setattr(main, "CANDIDATES", [])
    monkeypatch.setattr(main, "_CANDIDATE_SPLIT", SPLIT)
    main.CANDIDATES.append({"split": SPLIT, "molecule_id": "a", "source": "molecule", "order": 0})
    main.CANDIDATES.append({"split": SPLIT, "molecule_id": "b", "source": "molecule", "order": 1})
    guesses = {"a": ["CCO", "OC(C)=O", " CC(O)=O"], "b": ["CCO;CC"]}
    memos = {name: {} for name in main.METRIC_MEMOS}
    main._dump_final(0, guesses, {"a": "CC(=O)O", "b": "CCO"}, {"a": "QTBSBXVTEAMEQO", "b": "LFQSCWFLJHTTHZ"}, memos)
    rows = pd.DataFrame(main.CANDIDATES)
    final = rows[(rows["source"] == "final") & (rows["molecule_id"] == "a")].sort_values("rank")
    assert final["correct"].tolist() == [False, True, True]
    molecule = rows[rows["source"] == "molecule"].set_index("molecule_id")
    assert final["metric_key"].iat[1] == molecule.loc["a", "answer_metric_key"] == "QTBSBXVTEAMEQO"
    assert molecule["parsed"].tolist() == [True, False]


def test_the_replay_reproduces_legacy_guesses_and_the_dump_leaves_them_as_they_were(monkeypatch, tmp_path):
    """Through main._legacy_guesses itself, with the real FPNet, PubChem and fragment re-rank: the guesses are the same
    with CANDIDATES collecting as without, and the replay of its rows gives them back"""
    models = ROOT / "data" / "external" / "casmi26-fold-safe-fpnet"
    if not all((models / name).is_file() for name in main.FPNET_CHECKPOINTS):
        pytest.skip(f"FPNet's checkpoints are not in {models}")
    monkeypatch.setattr(main, "PUBCHEM", True)
    monkeypatch.setattr(main, "FPNET", True)
    monkeypatch.setattr(main, "SIMULATORS", ())  # their runners install a Python 3.12 RDKit: Kaggle's notebooks only
    monkeypatch.setattr(main, "METRIC_DISTINCT", False)  # as _validate sets it (VALIDATION_DISTINCT)
    monkeypatch.setattr(main, "_CANDIDATE_SPLIT", SPLIT)
    genistein = {153.0182: 0.35, 215.0703: 1.0, 271.0601: 0.6}
    apigenin = {119.0491: 0.45, 153.0182: 1.0, 271.0601: 0.3}  # [M+H]+ at m/z 271.0601
    kaempferol = {153.0182: 0.5, 165.0182: 0.3, 287.0550: 1.0}  # [M+H]+ at m/z 287.0550
    train = pd.DataFrame([(GENISTEIN, "TZBJGXHYKVUXJN", "C15H10O5", "[M+H]+", 271.0601),
                          (KAEMPFEROL, "IYRMWMYZSQPJKC", "C15H10O6", "[M+H]+", 287.0550)],  # a match for each molecule:
                         columns=["normalized_smiles", "inchikey14", "molecular_formula", "adduct", "precursor_mz"]
                         ).astype(dict.fromkeys(main.CATEGORICAL_COLUMNS, "category"))  # no random fallback to draw
    spectra = pd.DataFrame({"molecule_id": ["m_0", "m_1"], "adduct": ["[M+H]+", "[M+H]+"],
                            "precursor_mz": [271.0601, 287.0550]})
    peaks = spectra.assign(ionization_mode="positive", collision_energy_ev=[[30.0], [30.0]],
                           instrument_type="ESI-QTOF",
                           ms2_mzs=[np.array(list(apigenin)), np.array(list(kaempferol))],
                           ms2_normalized_intensities=[np.array(list(apigenin.values())),
                                                       np.array(list(kaempferol.values()))])
    table = lambda found: __import__("pyarrow").table({"ms2_mzs": [list(spectrum) for spectrum in found],
                                                       "ms2_normalized_intensities": [list(spectrum.values())
                                                                                      for spectrum in found]})
    run = lambda: main._legacy_guesses(train, train.iloc[[0, 1]], spectra, main._vectors(table([apigenin, kaempferol])),
                                       partial(main._row_vectors, [table([genistein, kaempferol])]), peaks=peaks)
    monkeypatch.setattr(main, "CANDIDATES", None)
    plain = run()
    monkeypatch.setattr(main, "CANDIDATES", [{"split": SPLIT, "source": "settings", "settings": main._dump_settings()}])
    guesses = run()
    assert guesses == plain
    main.CANDIDATES.extend({"split": SPLIT, "molecule_id": molecule_id, "source": "final", "rank": rank,
                            "smiles": smiles} for molecule_id, found in guesses.items()
                           for rank, smiles in enumerate(found, 1))
    rows = pd.DataFrame(main.CANDIDATES)
    assert {"window", "placed", "molecule"} <= set(rows["source"])
    rows.to_parquet(tmp_path / "candidates.parquet", index=False)  # every kind of row the dump holds, as _validate saves
    rows = pd.read_parquet(tmp_path / "candidates.parquet")
    windows = rows[rows["source"] == "window"]
    assert len(windows) == windows.groupby("molecule_id")["place"].max().sum() and windows["weight"].notna().any()
    dump = replay_final.from_rows(rows, pd.DataFrame(columns=["split", "molecule", "reciprocal_rank"]))
    replayed = replay_final.replay_split(dump, SPLIT)
    assert {molecule_id: found["final"] for molecule_id, found in replayed.items()} == guesses
    recorded = replay_final._recorded(dump, SPLIT)
    for molecule_id, found in replayed.items():
        assert {step: found[step] for step in replay_final.STEPS} == \
            {step: recorded[molecule_id][step] for step in replay_final.STEPS}
