"""EXTERNAL_LIBRARY: public spectra outside train joining the library."""
import numpy as np
import pandas as pd

from casmi26 import pipeline as main


def _library(directory):
    meta = pd.DataFrame({
        "inchikey14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD", "EEEEEEEEEEEEEE"],
        "normalized_smiles": ["CCO", "CCN", "C[N+](C)(C)C", "CCC", "CCCl"],
        "adduct": ["[M+H]+", "[M+H-H2O]+", "[M]+", "[M+Na]+", "[M+H]+"],
        "ionization_mode": ["positive"] * 5, "instrument_type": ["LC-ESI-Orbitrap"] * 5,
        "precursor_mz": [47.05, 28.04, 74.10, 67.05, 65.02],
        "formula": ["C2H6O", "C2H7N", "[C4H12N]+", "C3H8", "C2H5Cl"]})
    meta.to_parquet(directory / "ext_meta.parquet")
    mz = np.zeros((5, 4), np.float32)
    level = np.zeros((5, 4), np.float32)
    mz[0, :3], level[0, :3] = [45.0, 29.0, 31.0], [2.0, 4.0, 1.0]
    mz[1, :1], level[1, :1] = [28.0], [5.0]
    mz[2, :1], level[2, :1] = [58.0], [1.0]
    mz[3, :2], level[3, :2] = [43.0, 29.0], [3.0, 3.0]
    np.save(directory / "ext_mz.npy", mz)
    np.save(directory / "ext_in.npy", level)  # E has no peak


def test_leaves_out_elements_train_lacks(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "EXTERNAL_PPM", None)
    monkeypatch.setattr(main, "EXTERNAL_CONFLICTS", None)
    _library(tmp_path)
    meta = pd.read_parquet(tmp_path / "ext_meta.parquet")
    meta.loc[0, "formula"] = "C10H10Fe"  # ferrocene: no train mass for iron
    meta.to_parquet(tmp_path / "ext_meta.parquet")
    monkeypatch.setattr(main, "_dataset_dir", lambda owner, slug: tmp_path)
    monkeypatch.setattr(main, "EXTERNAL_LIBRARY", (("owner", "lib"),))
    frame = main._external_library()
    assert "AAAAAAAAAAAAAA" not in set(frame["inchikey14"])
    assert all(np.isfinite(main._formula_mass(formula)) for formula in frame["molecular_formula"])


def test_reads_singly_charged_spectra_of_a_test_adduct(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "EXTERNAL_PPM", None)
    monkeypatch.setattr(main, "EXTERNAL_CONFLICTS", None)
    _library(tmp_path)
    monkeypatch.setattr(main, "_dataset_dir", lambda owner, slug: tmp_path)
    monkeypatch.setattr(main, "EXTERNAL_LIBRARY", (("owner", "lib"),))
    frame = main._external_library()
    assert list(frame["inchikey14"]) == ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "DDDDDDDDDDDDDD"]  # [M]+ charged, E peakless
    assert list(frame["adduct"]) == ["[M+H]+", "[M-H2O+H]+", "[M+Na]+"]  # its spelling read as train's
    first = frame.iloc[0]
    assert first["ms2_mzs"] == [29.0, 31.0, 45.0]  # sorted by m/z
    assert first["ms2_normalized_intensities"] == [1.0, 0.25, 0.5]  # relative to the base peak
    assert set(main.TRAIN_COLUMNS) <= set(frame.columns) and set(main.FPNET_COLUMNS) <= set(frame.columns)
    assert (frame["ingest_lib"] == "external-lib").all()


def test_a_precursor_no_ion_of_its_structure_explains_is_caught():
    mass = main._formula_mass("C2H6O")  # ethanol, 46.0419
    proton, sodium, electron = main.MONOISOTOPIC_MASSES["H"], main.MONOISOTOPIC_MASSES["Na"], main.ELECTRON_MASS
    precursors = np.array([mass + proton - electron, mass + sodium - electron, 2 * mass + proton - electron,
                           mass - proton + electron, (mass + proton - electron) * (1 + 100e-6), mass + 14.0])
    positive = np.array([True, True, True, False, True, True])
    explained = main._explained(np.array(["C2H6O"] * 6), precursors, positive, 20.0)
    assert list(explained) == [True, True, True, True, False, False]  # [M+H]+, [M+Na]+, [2M+H]+, [M-H]-; 100 ppm off; +14


def test_a_conflicting_copy_listed_is_left_out(tmp_path, monkeypatch):
    _library(tmp_path)
    pd.DataFrame({"dataset": ["lib"], "external_row": [1]}).to_parquet(tmp_path / "conflicts.parquet")
    monkeypatch.setattr(main, "_dataset_dir", lambda owner, slug: tmp_path)
    monkeypatch.setattr(main, "EXTERNAL_LIBRARY", (("owner", "lib"),))
    monkeypatch.setattr(main, "EXTERNAL_PPM", None)
    monkeypatch.setattr(main, "EXTERNAL_CONFLICTS", ("owner", "conflicts", "conflicts.parquet"))
    frame = main._external_library()
    assert "BBBBBBBBBBBBBB" not in set(frame["inchikey14"]) and list(frame["external_row"]) == [0, 3]


def test_an_external_match_leads_the_guesses_once(monkeypatch):
    monkeypatch.setattr(main, "PUBCHEM_BELOW", 1.01)
    monkeypatch.setattr(main, "PUBCHEM_PLACEMENT", "confident")
    placed = main._documented_placed(["LIB"], [("LIB", "KLIB", 0.95)], [("DOC", "KDOC"), ("TWIN", "KEXT")], {"KLIB"},
                                     [("EXT", "KEXT")])
    assert placed == ["EXT", "DOC", "LIB"]  # it leads; the train match yields as any does; its key is placed once
