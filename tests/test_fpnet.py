#!/usr/bin/env python3
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import main
from main import TOP_K, _fpnet_merged, _fpnet_peaks

EXTERNAL = Path(parent_dir) / "data" / "external"  # the datasets as Kaggle mounts them
PROTON = 1.007276452321  # Da, what an [M+H]+ ion weighs more than its molecule
APIGENIN = ("KZNIFHPLKGYRTM", 270.0528)  # InChIKey14 and neutral monoisotopic mass
APIGENIN_SPECTRUM = [(153.0182, 1.0), (119.0491, 0.45), (271.0601, 0.3)]  # [M+H]+ fragments and intensities


def test_peaks_drop_those_past_the_precursor_and_under_a_thousandth():
    """FPNet reads peaks up to 2 past the precursor's m/z and from 0.1% of the base peak, by m/z, intensities
    square-rooted"""
    mz, intensities = _fpnet_peaks([300.0, 100.0, 150.0, 120.0], [0.5, 1.0, 0.0005, 0.25], 200.0)
    assert mz.tolist() == pytest.approx([100.0, 120.0])
    assert intensities.tolist() == pytest.approx([1.0, 0.5])


def test_peaks_keep_the_most_intense():
    """A query keeps its FPNET_PEAKS most intense peaks"""
    mz, intensities = _fpnet_peaks(np.arange(1, 201, dtype=float), np.arange(1, 201, dtype=float), 500.0)
    assert len(mz) == main.FPNET_PEAKS
    assert mz.min() == 41.0


def test_merged_spectra_keep_the_most_intense_of_near_duplicates():
    """Spectra merge relative to their base peaks; of peaks under 0.005 apart, the more intense stays"""
    mz, intensities = _fpnet_merged([([100.0, 200.0], [2.0, 4.0]), ([100.003, 300.0], [3.0, 3.0])])
    assert mz.tolist() == pytest.approx([100.003, 200.0, 300.0])
    assert intensities.tolist() == pytest.approx([1.0, 1.0, 1.0])


DOCUMENTED = [(f"C{'C' * i}O", f"DOCUMENTED{i:04d}") for i in range(TOP_K)]
FINGERPRINTED = [(f"N{'C' * i}N", f"PREDICTED{i:05d}") for i in range(TOP_K)]


def test_fusion_without_weight_keeps_the_pubchem_order(monkeypatch):
    """With FPNET_WEIGHT 0, the fused guesses are the PubChem guesses"""
    monkeypatch.setattr(main, "FPNET_WEIGHT", 0.0)
    assert main._fused(DOCUMENTED, FINGERPRINTED) == DOCUMENTED


def test_fusion_lifts_a_guess_both_rank_high():
    """A guess third in both lists outranks those first in only one"""
    both = ("CCCCO", "BOTH0000000000")
    fused = main._fused(DOCUMENTED[:2] + [both] + DOCUMENTED[2:], FINGERPRINTED[:2] + [both] + FINGERPRINTED[2:])
    assert fused[0] == both
    assert len(fused) == TOP_K
    assert len({key for _, key in fused}) == TOP_K


def test_fusion_alternates_equal_weights(monkeypatch):
    """At FPNET_WEIGHT 1, distinct lists interleave, the PubChem guess first on each tie"""
    monkeypatch.setattr(main, "FPNET_WEIGHT", 1.0)
    fused = main._fused(DOCUMENTED, FINGERPRINTED)
    assert fused[:4] == [DOCUMENTED[0], FINGERPRINTED[0], DOCUMENTED[1], FINGERPRINTED[1]]


@pytest.fixture(scope="module")
def fingerprinted():
    """main's FPNet guesses of apigenin's [M+H]+ spectrum, from the checkpoint and pool as Kaggle mounts them"""
    needed = [EXTERNAL / "casmi26-fold-safe-fpnet" / "fpnet_fold0.pt", EXTERNAL / "casmi26-v2-pool" / "pool_fp.npy",
              EXTERNAL / "casmi26-pubchem-popularity-prior" / "pool_lsid.npy"]
    if not all(path.is_file() for path in needed):
        pytest.skip(f"FPNet's checkpoint and pool are not in {EXTERNAL}")
    spectra = pd.DataFrame({"molecule_id": ["m_0"], "adduct": ["[M+H]+"], "precursor_mz": [APIGENIN[1] + PROTON]})
    peaks = spectra.assign(ionization_mode="positive", collision_energy_ev=[[30.0]],
                           ms2_mzs=[np.array([mz for mz, _ in APIGENIN_SPECTRUM])],
                           ms2_normalized_intensities=[np.array([level for _, level in APIGENIN_SPECTRUM])])
    return main._fingerprinted(spectra, peaks)["m_0"]


def test_fingerprinted_guesses_are_pool_structures_of_the_mass(fingerprinted):
    """FPNet ranks at most TOP_K pool structures of the molecule's mass, one per InChIKey14"""
    masses, keys, _, _, _ = main._pool()
    near = {str(key) for key, mass in zip(keys, masses) if abs(mass - APIGENIN[1]) <= APIGENIN[1] * 1e-5}
    found = [key for _, key in fingerprinted]
    assert 1 < len(found) <= TOP_K
    assert len(set(found)) == len(found)
    assert set(found) <= near


def test_fingerprinted_guesses_rank_apigenin_among_its_isomers(fingerprinted):
    """Apigenin's own fragments put it among FPNet's first five C15H10O5 guesses"""
    assert APIGENIN[0] in [key for _, key in fingerprinted][:5]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
