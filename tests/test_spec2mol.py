#!/usr/bin/env python3
"""main's spectrum-structure model over FPNet's fingerprint bits (SPEC2MOL): its network, its reading of a molecule's
spectra and its scores of pool structures, which the pool and tier lists weigh."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from casmi26 import pipeline as main

EXTERNAL = Path(parent_dir) / "data" / "external"
PROTON = 1.007276452321  # Da, what an [M+H]+ ion weighs more than its molecule
APIGENIN = ("KZNIFHPLKGYRTM", 270.0528)  # InChIKey14 and neutral monoisotopic mass
APIGENIN_SPECTRUM = [(153.0182, 1.0), (119.0491, 0.45), (271.0601, 0.3)]  # [M+H]+ fragments and intensities


def _checkpoint() -> Path:
    owner, slug, name = main.SPEC2MOL
    return EXTERNAL / slug / name


@pytest.fixture(scope="module")
def apigenin():
    """Apigenin's [M+H]+ spectrum as molecule m_0, as main reads a molecule's spectra"""
    if not _checkpoint().is_file():
        pytest.skip(f"{_checkpoint()} is not downloaded")
    return pd.DataFrame({"molecule_id": ["m_0"], "adduct": ["[M+H]+"], "precursor_mz": [APIGENIN[1] + PROTON],
                         "ionization_mode": ["positive"], "collision_energy_ev": [[30.0]],
                         "ms2_mzs": [np.array([mz for mz, _ in APIGENIN_SPECTRUM])],
                         "ms2_normalized_intensities": [np.array([level for _, level in APIGENIN_SPECTRUM])]})


def test_the_network_holds_the_released_weights(apigenin):
    """Every released tensor has its place in the network, and every parameter of the network is released"""
    import torch
    released = torch.load(_checkpoint(), map_location="cpu", weights_only=True)["model"]
    network = main._spec2mol()
    assert set(network.state_dict()) == set(released)
    assert all(torch.equal(network.state_dict()[name].cpu(), tensor) for name, tensor in released.items())


def test_a_molecule_reads_as_the_mean_of_its_spectra_and_skips_those_under_three_peaks(apigenin):
    """A molecule's query is the mean of its spectra's unit embeddings; a spectrum of fewer than three peaks is not
    read, and a molecule with none has no query"""
    twice = pd.concat([apigenin, apigenin.assign(collision_energy_ev=[[50.0]])], ignore_index=True)
    short = apigenin.assign(molecule_id="m_1", ms2_mzs=[np.array([153.0182, 119.0491])],
                            ms2_normalized_intensities=[np.array([1.0, 0.45])])
    queries = main._spec2mol_queries(pd.concat([twice, short], ignore_index=True))
    assert set(queries) == {"m_0"}
    one, other = (main._spec2mol_queries(twice.iloc[[row]])["m_0"] for row in range(2))
    assert queries["m_0"] == pytest.approx((one + other) / 2, abs=1e-5)
    assert np.linalg.norm(one) == pytest.approx(1.0, abs=1e-5)


def test_apigenin_s_own_fingerprint_is_among_its_window_s_best(apigenin):
    """Among the pool structures within 10 ppm of apigenin's mass, its own fingerprint scores among the five best"""
    if not (EXTERNAL / "casmi26-v2-pool" / "pool_fp.npy").is_file():
        pytest.skip(f"the pool is not in {EXTERNAL}")
    masses, keys, _, _, fingerprints = main._pool()
    start = np.searchsorted(masses, APIGENIN[1] * (1 - 1e-5))
    stop = np.searchsorted(masses, APIGENIN[1] * (1 + 1e-5), side="right")
    bits = np.unpackbits(np.asarray(fingerprints[start:stop]), axis=1)[:, :main.SPEC2MOL_BITS].astype(np.float32)
    scores = main._spec2mol_scores(main._spec2mol_queries(apigenin)["m_0"], bits)
    assert scores.shape == (stop - start,) and np.isfinite(scores).all()
    best = [str(key) for key in keys[start:stop][np.argsort(-scores, kind="stable")]]
    assert APIGENIN[0] in list(dict.fromkeys(best))[:5]
