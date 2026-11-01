"""Patch of the frozen public pipeline (its cell 39, engine 1's lists): the panel prior in the v19 popularity re-rank.

Engine 1 keeps its 60 best candidates by its LightGBM score and reorders the pool ones by z(score) + 0.15 *
documentation, generated structures keeping their slots. The patch adds gamma * z(prior) to that order, the prior
being a candidate's best Morgan Tanimoto to the panel's natural products (pairs at Tanimoto >= 0.999 left out),
standardized over the list. gamma comes from CASMI_ENGINE1_PANEL_GAMMA and the SMILES from CASMI_PANEL_SMILES (set by
layers/pre_panel_env.py); gamma 0 or any error leaves engine 1 as published.
Evidence: the panel benchmark's main lists under the same rule, +0.0023 (2 up, 0 down) with other references kept,
+0.0000 (0 up, 1 down) with every reference hidden (docs/public-beams.md, beam E).
"""
from __future__ import annotations

OLD = "            f_ = z_ + POOLPOP_MU * np.where(isg_, 0.0, POOL_POP[np.maximum(pid_, 0)])\n"
NEW = ("            f_ = z_ + POOLPOP_MU * np.where(isg_, 0.0, POOL_POP[np.maximum(pid_, 0)])\n"
       "            f_ = f_ + _engine1_panel_term(smis)\n")
HELPER = '''
# ---- repository patch: the panel prior in engine 1's popularity re-rank ----
def _engine1_panel_term(smiles_list):
    import os as _o
    import numpy as _n
    zero = _n.zeros(len(smiles_list))
    try:
        gamma = float(_o.environ.get('CASMI_ENGINE1_PANEL_GAMMA', '0') or 0)
        path = _o.environ.get('CASMI_PANEL_SMILES', '')
        if gamma <= 0 or not path or len(smiles_list) < 2:
            return zero
        cache = globals().setdefault('_ENGINE1_PANEL', {})
        from rdkit import Chem as _C, DataStructs as _D
        from rdkit.Chem import rdFingerprintGenerator as _g
        if 'fps' not in cache:
            gen = _g.GetMorganGenerator(radius=2, fpSize=2048)
            cache['gen'] = gen
            cache['fps'] = [gen.GetFingerprint(m) for m in (_C.MolFromSmiles(l.strip()) for l in open(path)) if m is not None]
        gen, fps = cache['gen'], cache['fps']
        if not fps:
            return zero
        prior = _n.full(len(smiles_list), _n.nan)
        for i, s in enumerate(smiles_list):
            m = _C.MolFromSmiles(s)
            if m is None:
                continue
            sims = _n.asarray(_D.BulkTanimotoSimilarity(gen.GetFingerprint(m), fps))
            sims = sims[sims < 0.999]
            prior[i] = float(sims.max()) if len(sims) else 0.0
        ok = _n.isfinite(prior)
        if ok.sum() < 2 or float(prior[ok].std()) < 1e-9:
            return zero
        out = _n.zeros(len(smiles_list))
        out[ok] = (prior[ok] - prior[ok].mean()) / prior[ok].std()
        cache['lists'] = cache.get('lists', 0) + 1
        return gamma * out
    except Exception:
        return zero


'''


def apply(frozen: dict) -> dict:
    cells = frozen["cells"]
    index = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and OLD in "".join(c["source"]))
    source = "".join(cells[index]["source"])
    assert source.count(OLD) == 1, "engine 1's re-rank is not the one this patch was written for"
    patched = HELPER + source.replace(OLD, NEW)
    patched = patched.replace("print('errors', n_err, '| popularity re-ranked lists', n_pp)",
                              "print('errors', n_err, '| popularity re-ranked lists', n_pp, '| panel prior lists', "
                              "globals().get('_ENGINE1_PANEL', {}).get('lists', 0))")
    compile(patched, "frozen_cell_39", "exec")
    cells[index]["source"] = patched
    return frozen
