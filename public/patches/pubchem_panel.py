"""Patch of the frozen public pipeline (its cell 34, the PubChem-only channel): a prior from Enveda's panel in the
order of the channel's candidates.

The channel scores each PubChem candidate by sc = z(f.z) + 0.15 * documentation and lists the best 25 outside the
pool. The patch sorts them by sc + gamma * z(prior) instead, the prior being a candidate's best Morgan Tanimoto
(radius 2, 2,048 bits) to the panel's natural products (pairs at Tanimoto >= 0.999 left out), standardized over
the same candidates as f.z. Every stored score, the promotion gate's included, stays the channel's own sc. gamma
and the panel's SMILES come from the environment (CASMI_PANEL_GAMMA, CASMI_PANEL_SMILES), set by the notebook's
pre-pipeline cell; gamma 0 or any error leaves the channel exactly as published.
Evidence: the panel benchmark's PubChem search, z + 0.15 * (documentation + NP) 0.9565 -> 0.9620 at gamma 0.1
(6 up, 1 down); z alone 0.5115 -> 0.5643 (docs/public-beams.md).
"""
from __future__ import annotations

import ast
import json

SCORE_LINE = "    sc = zf + _lam * pop[idx]\n    order = np.argsort(-sc, kind='stable')\n"
PATCHED_LINE = ("    sc = zf + _lam * pop[idx]\n"
                "    order = np.argsort(-(sc + _panel_term([smis[i] for i in idx], mid)), kind='stable')\n")
WRITE_LINE = "open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH)"
PANEL_PATCH = '''

# ---- repository patch: a prior from Enveda's panel of timsTOF natural products in the channel's order ----
import os as _p_os
import numpy as _p_np
_PANEL_GAMMA = float(_p_os.environ.get('CASMI_PANEL_GAMMA', '0') or 0)
_PANEL_PATH = _p_os.environ.get('CASMI_PANEL_SMILES', '')
_PANEL = {}


def _panel_term(smiles_list, mid=None):
    """gamma * z(best Tanimoto to the panel) over the channel's scored candidates; zeros when off or on any error."""
    n = len(smiles_list)
    zero = _p_np.zeros(n, _p_np.float64)
    try:
        if _PANEL_GAMMA <= 0 or not _PANEL_PATH or n < 2:
            return zero
        if 'fps' not in _PANEL:
            from rdkit import Chem as _Chem, DataStructs as _DS, RDLogger as _RL
            from rdkit.Chem import rdFingerprintGenerator as _rfg
            _RL.DisableLog('rdApp.*')
            gen = _rfg.GetMorganGenerator(radius=2, fpSize=2048)
            fps = []
            for line in open(_PANEL_PATH):
                m = _Chem.MolFromSmiles(line.strip())
                if m is not None:
                    fps.append(gen.GetFingerprint(m))
            _PANEL.update(fps=fps, gen=gen, Chem=_Chem, DS=_DS)
        fps, gen, Chem, DS = _PANEL['fps'], _PANEL['gen'], _PANEL['Chem'], _PANEL['DS']
        if not fps:
            return zero
        prior = _p_np.full(n, _p_np.nan)
        for i, s in enumerate(smiles_list):
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            sims = _p_np.asarray(DS.BulkTanimotoSimilarity(gen.GetFingerprint(m), fps))
            sims = sims[sims < 0.999]
            prior[i] = float(sims.max()) if len(sims) else 0.0
        ok = _p_np.isfinite(prior)
        if ok.sum() < 2 or float(prior[ok].std()) < 1e-9:
            return zero
        z = _p_np.zeros(n, _p_np.float64)
        z[ok] = (prior[ok] - prior[ok].mean()) / prior[ok].std()
        try:
            with open('/kaggle/working/ours_panel_term.log', 'a') as f:
                f.write(f"{mid}\\t{n}\\t{int(ok.sum())}\\t{float(prior[ok].mean()):.4f}\\n")
        except Exception:
            pass
        return _PANEL_GAMMA * z
    except Exception:
        return zero
'''


def patch_cell(source: str) -> str:
    """The frozen cell 34 source with V17_PATCH's order using the panel term and PANEL_PATCH appended to the module."""
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id == "V17_PATCH")
    value = node.value.value
    assert value.count(SCORE_LINE) == 1, "the channel's scoring lines are not the ones this patch was written for"
    new_value = value.replace(SCORE_LINE, PATCHED_LINE)
    lines = source.splitlines(keepends=True)
    start, end = node.lineno - 1, node.end_lineno  # the assignment's lines
    assert source.count(WRITE_LINE) == 1, "the module is not written the way this patch expects"
    patched = "".join(lines[:start]) + f"V17_PATCH = {new_value!r}\nPANEL_PATCH = {PANEL_PATCH!r}\n" + "".join(lines[end:])
    patched = patched.replace(WRITE_LINE, "open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH + PANEL_PATCH)")
    compile(patched, "frozen_cell_34", "exec")
    return patched


def apply(frozen: dict) -> dict:
    """The frozen notebook (parsed JSON) with cell 34 patched."""
    cells = frozen["cells"]
    index = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and "V17_PATCH = " in "".join(c["source"])
                 and "probe_core2" in "".join(c["source"]))
    source = "".join(cells[index]["source"])
    cells[index]["source"] = patch_cell(source)
    return frozen
