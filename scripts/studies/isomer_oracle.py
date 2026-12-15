#!/usr/bin/env python3
"""Oracle decomposition of a validation run's candidate dump (CANDIDATE_DUMP with the window rows): per split, MRR as is, with the isomers perfectly ordered (the answer first
among its formula's window members, formulas' order kept), with the formulas perfectly ordered (the answer's formula
first, its members' order kept), and where the misses are (answer outside the window: in the pool rows, the PubChem
rows, or in no row). Usage: oracle.py RUN"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
RUN = Path(__file__).resolve().parents[2] / "runs" / sys.argv[1]
mol = pd.read_parquet(RUN / "molecules.parquet")
for split in ["drecord", "np", "novel", "dnovel", "lowdoc", "outside", "doutside"]:
    t = pq.read_table(RUN / "candidates.parquet", filters=[("split", "=", split)],
                      columns=["molecule_id", "source", "key", "reranked", "formula", "fz", "rank", "sim0", "sim1", "fused"]).to_pandas()
    answers = mol[mol.split == split].set_index("molecule").inchikey14
    rows = []
    for mid, g in t.groupby("molecule_id"):
        a = answers.get(mid)
        if a is None:
            continue
        w = g[g.source == "window"].sort_values("reranked")
        keys = w.key.to_numpy()
        hit = np.flatnonzero(keys == a)
        r = dict(molecule=mid, n_window=len(w))
        if len(hit):
            p = hit[0]; f = w.formula.iloc[p]
            same = (w.formula.to_numpy() == f)
            first_same = np.flatnonzero(same)[0]
            r.update(place=p + 1, iso_place=first_same + 1, form_place=int(same[:p + 1].sum()),
                     n_iso=int(same.sum()), sims=bool(np.isfinite(w.sim0.iloc[p]) or np.isfinite(w.sim1.iloc[p])))
        else:
            r.update(place=np.inf, iso_place=np.inf, form_place=np.inf, n_iso=0, sims=False)
            r["in_pool"] = bool((g[g.source == "pool"].key == a).any())
            r["in_pubchem"] = bool((g[g.source.isin(["pubchem", "pubchem_fp"])].key == a).any())
        rows.append(r)
    d = pd.DataFrame(rows)
    rr = lambda p: np.where(p <= 25, 1.0 / p, 0.0)
    miss = d[~np.isfinite(d.place)]
    print(f"{split:9s} n {len(d):4d} MRR {rr(d.place).mean():.3f} | isomer oracle {rr(d.iso_place).mean():.3f} | "
          f"formula oracle {rr(d.form_place).mean():.3f} | in window {np.isfinite(d.place).mean():.2f} "
          f"(beyond 25 {(np.isfinite(d.place) & (d.place > 25)).mean():.2f}) | misses: in pool rows "
          f"{miss.get('in_pool', pd.Series(dtype=bool)).fillna(False).astype(bool).sum()}, in PubChem rows "
          f"{miss.get('in_pubchem', pd.Series(dtype=bool)).fillna(False).astype(bool).sum()}, of {len(miss)} | "
          f"answer simulated {d.sims.mean():.2f} | median isomers {np.median(d.n_iso[d.n_iso > 0]) if (d.n_iso > 0).any() else 0:.0f}")
