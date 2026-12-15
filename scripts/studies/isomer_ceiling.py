#!/usr/bin/env python3
"""How much a re-rank within formulas could still gain: from a CANDIDATE_DUMP run's window rows (place, fused score,
simulator scores, formula and place after the re-rank), per molecule whose answer is in its window, the answer's rank
within its formula by each scorer, and two ceilings: the best single scorer trusted per molecule, and any re-rank that
puts the answer in its formula's best slot. Usage: python3 scripts/studies/isomer_ceiling.py RUN_DIR [RUN_DIR ...]"""
import sys
import numpy as np, pandas as pd, pyarrow.parquet as pq

runs = sys.argv[1:]
rec = pd.concat([pd.read_parquet(f"{run}/molecules.parquet") for run in runs]).drop_duplicates(["split", "molecule"], keep="last")
rec["molecule"] = rec["molecule"].astype(str)
win = pd.concat([pq.read_table(f"{run}/candidates.parquet", filters=[("source", "=", "window")],
                               columns=["split", "molecule_id", "key", "place", "fused", "formula", "reranked", "sim0", "sim1"]).to_pandas()
                 for run in runs])
win["molecule_id"] = win["molecule_id"].astype(str)
for split, part in win.groupby("split"):
    r = rec[rec["split"] == split].set_index("molecule")
    rows = []
    for mid, w in part.groupby("molecule_id"):
        if mid not in r.index:
            continue
        answer, final = r.at[mid, "inchikey14"], r.at[mid, "reciprocal_rank"]
        hit = w[w["key"] == answer]
        if not len(hit):
            rows.append({"in_window": False, "final": final})
            continue
        formula = hit["formula"].iat[0]
        same = w[w["formula"] == formula]
        ranked = w.dropna(subset=["reranked"]).sort_values("reranked")
        top5 = ranked.head(5)
        slots = same["reranked"].dropna().sort_values()
        best_slot = slots.iloc[0] if len(slots) else np.nan
        def within(column, ascending):
            values = same.dropna(subset=[column])
            if len(values) < 2 or answer not in set(values["key"]):
                return np.nan
            return int((values.sort_values(column, ascending=ascending)["key"].tolist()).index(answer) + 1)
        ranks = {"fused": within("fused", False), "ice": within("sim0", False), "gl": within("sim1", False),
                 "actual": within("reranked", True)}
        rows.append({"in_window": True, "final": final, "members": len(same), "rivals_in_top5": int((top5["formula"] == formula).sum() - (answer in set(top5["key"]))),
                     "top5_other_formula": int((top5["formula"] != formula).sum()), **{f"rank_{k}": v for k, v in ranks.items()},
                     "best_slot_rr": 1.0 / best_slot if best_slot == best_slot and best_slot <= 25 else 0.0,
                     "oracle_scorer_rr": max(final, 1.0 / best_slot if best_slot == best_slot and best_slot <= 25 else 0.0)
                                         if any(v == 1 for v in ranks.values() if v == v) else final})
    t = pd.DataFrame(rows)
    inw = t[t["in_window"]]
    print(f"== {split}: n {len(t)}, answer in window {len(inw)} ({len(inw) / len(t):.2f}); MRR {t['final'].mean():.3f}")
    print(f"   formula has 1 member {(inw['members'] == 1).mean():.2f}; top 5 holds rivals of the answer's formula {(inw['rivals_in_top5'] > 0).mean():.2f}, other formulas {(inw['top5_other_formula'] > 0).mean():.2f}")
    for k in ("fused", "ice", "gl", "actual"):
        v = inw[f"rank_{k}"].dropna()
        print(f"   answer first within its formula by {k:6s}: {(v == 1).mean():.2f} of {len(v)}")
    gain_scorer = t["oracle_scorer_rr"].fillna(t["final"]).mean() - t["final"].mean()
    gain_slot = np.where(t["in_window"], np.maximum(t["best_slot_rr"].fillna(0), t["final"]), t["final"]).mean() - t["final"].mean()
    print(f"   ceiling, best single scorer per molecule: +{gain_scorer:.3f} MRR; any perfect re-rank within formulas: +{gain_slot:.3f} MRR")
