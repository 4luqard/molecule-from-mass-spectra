"""Where answers sit in the shipped ranking's candidate lists, by class: retrieval or ranking."""
import glob, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
CLASS = {"mnovel": "pool", "fnovel": "pool", "dnovel": "pool", "enovel": "pool", "novel": "pool (timsTOF)",
         "moutside": "pubchem", "foutside": "pubchem", "doutside": "pubchem", "eoutside": "pubchem", "outside": "pubchem (timsTOF)",
         "frecord": "library", "drecord": "library", "np": "library (timsTOF)", "lowdoc": "lowdoc (timsTOF)"}
runs = sorted(glob.glob("runs/20261108T*-dump"))
recs, cands = [], []
for run in runs:
    recs.append(pd.read_parquet(f"{run}/molecules.parquet"))
    c = f"{run}/candidates.parquet"
    if glob.glob(c):
        cands.append(pq.read_table(c, columns=["split", "molecule_id", "source", "key", "fz", "documentation"]).to_pandas())
rec = pd.concat(recs).drop_duplicates(["split", "molecule"], keep="last")
cand = pd.concat(cands)
cand["molecule_id"] = cand["molecule_id"].astype(str)
rec["molecule"] = rec["molecule"].astype(str)
print("records", len(rec), "candidate rows", len(cand), "sources", cand["source"].value_counts().to_dict())
bins = [0, 1, 5, 25, 60, 300, 10**9]
labels = ["1", "2-5", "6-25", "26-60", "61-300", "beyond"]
for split in [s for s in CLASS if s in set(rec["split"])]:
    r = rec[rec["split"] == split].set_index("molecule")
    c = cand[cand["split"] == split]
    out = {}
    for source, scorer in (("pool", "fz"), ("pubchem_fp", "fz"), ("pubchem", "documentation")):
        s = c[c["source"] == source]
        ranks = []
        for mid, part in s.groupby("molecule_id"):
            if mid not in r.index: continue
            answer = r.at[mid, "inchikey14"]
            order = part.sort_values(scorer, ascending=False)["key"].tolist()
            ranks.append(order.index(answer) + 1 if answer in order else 10**8)
        if ranks:
            hist = pd.cut(pd.Series(ranks), bins=bins + [10**9 + 1], labels=labels + ["absent"], right=True).value_counts(normalize=True)
            out[source] = " ".join(f"{k}:{hist.get(k, 0):.2f}" for k in labels + ["absent"])
    final = r["reciprocal_rank"]
    print(f"== {split:9s} [{CLASS[split]}] n {len(r)}  MRR {final.mean():.3f}  first {(final == 1).mean():.2f}  not in 25 {(final == 0).mean():.2f}")
    for source, line in out.items():
        print(f"     answer by {source:10s} {line}")
