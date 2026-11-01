"""Does a prior from Enveda's panel help the PubChem search? Panel benchmark PubChem candidates, leave-one-out prior.

For each of the 250 panel molecules, the PubChem candidates outside the pool (and the answer), as the benchmark's
quick start ranks them; MRR@25 with one guess per scored identity, for: the FPNet score's z alone, z + 0.25 x
documentation, and each with beta x z(prior), the prior being a candidate's best Morgan Tanimoto to the other 249
panel molecules. Only the top 400 by either base rule per molecule are fingerprinted.
"""
import glob, json, subprocess, sys, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdkit"], check=False)
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
T0 = time.time()

def find(name):
    return sorted(glob.glob("/kaggle/input/**/" + name, recursive=True), key=len)[0]

cand = pd.read_parquet(find("pubchem_candidates.parquet"))
cand = cand[np.isfinite(cand.fpnet_score)].copy()
cand["molecule"] = cand.molecule.astype(str)
off = np.load(find("pc_off.npy"), mmap_mode="r")
buf = np.load(find("pc_smiles.npy"), mmap_mode="r")
train = pd.read_parquet(find("train.parquet"), columns=["inchikey14", "normalized_smiles", "ingest_lib"])
panel = train[train.ingest_lib == "enveda-np-examples"].drop_duplicates("inchikey14")
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
pk, pf = [], []
for k, s in zip(panel.inchikey14, panel.normalized_smiles):
    m = Chem.MolFromSmiles(s)
    if m is not None:
        pk.append(k); pf.append(gen.GetFingerprint(m))
index = {k: i for i, k in enumerate(pk)}
print("panel", len(pk), "candidates", len(cand), f"{time.time() - T0:.0f}s", flush=True)

def smiles(row):
    a, b = int(off[row]), int(off[row + 1])
    return bytes(buf[a:b]).decode("ascii")

def z(x):
    s = x.std()
    return (x - x.mean()) / (s if s > 1e-9 else 1.0)

rules = {}
BETAS = (0.05, 0.1, 0.25, 0.5)
out = []
for n, (mol, g) in enumerate(cand.groupby("molecule", sort=False)):
    g = g[~g.in_pool | g.is_truth].copy()
    if g.empty:
        continue
    g["z"] = z(g.fpnet_score.to_numpy())
    g["doc"] = g.log_substances.fillna(0).to_numpy() + g.log_pubmed.fillna(0).to_numpy()
    g["zd"] = g.z + 0.25 * g.doc
    g["zp"] = g.z + 0.15 * (g.doc + 1.0 * (g.np_flags.fillna(0).to_numpy() != 0))  # the pipeline's channel score
    short = g.loc[g.z.nlargest(400).index.union(g.zd.nlargest(400).index).union(g.zp.nlargest(400).index)].copy()
    j = index.get(mol)
    pri = []
    for row in short.tier_row:
        m = Chem.MolFromSmiles(smiles(int(row)))
        if m is None:
            pri.append(np.nan); continue
        sims = np.array(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), pf))
        if j is not None:
            sims[j] = -1
        pri.append(sims.max())
    short["prior"] = pri
    p = short.prior.fillna(short.prior.mean()).to_numpy()
    short["pz"] = z(p)
    ident = np.where(short.scorer_key.astype(str) != "", short.scorer_key.astype(str), short.connectivity.astype(str))
    short["ident"] = ident
    res = {"molecule": mol, "truth_in_short": bool(short.is_truth.any())}
    for base in ("z", "zd", "zp"):
        for beta in (0.0,) + BETAS:
            s = short[base].to_numpy() + beta * short.pz.to_numpy()
            o = np.argsort(-s, kind="stable")
            first = ~pd.Series(short.ident.to_numpy()[o]).duplicated().to_numpy()
            truth = short.is_truth.to_numpy()[o][first]
            r = np.flatnonzero(truth)
            res[f"{base}_{beta}"] = 1.0 / (r[0] + 1) if len(r) and r[0] < 25 else 0.0
    out.append(res)
    if n % 25 == 0:
        print(n, mol, f"{time.time() - T0:.0f}s", flush=True)
r = pd.DataFrame(out)
summary = {c: round(float(r[c].sum() / 250), 4) for c in r.columns if c not in ("molecule", "truth_in_short")}
print(json.dumps(summary, indent=1))
for base in ("z", "zd", "zp"):
    b0 = r[f"{base}_0.0"]
    for beta in BETAS:
        d = r[f"{base}_{beta}"] - b0
        print(f"{base} + {beta} prior: {d.sum() / 250:+.4f} up {(d > 1e-12).sum()} down {(d < -1e-12).sum()}")
r.to_csv("pubchem_prior_per_molecule.csv", index=False)
json.dump(summary, open("pubchem_prior_summary.json", "w"), indent=1)
print(f"done {time.time() - T0:.0f}s")
