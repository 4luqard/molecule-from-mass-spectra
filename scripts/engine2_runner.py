#!/usr/bin/env python3
"""Ranks each query molecule's candidates with the public Engine 2 and writes its lists, for main to fuse by reciprocal
rank as it fuses scripts/v4b_runner.py's.

Engine 2 is megayak's "two-ranker engine, BIO + AFIX" on prvsiyan's analog-propagation pipeline, ported from the public
notebook's casmi_engine.py and eng_runner.py (prvsiyan's pv.py and pv_fp.py in engine2_pv.py): library -> candidate
pool (COCONUT, ChEBI + LIPID MAPS, PubChemLite CC0, train) -> index -> per-molecule channels -> MetFrag-lite ->
features -> HistGB rankers fitted at run time on public rows -> blended scores -> of the 80 best, the first 40 distinct
metric identities. Each molecule's list equals the original's; only the order of work differs, for the budget: rankers
first, then chunks of molecules through every stage (lists written after each), the serial candidate loops in the
worker pool. Files resolve inside the --assets directories by the original's find() (the shortest match); fp_bits.npy
is the one beside coco_fp.npy, as its runner takes it.

Credits: megayak (the engine, casmi26-simulated-ranker-rows), prvsiyan (the pipeline, the formula-mass fix,
casmi26-fp-models-v2, casmi26-ranker-features, coconut-casmi26-candidates, chebi-lipidmaps-casmi26 as the source names
the block it reads from sergiomalv/casmi-chebi-lmsd-structures), franciscoangulo (casmi26-pubchemlite-cc0-candidate-
fingerprints; idea guhongbin/casmi26-v447-pubchemlite, block as in ahmedberatozer/casmi26-v14-pubchemlite),
ghazarosbarseghyan91 (seed bags); the datasets as in dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets
(licences in its ATTRIBUTION.md).

Usage: python3 engine2_runner.py --assets DIR [--assets DIR ...] --spectra SPECTRA.parquet --train TRAIN.parquet
                                 --out LISTS.parquet [--work DIR] [--device cpu|cuda] [--budget SECONDS]
                                 [--molecules N] [--workers N] [--chunk N]
Writes LISTS.parquet (molecule_id, rank, smiles, key, score), LISTS.json (a summary) and LISTS.features.json (the
ranker features' train and test statistics).
"""
import argparse
import glob
import json
import os
import pickle
import re as _re
import resource
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # as the engine sets it, before numpy loads
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

STARTED = time.time()
pv = CFG = None  # scripts/engine2_pv.py and its CFG, imported by main() once NUMBA_CACHE_DIR is set
ASSETS = []  # the directories find() searches
TIMING = {}  # seconds by stage
COLUMNS = ["molecule_id", "rank", "smiles", "key", "score"]

# ---------------------------------------------------------------------------------------------
# casmi_engine.py (megayak), as published unless marked CHANGED
# ---------------------------------------------------------------------------------------------
_MONO = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, S=31.97207100, P=30.97376163,
             Cl=34.96885268, Br=78.9183371, F=18.99840322, I=126.904473, Si=27.9769265325, Se=79.9165213,
             Na=22.9897692809, K=38.96370668, B=11.0093054, As=74.9215965, Fe=55.9349375, D=2.0141017778)
_TOK = _re.compile(r"([A-Z][a-z]?)(\d*)")


def formula_mass(f):
    """ADDED: neutral monoisotopic mass by arithmetic on molecular_formula (prvsiyan fix; immune to
    riken's 0.005 Da precursor precision and gnps adduct mislabels). NaN if an element is untabulated."""
    if not isinstance(f, str) or not f: return np.nan
    m = 0.0
    for el, n in _TOK.findall(f):
        if el not in _MONO: return np.nan
        m += _MONO[el] * (int(n) if n else 1)
    return m

POOL = None


class RANK:
    W_A = (0.35, 0.55)      # weight on class-1 simulation rows; two priors averaged
    SEEDS = (0, 1, 2, 3, 4, 5)  # 6-seed bag (ghazarosbarseghyan91 v14 seeds)
    GBM = dict(max_depth=6, max_iter=500, learning_rate=0.03, min_samples_leaf=80, l2_regularization=1.0)


def find(name):
    for root in ASSETS:  # CHANGED: the --assets directories, not all of /kaggle/input
        hits = glob.glob(os.path.join(root, "**", name), recursive=True)
        if hits: return sorted(hits, key=len)[0]
    raise FileNotFoundError(name)


def log(msg):
    print(f"[{time.time() - STARTED:8.1f} s] engine2: {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# library
# ---------------------------------------------------------------------------------------------
def load_library(path):
    """Row group by row group, peaks straight to float32: peak RAM stays near the final ~3.5 GB."""
    f = pq.ParquetFile(path)
    n_rows = f.metadata.num_rows
    npk = 0
    for i in range(f.num_row_groups):
        c = f.read_row_group(i, columns=["ms2_mzs"]).column(0).combine_chunks()
        npk += len(c.values)
    off = np.zeros(n_rows + 1, np.int64)
    allmz = np.empty(npk, np.float32); allin = np.empty(npk, np.float32)
    prec, add, pol, ik, smi = [], [], [], [], []
    fo, tims = [], []
    r0 = p0 = 0
    for i in range(f.num_row_groups):
        t = f.read_row_group(i, columns=["inchikey14", "normalized_smiles", "adduct", "precursor_mz", "ionization_mode",
                                         "ms2_mzs", "ms2_normalized_intensities", "molecular_formula", "instrument_type"])
        mzc = t.column("ms2_mzs").combine_chunks(); itc = t.column("ms2_normalized_intensities").combine_chunks()
        o = mzc.offsets.to_numpy().astype(np.int64)
        n = len(o) - 1; k = int(o[-1] - o[0])
        allmz[p0:p0 + k] = mzc.values.to_numpy(zero_copy_only=False)[o[0]:o[-1]]
        allin[p0:p0 + k] = itc.values.to_numpy(zero_copy_only=False)[o[0]:o[-1]]
        off[r0 + 1:r0 + n + 1] = p0 + (o[1:] - o[0])
        prec.append(t.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64))
        add += t.column("adduct").cast(pa.string()).to_pylist()
        pol.append(np.array(t.column("ionization_mode").cast(pa.string()).to_pylist(), dtype=object) == "positive")
        ik += t.column("inchikey14").cast(pa.string()).to_pylist()
        smi += t.column("normalized_smiles").cast(pa.string()).to_pylist()
        fo += t.column("molecular_formula").cast(pa.string()).to_pylist()
        tims.append(np.array([isinstance(x, str) and x.lower().replace("-", "").replace(" ", "") == "timstof"
                              for x in t.column("instrument_type").cast(pa.string()).to_pylist()]))
        r0 += n; p0 += k
        del t, mzc, itc
    prec = np.concatenate(prec); add = np.asarray(add, dtype=object)
    pol = np.where(np.concatenate(pol), 1, -1).astype(np.int8)
    nmp = pv.neutral_mass(prec, add)
    _fm = {x: formula_mass(x) for x in set(v for v in fo if isinstance(v, str))}
    nmf = np.array([_fm.get(x, np.nan) if isinstance(x, str) else np.nan for x in fo])
    nm = np.where(np.isfinite(nmf), nmf, nmp)
    tims = np.concatenate(tims)
    log(f"library mass index: formula {np.isfinite(nmf).mean():.1%}, timsTOF rows {tims.mean():.1%}")
    del fo
    return dict(off=off, mz=allmz, it=allin, prec=prec, nm=nm, pol=pol, tims=tims,
                ik=np.asarray(ik, dtype=object), smi=np.asarray(smi, dtype=object))


# ---------------------------------------------------------------------------------------------
# candidate pool = COCONUT (prvsiyan fingerprints) U training structures (fingerprinted here)
# (_fp_init, fp_and_mass and canon_key are in engine2_pv.py, for the worker pool)
# ---------------------------------------------------------------------------------------------
def build_pool(L, mp):
    d = os.path.dirname(find("coco_fp.npy"))
    cm = pickle.load(open(os.path.join(d, "coco_meta.pkl"), "rb"))
    co_fp = np.load(os.path.join(d, "coco_fp.npy")); co_mass = np.load(os.path.join(d, "coco_mass.npy"))
    co_keys = np.asarray(cm["keys"], dtype=object); co_smi = np.asarray(cm["smiles"], dtype=object)
    # ADDED: ChEBI + LIPID MAPS (prvsiyan/chebi-lipidmaps-casmi26), same 6,930-bit packed fingerprints
    bd = os.path.dirname(find(os.path.join("casmi-chebi-lmsd-structures", "bio_fp.npy"))); bm = pickle.load(open(os.path.join(bd, "bio_meta.pkl"), "rb"))
    bkeys = np.asarray(bm["keys"], dtype=object); bnew = ~pd.Series(bkeys).isin(set(co_keys)).values
    co_fp = np.vstack([co_fp, np.load(os.path.join(bd, "bio_fp.npy"))[bnew]])
    co_mass = np.concatenate([co_mass, np.load(os.path.join(bd, "bio_mass.npy"))[bnew]])
    co_keys = np.concatenate([co_keys, bkeys[bnew]])
    co_smi = np.concatenate([co_smi, np.asarray(bm["smiles"], dtype=object)[bnew]])
    log(f"+ ChEBI/LIPID MAPS {int(bnew.sum()):,} new structures")
    # PubChemLite CC0 candidates (idea: guhongbin/casmi26-v447-pubchemlite; block as in ahmedberatozer/casmi26-v14-pubchemlite;
    # data: franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints, copied into the attributed v4g assets).
    # New arrays are built first and swapped in only if every step succeeds; any failure keeps the previous pool.
    try:
        pcd = os.path.dirname(find(os.path.join("casmi26-pubchemlite-cc0-candidate-fingerprints", "pubchemlite_fp.npy")))
        pcm = pickle.load(open(os.path.join(pcd, "pubchemlite_meta.pkl"), "rb"))
        pckeys = np.asarray(pcm["keys"], dtype=object)
        pcnew = ~pd.Series(pckeys).isin(set(co_keys)).values
        _fp = np.vstack([co_fp, np.load(os.path.join(pcd, "pubchemlite_fp.npy"))[pcnew]])
        _ms = np.concatenate([co_mass, np.load(os.path.join(pcd, "pubchemlite_mass.npy"))[pcnew]])
        _ks = np.concatenate([co_keys, pckeys[pcnew]])
        _sm = np.concatenate([co_smi, np.asarray(pcm["smiles"], dtype=object)[pcnew]])
        assert len(_fp) == len(_ms) == len(_ks) == len(_sm), (len(_fp), len(_ms), len(_ks), len(_sm))
        co_fp, co_mass, co_keys, co_smi = _fp, _ms, _ks, _sm
        log(f"+ PubChemLite CC0 {int(pcnew.sum()):,} new structures")
    except Exception as _pe:
        log(f"PubChemLite CC0 skipped: {_pe!r}")
    tr = pd.DataFrame({"ik": L["ik"], "smi": L["smi"]}).dropna().drop_duplicates("ik")
    tr = tr[~tr.ik.isin(set(co_keys))]
    log(f"COCONUT {len(co_keys):,}; training structures to fingerprint {len(tr):,}")
    res = list(mp.map(pv.fp_and_mass, list(tr.smi), chunksize=500))  # CHANGED: the runner's worker pool
    ok = np.array([r is not None for r in res])
    tr_fp = np.stack([r[0] for r in res if r is not None]); tr_mass = np.array([r[1] for r in res if r is not None])
    fp = np.vstack([co_fp, tr_fp]); mass = np.concatenate([co_mass, tr_mass])
    keys = np.concatenate([co_keys, tr.ik.values[ok]]); smis = np.concatenate([co_smi, tr.smi.values[ok]])
    good = np.isfinite(mass)
    o = np.argsort(np.where(good, mass, 1e18), kind="mergesort")[: good.sum()]
    P = dict(fp=fp[o], mass=mass[o], keys=keys[o], smiles=smis[o])
    P["k2i"] = pd.Series(np.arange(len(o)), index=P["keys"]); P["k2i"] = P["k2i"][~P["k2i"].index.duplicated()]
    log(f"pool {len(o):,} structures")
    return P


def pool_fps(idx):
    return np.unpackbits(np.asarray(POOL["fp"][np.asarray(idx, np.int64)]), axis=1)[:, :6930]


def pool_window(t, ppm):
    a = np.searchsorted(POOL["mass"], t * (1 - ppm / 1e6), "left")
    b = np.searchsorted(POOL["mass"], t * (1 + ppm / 1e6), "right")
    return np.arange(a, b)


# ---------------------------------------------------------------------------------------------
# index: neutral-mass sorted library rows + cleaned representatives (all / positive / negative)
# ---------------------------------------------------------------------------------------------
def _reps(L, rows):
    npk = np.diff(L["off"])[rows]
    df = pd.DataFrame({"row": rows, "p": L["row_p"][rows], "npk": npk, "tims": L["tims"][rows]})
    # ADDED: prefer the test instrument (timsTOF) representative, then the richest spectrum
    df = df.sort_values(["p", "tims", "npk", "row"], ascending=[True, False, False, True]).drop_duplicates("p")
    rep = df.row.values; rep_nm = L["nm"][rep]
    o = np.argsort(rep_nm, kind="mergesort"); rep = rep[o]
    roff, rmz, rit = pv.clean_store(rep, L["off"], L["mz"], L["it"], CFG.INT_FLOOR, CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT)
    return dict(rep=rep, rep_p=L["row_p"][rep], rep_nm=L["nm"][rep], roff=roff, rmz=rmz, rit=rit)


def build_index(L):
    ok = np.isfinite(L["nm"]) & (L["row_p"] >= 0)
    rows = np.where(ok)[0]
    o = np.argsort(L["nm"][rows], kind="mergesort")
    I = dict(lib_rows=rows[o], lib_nm=L["nm"][rows[o]])
    I["all"] = _reps(L, rows)
    I["pos"] = _reps(L, rows[L["pol"][rows] == 1])
    I["neg"] = _reps(L, rows[L["pol"][rows] == -1])
    log(f"index: {len(rows):,} library rows; representatives {len(I['all']['rep']):,}")
    return I


# ---------------------------------------------------------------------------------------------
# per-molecule channels (identical to e02_channels.molecule_channels)
# ---------------------------------------------------------------------------------------------
def clean(mz, it):
    return pv._clean(np.asarray(mz, np.float32), np.asarray(it, np.float32),
                     CFG.INT_FLOOR, CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT)


def analog_search(R, Q, target):
    lo = np.searchsorted(R["rep_nm"], target - CFG.ANALOG_WIN, "left")
    hi = np.searchsorted(R["rep_nm"], target + CFG.ANALOG_WIN, "right")
    asim = np.zeros(hi - lo, np.float32)
    if hi > lo and Q:
        shift = (target - R["rep_nm"][lo:hi]).astype(np.float32)
        for qm, qp in Q:
            asim = np.maximum(asim, pv.search_shift_pre(qm, qp, lo, hi, R["roff"], R["rmz"], R["rit"], CFG.MZ_TOL, shift))
    return R["rep_p"][lo:hi], asim


def top_analogs(p, s):
    if len(p) == 0: return []
    df = pd.DataFrame({"p": p, "s": s}).groupby("p", sort=False).s.max().sort_values(ascending=False, kind="mergesort")
    return list(zip(df.index[:CFG.N_ANALOG].astype(int), df.values[:CFG.N_ANALOG].astype(float)))


def molecule_channels(L, I, specs, precs, pols, target):
    Q = [clean(a, b) for a, b in specs]
    keep = [i for i, (a, _) in enumerate(Q) if len(a)]
    Q = [Q[i] for i in keep]; precs = np.asarray(precs)[keep]; pols = np.asarray(pols)[keep]
    tol = target * CFG.PPM_WIN / 1e6
    lo = np.searchsorted(I["lib_nm"], target - tol, "left"); hi = np.searchsorted(I["lib_nm"], target + tol, "right")
    crow = I["lib_rows"][lo:hi]
    u, inv = np.unique(L["row_p"][crow], return_inverse=True)
    M = np.zeros((max(len(Q), 1), len(u)), np.float32); MS = np.zeros_like(M)
    for j, (qm, qp) in enumerate(Q):
        if len(crow) == 0: break
        s = pv.search(qm, qp, crow, L["off"], L["mz"], L["it"], CFG.MZ_TOL, CFG.INT_FLOOR, CFG.MAX_PEAKS,
                      CFG.INT_POWER, CFG.ENT_WEIGHT)
        np.maximum.at(M[j], inv, s)
        sh = (precs[j] - L["prec"][crow]).astype(np.float32)
        s2 = pv.search_shift_rows(qm, qp, crow, L["off"], L["mz"], L["it"], CFG.MZ_TOL, CFG.INT_FLOOR, CFG.MAX_PEAKS,
                                  CFG.INT_POWER, CFG.ENT_WEIGHT, sh)
        np.maximum.at(MS[j], inv, s2)
    cnt = np.bincount(inv, minlength=len(u)).astype(np.float32)
    z = np.zeros(0, np.float32)
    lib = (u, M.max(0) if len(u) else z, M.mean(0) if len(u) else z, MS.max(0) if len(u) else z, cnt)
    p, s = analog_search(I["all"], Q, target)
    ana = top_analogs(p, s)
    ps, ss = [], []
    for sign, name in ((1, "pos"), (-1, "neg")):
        QQ = [q for q, pl in zip(Q, pols) if pl == sign]
        if QQ:
            p, s = analog_search(I[name], QQ, target); ps.append(p); ss.append(s)
    anapol = top_analogs(np.concatenate(ps), np.concatenate(ss)) if ps else []
    return lib, ana, anapol


def parse_ce(v):
    try:
        a = np.abs(np.atleast_1d(np.asarray(v, float)))
        return float(a.mean()) if len(a) else 25.0
    except Exception:
        return 25.0


# ---------------------------------------------------------------------------------------------
# ranking features: prvsiyan's 31 + our blocks (identical to e05_rank.py BLOCKS)
# ---------------------------------------------------------------------------------------------
def _rel(v):
    v = np.asarray(v, np.float32)
    return [v, pv._rank_norm(v).astype(np.float32), v - (v.max() if len(v) else 0.0)]


def _analog_feats(cfp, ana):
    nc = len(cfp)
    if not ana: return np.zeros((nc, 5), np.float32)
    afp = pool_fps([p for p, _ in ana]).astype(np.float32); cf = cfp.astype(np.float32)
    inter = cf @ afp.T
    tan = inter / (cf.sum(1)[:, None] + afp.sum(1)[None, :] - inter + 1e-9)
    w = np.clip(np.array([s for _, s in ana], np.float32), 0, None)
    ap = (tan * (w ** 3)[None, :]).max(1)
    ap6 = (tan * (w ** 6)[None, :]).max(1)
    return np.column_stack(_rel(ap) + [ap6, np.full(nc, w[0])]).astype(np.float32)


def blk_base(r, cfp):
    ana = r["ana"]
    afp = pool_fps([p for p, _ in ana]) if ana else None
    sims = np.array([s for _, s in ana], np.float32)
    return pv.rank_features(cfp, r["lib"], afp, sims, r["zlog"], r["frag"])


def blk_mass(r, cfp):
    ppm = (POOL["mass"][r["cand"]] - r["target"]) / r["target"] * 1e6
    return np.column_stack([ppm, np.abs(ppm), np.abs(ppm + 1.5)]).astype(np.float32)


def blk_libx(r, cfp):
    cnt = np.log1p(r["lib_cnt"])
    return np.column_stack(_rel(r["lib_mean"]) + _rel(r["libsh"]) + [cnt, cnt - cnt.max()]).astype(np.float32)


def blk_anapol(r, cfp):
    return _analog_feats(cfp, r["anapol"])


def blk_fragx(r, cfp):
    return np.column_stack(_rel(r["frag_ad"]) + _rel(r["frag_mean"]) + [r["frag_pol"]]).astype(np.float32)


BLOCKS = {"base": blk_base, "mass": blk_mass, "libx": blk_libx, "anapol": blk_anapol, "fragx": blk_fragx}
NAMES = {  # ADDED: the columns of each block, for LISTS.features.json
    "base": ["lib", "lib_rank", "lib_max", "lib_gap", "lib_hit", "ap", "ap_rank", "ap_max", "ap_gap", "a1", "best_tan",
             "top_tan", "mean_tan", "top_sim", "log_nc", "fp_z", "fp_rank", "fp_gap", "fpn_z", "fpn_rank", "fp_top",
             "frag", "frag_rank", "frag_gap", "frag_z", "lib_x_fp", "ap_x_fp", "agree_lib", "agree_ap", "agree_lib_max",
             "corr_lib_fp"],
    "mass": ["ppm", "abs_ppm", "abs_ppm_1.5"],
    "libx": ["lib_mean", "lib_mean_rank", "lib_mean_gap", "libsh", "libsh_rank", "libsh_gap", "lib_cnt", "lib_cnt_gap"],
    "anapol": ["apol", "apol_rank", "apol_gap", "apol6", "apol_top_sim"],
    "fragx": ["frag_ad", "frag_ad_rank", "frag_ad_gap", "frag_mean", "frag_mean_rank", "frag_mean_gap", "frag_pol"],
}


# ---------------------------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------------------------
def molecule_record(L, I, models, mid, sub):
    """compute_channels' loop body for one molecule, as published (the FP logits timed apart)"""
    specs = []
    for r in sub.itertuples():
        a_ = np.asarray(r.ms2_mzs, np.float32); b_ = np.asarray(r.ms2_normalized_intensities, np.float32)
        k_ = a_ <= float(r.precursor_mz) + 2.0
        a_, b_ = a_[k_], b_[k_]
        specs.append((a_, b_ / b_.max() if len(b_) and b_.max() > 0 else b_))
    nms = pv.neutral_mass(sub.precursor_mz.values.astype(np.float64), sub.adduct.astype(str).values)
    nms = nms[np.isfinite(nms)]
    rec = dict(mid=mid, cand=np.zeros(0, np.int64))
    if len(nms):
        target = float(np.median(nms))
        modes = np.where(sub.ionization_mode.astype(str).values == "positive", 1.0, -1.0)
        lib, ana, anapol = molecule_channels(L, I, specs, sub.precursor_mz.values.astype(np.float64), modes, target)
        cand = pool_window(target, CFG.PPM_WIN)
        if len(cand) == 0: cand = pool_window(target, CFG.PPM_FALLBACK)
        ces = np.array([parse_ce(v) for v in sub.collision_energy_ev.values], np.float32)
        t0 = time.time()
        zlog = pv.molecule_logits(models, specs, sub.precursor_mz.values.astype(np.float32),
                                  list(sub.adduct.astype(str).values), list(sub.instrument_type.astype(str).values),
                                  ces, modes)
        TIMING["fp_logits"] = TIMING.get("fp_logits", 0.0) + time.time() - t0
        u, lmax, lmean, lsh, lcnt = lib
        pos = {int(x): i for i, x in enumerate(u)}
        ci = np.array([pos.get(int(c), -1) for c in cand], np.int64); has = ci >= 0
        rec.update(target=target, cand=cand, zlog=None if zlog is None else zlog.astype(np.float32), specs=specs,
                   mode=float(np.mean(modes)), modes=modes, adducts=list(sub.adduct.astype(str).values),
                   ana=ana, anapol=anapol)
        for nm_, arr in (("lib", lmax), ("lib_mean", lmean), ("libsh", lsh), ("lib_cnt", lcnt)):
            v = np.zeros(len(cand), np.float32); v[has] = arr[ci[has]]; rec[nm_] = v
    return rec


def _hgb(X, Y, W, seed, gbm):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(random_state=seed, **gbm); m.fit(X, Y, sample_weight=W)
    return m


def fit_rankers(rank_train_path):
    """Our ranker: simulation rows from 7 query sets (S = 0 class-1 sim, 1 = class-2 sim)."""
    z = np.load(rank_train_path, allow_pickle=True)
    X, Y, S = z["X"], z["Y"], z["S"]
    rankers = [_hgb(X, Y, np.where(S == 0, wA, 1.0 - wA), sd, RANK.GBM) for wA in RANK.W_A for sd in RANK.SEEDS]
    log(f"our ranker: {len(rankers)} GBMs on {X.shape[0]:,} rows x {X.shape[1]} features")
    return rankers, [str(b) for b in z["blocks"]]


def fit_pv_rankers(pv_rank_path, priors=(0.30, 0.60), seeds=(0, 1, 2, 3)):
    """prvsiyan's ranker, exactly as in his notebook: shipped rank_train.npz (M = 0 class-1 sim)."""
    z = np.load(pv_rank_path)
    rankers = [_hgb(z["X"], z["Y"], np.where(z["M"] == 0, w1, 1.0 - w1), sd, CFG.GBM) for w1 in priors for sd in seeds]
    log(f"prvsiyan ranker: {len(rankers)} GBMs on {z['X'].shape[0]:,} rows x {z['X'].shape[1]} features")
    return rankers, z["X"].shape[1]


def score_molecule(r, rankers, blocks, use_fp, cfp):
    """score_molecules' loop body for one molecule, as published, its features returned beside its scores"""
    rr = r if use_fp else dict(r, zlog=None)
    Xm = np.hstack([BLOCKS[b](rr, cfp) for b in blocks]).astype(np.float32)
    return np.mean([m.predict_proba(Xm)[:, 1] for m in rankers], axis=0), Xm


def blend_scores(a, b, wa):
    """Within-molecule rank blend (both inputs are per-candidate probabilities)."""
    out = {}
    for mid in a:
        ra = 1.0 - pv._rank_norm(a[mid]); rb = 1.0 - pv._rank_norm(b[mid])
        out[mid] = wa * ra + (1.0 - wa) * rb + 1e-6 * a[mid]
    return out


# ---------------------------------------------------------------------------------------------
# ADDED: the runner (eng_runner.py's settings and list, a worker pool, chunks, the budget, diagnostics)
# ---------------------------------------------------------------------------------------------
W_PV = 0.88  # eng_runner.py: blend_scores(S['pv'], S['ours'], 0.88)
SHORTLIST, DEPTH = 80, 40  # its list: the 80 best by the blend, then the first 40 distinct canon keys


class Stats:
    """Each feature's mean, deviation, nonzero and non-finite shares over the rows added"""

    def __init__(self, names):
        self.names, self.n = names, 0
        self.s, self.ss, self.nz, self.bad = (np.zeros(len(names)) for _ in range(4))

    def add(self, X):
        X = np.asarray(X, np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.names):
            raise ValueError(f"{X.shape} rows for {len(self.names)} features")
        fine = np.isfinite(X)
        V = np.where(fine, X, 0.0)
        self.n += len(X)
        self.s = self.s + V.sum(0); self.ss = self.ss + (V ** 2).sum(0)
        self.nz = self.nz + (V != 0).sum(0); self.bad = self.bad + (~fine).sum(0)
        return self

    def summary(self):
        n = np.maximum(self.n - self.bad, 1)
        mean = self.s / n
        std = np.sqrt(np.maximum(self.ss / n - mean ** 2, 0.0))
        return {name: {"mean": round(float(mean[i]), 5), "std": round(float(std[i]), 5),
                       "nonzero": round(float(self.nz[i] / max(self.n, 1)), 4),
                       "nonfinite": round(float(self.bad[i] / max(self.n, 1)), 4)} for i, name in enumerate(self.names)}


def _status_kb(pid, field):
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith(field + ":"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def _meminfo():
    try:
        return {line.split(":")[0]: int(line.split()[1]) / 1e6 for line in open("/proc/meminfo")}  # GB
    except (OSError, ValueError, IndexError):
        return {}


def _system_used_gb():
    info = _meminfo()
    return info.get("MemTotal", 0.0) - info.get("MemAvailable", 0.0)


class MemoryWatch(threading.Thread):
    """The machine's memory in use (MemTotal - MemAvailable), its maximum sampled every 2 s"""

    def __init__(self):
        super().__init__(daemon=True)
        self.baseline = self.peak = _system_used_gb()

    def run(self):
        while True:
            self.peak = max(self.peak, _system_used_gb())
            time.sleep(2.0)


def _cgroup_gb(*names):
    for name in names:
        try:
            return round(int(open(f"/sys/fs/cgroup/{name}").read()) / 1e9, 2)
        except (OSError, ValueError):
            pass
    return None


def memory(executor, watch):
    workers = [_status_kb(pid, "VmHWM") for pid in list(getattr(executor, "_processes", {}) or {})]
    return {"runner_rss": round(_status_kb("self", "VmRSS") / 1e6, 2),
            "runner_peak": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
            "worker_peak_max": round(max(workers, default=0) / 1e6, 2), "workers": len(workers),
            "system_used_start": round(watch.baseline, 2), "system_used_peak": round(watch.peak, 2),
            "cgroup_now": _cgroup_gb("memory.current", "memory/memory.usage_in_bytes"),
            "cgroup_peak": _cgroup_gb("memory.peak", "memory/memory.max_usage_in_bytes")}


def worker_pool(workers, bits_path):
    """The engine's worker processes, forked now, while this process is small and has started no thread pool"""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    executor = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork"),
                                   initializer=pv.worker_init, initargs=(bits_path,))
    list(executor.map(abs, range(workers)))  # every worker starts here (fork spawns them all at the first task)
    return executor


def train_stats(path, names):
    with np.load(path) as z:  # raises if the rows' width differs from the features'
        return Stats(names).add(z["X"]).summary()


def frag_chunk(recs, executor, fmap):
    """compute_frag over a chunk: fragment masses of its candidates not met yet (fmap keeps them across chunks), as
    published, then each molecule's explained intensities, the published loop run in a worker per molecule; returns
    the molecules that failed (a lost worker raises BrokenProcessPool instead)"""
    from concurrent.futures.process import BrokenProcessPool
    t0 = time.time()
    uc = np.unique(np.concatenate([r["cand"] for r in recs])) if recs else np.zeros(0, np.int64)
    new = [int(c) for c in uc if int(c) not in fmap]
    fmap.update(zip(new, executor.map(pv.frag_masses_safe, list(POOL["smiles"][np.asarray(new, np.int64)]),
                                      chunksize=16)))
    TIMING["metfrag_masses"] += time.time() - t0
    t0 = time.time()
    jobs, failed = [], []
    for r in recs:
        if not len(r["cand"]): continue
        peaks = []
        for a_, b_ in r.pop("specs"):
            m2, i2 = pv._clean(a_, b_, CFG.INT_FLOOR, CFG.MAX_PEAKS, 1.0, False)
            peaks.append((np.asarray(m2, float), np.asarray(i2, float)))
        jobs.append((r, executor.submit(pv.frag_scores, [fmap[int(c)] for c in r["cand"]], peaks, r["mode"],
                                        r["modes"], r["adducts"])))
    for r, job in jobs:
        try:
            r["frag"], r["frag_ad"], r["frag_mean"], r["frag_pol"] = job.result()
        except BrokenProcessPool:
            raise
        except Exception as error:
            log(f"{r['mid']}: MetFrag-lite: {type(error).__name__}: {error}")
            failed.append(r["mid"]); r["cand"] = np.zeros(0, np.int64)
    TIMING["metfrag_explain"] += time.time() - t0
    log(f"  MetFrag-lite: {len(new):,} new candidates of {len(uc):,} in the chunk")
    return failed


def main() -> int:
    global pv, CFG, POOL
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--assets", type=Path, action="append", required=True,
                        help="a directory holding the engine's datasets (dmitriigluzdov/casmi26-attributed-v4g-"
                             "reproduction-assets); repeatable, searched in order")
    parser.add_argument("--spectra", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("/tmp/engine2-work"))  # outside /kaggle/working, which a
    # job downloads whole
    parser.add_argument("--device", default=None)
    parser.add_argument("--budget", type=float, default=None, help="seconds after which no further chunk is read")
    parser.add_argument("--molecules", type=int, default=None, help="read only the first N molecules (by id)")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="worker processes (the engine: all CPUs)")
    parser.add_argument("--chunk", type=int, default=25, help="molecules read through every stage at a time")
    args = parser.parse_args()

    args.work.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(args.work / "numba-cache"))  # beside the work, not the code
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import engine2_pv
    pv, CFG = engine2_pv, engine2_pv.CFG
    RANK.W_A = (0.35, 0.55); RANK.SEEDS = (0, 1); CFG.N_ANALOG = 200  # eng_runner.py's settings
    ASSETS[:] = [str(path) for path in args.assets]
    bits_path = os.path.join(os.path.dirname(find("coco_fp.npy")), "fp_bits.npy")  # eng_runner.py: v4g ships its own
    if len(np.load(bits_path)) != 6930:  # fp_bits.npy (10,226 bits): take prvsiyan's 6,930
        raise RuntimeError(f"{bits_path} does not select prvsiyan's 6,930 bits")
    executor = worker_pool(args.workers, bits_path)
    watch = MemoryWatch()
    watch.start()

    import sklearn
    import torch
    import numba
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    log(f"numpy {np.__version__}, pandas {pd.__version__}, sklearn {sklearn.__version__}, torch {torch.__version__}, "
        f"numba {numba.__version__}; {args.workers} workers; device {device}; assets {ASSETS}; memory GB "
        f"{ {k: round(v, 1) for k, v in _meminfo().items() if k in ('MemTotal', 'MemAvailable', 'Cached', 'Shmem')} }")

    t0 = time.time()
    our_path, pv_path = find("sim_rank_rows_nofp.npz"), find("rank_train.npz")
    ours, blocks = fit_rankers(our_path)
    TIMING["fit_ours"] = time.time() - t0
    t0 = time.time()
    pvr, nfeat = fit_pv_rankers(pv_path)
    TIMING["fit_pv"] = time.time() - t0
    if nfeat != pv.N_FEAT or any(b not in BLOCKS for b in blocks):
        raise RuntimeError(f"the ranker rows do not match the features: {nfeat} columns, blocks {blocks}")
    our_names = [name for b in blocks for name in NAMES[b]]
    trained = {"ours": train_stats(our_path, our_names), "pv": train_stats(pv_path, NAMES["base"])}
    log(f"rankers fitted: ours {len(ours)} on blocks {blocks}, prvsiyan's {len(pvr)}")

    t0 = time.time()
    fp_models = sorted(p for root in ASSETS for p in glob.glob(os.path.join(root, "**", "fp_*.pt"), recursive=True)
                       if "casmi26-fp-models-v2" in p)
    single, merged, _ = pv.load_fp_models(fp_models, device)
    if not single or not merged:
        raise RuntimeError(f"prvsiyan's single and merged FP models are not both in {fp_models}")
    models = (single, merged, device)
    TIMING["fp_models"] = time.time() - t0
    log(f"fp models: {len(single)} single + {len(merged)} merged on {device} ({fp_models})")

    t0 = time.time()
    L = load_library(str(args.train)); log(f"library {len(L['prec']):,} spectra")
    TIMING["library"] = time.time() - t0
    t0 = time.time()
    POOL = build_pool(L, executor)
    L["row_p"] = POOL["k2i"].reindex(L["ik"]).fillna(-1).values.astype(np.int64)
    del L["ik"], L["smi"]
    TIMING["pool"] = time.time() - t0
    t0 = time.time()
    I = build_index(L)
    TIMING["index"] = time.time() - t0
    log(f"memory {memory(executor, watch)}; GB "
        f"{ {k: round(v, 1) for k, v in _meminfo().items() if k in ('MemAvailable', 'Cached', 'Shmem', 'AnonPages')} }")

    te = pq.read_table(args.spectra).to_pandas()
    mols = list(te.groupby("molecule_id", sort=True))[:args.molecules]
    log(f"test: {sum(len(sub) for _, sub in mols):,} spectra / {len(mols):,} molecules")
    rows, errors, read, out_of_time, last = [], set(), 0, 0, 0.0
    fmap, n_cand, lib_hits, lib_first = {}, [], 0, 0
    seen = {"ours": Stats(our_names), "pv": Stats(NAMES["base"])}
    for key in ("channels", "fp_logits", "metfrag_masses", "metfrag_explain", "scoring", "keys"):
        TIMING.setdefault(key, 0.0)

    def summary(complete):
        frame = pd.DataFrame(rows, columns=COLUMNS)
        return frame, {"molecules": len(mols), "read": read, "listed": int(frame["molecule_id"].nunique()),
                       "errors": len(errors), "out_of_time": out_of_time, "rows": len(frame),
                       "seconds": round(time.time() - STARTED, 1), "device": device, "complete": complete,
                       "stages": {key: round(value, 1) for key, value in TIMING.items()},
                       "memory_gb": memory(executor, watch), "pool": int(len(POOL["mass"])),
                       "candidates": {"mean": round(float(np.mean(n_cand)), 1) if n_cand else 0,
                                      "median": float(np.median(n_cand)) if n_cand else 0,
                                      "max": int(max(n_cand, default=0))},
                       "library_hit": lib_hits, "library_best_first": lib_first}

    def write(complete):
        frame, info = summary(complete)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        part = args.out.with_name(args.out.name + ".part")
        frame.to_parquet(part, index=False)
        part.replace(args.out)
        args.out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
        tested = {name: seen[name].summary() for name in ("ours", "pv")}
        features = {name: {f: {"train": trained[name][f], "test": tested[name][f]} for f in trained[name]}
                    for name in ("ours", "pv")}
        args.out.with_suffix(".features.json").write_text(json.dumps(features, indent=1) + "\n")
        return info

    for start in range(0, len(mols), args.chunk):
        if args.budget is not None and time.time() - STARTED + last > args.budget:
            out_of_time = len(mols) - start
            log(f"out of time: {out_of_time} molecules left unread")
            break
        began = time.time()
        recs = []
        for mid, sub in mols[start:start + args.chunk]:
            try:
                rec = molecule_record(L, I, models, mid, sub)
                if len(rec["cand"]):
                    read += 1
            except Exception as error:  # a molecule the engine cannot read keeps main's list alone
                errors.add(mid)
                log(f"{mid}: channels: {type(error).__name__}: {error}")
                rec = dict(mid=mid, cand=np.zeros(0, np.int64))
            recs.append(rec)
        TIMING["channels"] += time.time() - began
        try:
            errors.update(frag_chunk(recs, executor, fmap))
        except Exception as error:  # a worker lost: this chunk's molecules go unlisted, a fresh pool reads on
            log(f"chunk at {start}: MetFrag-lite: {type(error).__name__}: {error}")
            for r in recs:
                if len(r["cand"]):
                    errors.add(r["mid"]); r["cand"] = np.zeros(0, np.int64)
            executor.shutdown(wait=False, cancel_futures=True)
            executor = worker_pool(args.workers, bits_path)
        t0 = time.time()
        for r in recs:
            if not len(r["cand"]): continue
            try:
                cfp = pool_fps(r["cand"])
                s_ours, x_ours = score_molecule(r, ours, blocks, False, cfp)
                s_pv, x_pv = score_molecule(r, pvr, ["base"], True, cfp)
                r["blend"] = blend_scores({0: s_pv}, {0: s_ours}, W_PV)[0]
                r["order"] = np.argsort(-r["blend"], kind="mergesort")[:SHORTLIST]
                seen["ours"].add(x_ours); seen["pv"].add(x_pv)
                n_cand.append(len(r["cand"]))
                if r["lib"].max() > 0:
                    lib_hits += 1
                    lib_first += int(r["lib"][r["order"][0]] == r["lib"].max())
            except Exception as error:
                errors.add(r["mid"])
                log(f"{r['mid']}: scoring: {type(error).__name__}: {error}")
                r["cand"] = np.zeros(0, np.int64)
        TIMING["scoring"] += time.time() - t0
        t0 = time.time()
        scored = [r for r in recs if len(r["cand"])]
        short = np.unique(np.concatenate([r["cand"][r["order"]] for r in scored])) if scored else np.zeros(0, np.int64)
        try:
            ckey = dict(zip(short.tolist(), executor.map(pv.canon_key, list(POOL["smiles"][short]), chunksize=4)))
        except Exception as error:
            log(f"chunk at {start}: metric identities: {type(error).__name__}: {error}")
            errors.update(r["mid"] for r in scored)
            scored, ckey = [], {}
            executor.shutdown(wait=False, cancel_futures=True)
            executor = worker_pool(args.workers, bits_path)
        for r in scored:  # eng_runner.py's list: of the 80 best by the blend, the first 40 distinct canon keys
            keys = set()
            for i in r["order"]:
                c = r["cand"][i]; k = ckey[int(c)]
                if k is None or k in keys:
                    continue
                keys.add(k)
                rows.append((str(r["mid"]), len(keys), POOL["smiles"][c], k, float(r["blend"][i])))
                if len(keys) >= DEPTH:
                    break
        TIMING["keys"] += time.time() - t0
        last = time.time() - began
        info = write(False)
        log(f"{min(start + args.chunk, len(mols))}/{len(mols)} molecules: {info['listed']} listed, "
            f"{info['errors']} errors; chunk {last:.0f} s; stages {info['stages']}")
    info = write(True)
    executor.shutdown(wait=True)
    log(json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
