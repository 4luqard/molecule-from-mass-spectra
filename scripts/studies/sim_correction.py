#!/usr/bin/env python3
"""The simulator correction (docs/device-patterns.md; bars fixed before any simulation): learn, per simulator, how its
predicted peaks differ from enveda-180's timsTOF spectra of the true structure, and test whether predictions so
corrected rank the right isomer better on the panel, which no fit saw.

- Learn: enveda-180 structures simulated by scripts/build/sim_enveda.py (dataset turhantas/casmi26-ensim): every predicted
  peak of the true structure against its spectrum cleaned as the runner cleans it; LightGBM on log2(measured /
  predicted) where matched and on presence, five folds by structure for the quality readings (the true structure's
  own similarity, and the true structure's rank among pool isomers for the structures simulated with them), then on
  all of them for the panel.
- Score: the runners' own functions (clean_peaks, prep_query, entropy_sim, copied from ice_runner.py and gl_runner.py,
  which share them); a corrected prediction is intensity x 2^ratio x presence (variants: one factor alone).
- Test: the panel's kept predictions (turhantas/casmi26-simdump) re-scored; the uncorrected re-score must reproduce
  the stored sim0 and sim1. Bar A: the answer's MRR among its formula's window members by each simulator. Bar B:
  main's 238cf34 re-rank replayed (without the later vetoes) with both simulators corrected. The development splits
  (turhantas/casmi26-devsim, other instruments) are reported, not judged.

Usage (Kaggle, CPU): python3 scripts/kaggle/job_on_kaggle.py --kernel turhantas/casmi26-job-simcorr
    --dataset turhantas/casmi26-ensim --dataset turhantas/casmi26-simdump --dataset turhantas/casmi26-devsim
    --only scripts/studies/isomer_taxonomy.py --only scripts/studies/isomer_features.py --only scripts/studies/isomer_class_rules.py
    --only scripts/studies/isomer_spectral_veto.py --only scripts/studies/isomer_chain_filter.py --only scripts/studies/device_patterns.py
    --only scripts/studies/sim_correction.py scripts/studies/sim_correction.py [--smoke]
Writes job/sim_correction.json.
"""
import glob
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import device_patterns as dp  # noqa: E402
import isomer_chain_filter as chain  # noqa: E402
import isomer_class_rules as rules  # noqa: E402
import isomer_features as feat  # noqa: E402
import isomer_spectral_veto as veto  # noqa: E402
import isomer_taxonomy as tax  # noqa: E402

try:
    from numba import njit
except ImportError:  # the same functions, slower
    def njit(*args, **kwargs):
        return args[0] if args and callable(args[0]) else (lambda f: f)

OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output/simcorr")
SMOKE = "--smoke" in sys.argv
SEED = 23
FLOOR, TOPK, POWER, ENTW, TOL, PPM = 0.002, 256, 1.0, True, 0.01, 20.0  # = both runners' scoring constants
LOG4 = np.log(4.0)
SIM_EPS = 1e-9
TRAIN_ROWS = 300_000 if SMOKE else 1_500_000  # predicted peaks per simulator the models learn from
COMMON = ["H2O", "CO", "CH3", "CH4", "CH2O", "CH3OH", "C2H4", "CO2", "NH3", "HCN", "hexose", "deoxyhexose", "pentose"]
MASS = dict(zip(chain.NEUTRAL_NAMES, chain.NEUTRAL_MASSES))
VARIANTS = ("full", "presence", "ratio")
T0 = time.time()


def stamp(message: str) -> None:
    print(f"[{time.time() - T0:7.1f} s] {message}", flush=True)


_KEYS: dict = {}


def keyed(smiles) -> dict:
    """The metric's tautomer-canonical key of each SMILES (tax.keyed), computed once per process"""
    missing = sorted({s for s in smiles if isinstance(s, str)} - set(_KEYS))
    if missing:
        _KEYS.update(tax.keyed(missing))
    return _KEYS


def excluded_metric_keys(meta: pd.DataFrame, report: dict) -> set:
    """Leakage guard: the metric keys of the panel's and the development splits' answers and window members"""
    smiles = set()
    for name in (veto.PANEL, "casmi26-devsim"):
        run = rules.located_run(name)
        molecules = pd.read_parquet(run / "molecules.parquet")
        smiles |= set(veto.answers_of(meta, set(molecules["inchikey14"]), panel=name == veto.PANEL).values())
        window = pd.read_parquet(run / "candidates.parquet", columns=["source", "smiles"])
        smiles |= set(window.loc[window["source"] == "window", "smiles"].dropna().astype(str))
    found = keyed(smiles)
    out = {found[s] for s in smiles if found.get(s)}
    report["leakage_excluded_metric_keys"] = len(out)
    stamp(f"leakage guard: {len(out):,} metric keys of panel and development answers and window members")
    return out


# ---------------------------------------------------------------- the runners' scoring, copied

@njit(cache=False)
# clean_peaks, prep_query and entropy_sim below are copied from the simulator runners (ice_runner.py, gl_runner.py)
# of Ahmed Berat Ozer's public Kaggle datasets ahmedberatozer/casmi26-iceberg and casmi26-glacier, so that the
# re-scoring here matches the pipeline's exactly; they remain their author's code.
def clean_peaks(mz, it, prec_mz, floor, topk, max_over_prec):
    n = len(mz)
    if n == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    mx = 0.0
    for i in range(n):
        if mz[i] <= prec_mz + max_over_prec and it[i] > mx:
            mx = it[i]
    if mx <= 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    thr = floor * mx
    c = 0
    for i in range(n):
        if mz[i] <= prec_mz + max_over_prec and it[i] >= thr and mz[i] > 0:
            c += 1
    idx = np.empty(c, np.int64)
    j = 0
    for i in range(n):
        if mz[i] <= prec_mz + max_over_prec and it[i] >= thr and mz[i] > 0:
            idx[j] = i
            j += 1
    if c > topk:
        v = np.empty(c, np.float64)
        for i in range(c):
            v[i] = it[idx[i]]
        o = np.argsort(v)[c - topk:]
        k2 = np.empty(topk, np.int64)
        for i in range(topk):
            k2[i] = idx[o[i]]
        idx = k2
        c = topk
    om = np.empty(c, np.float64)
    oi = np.empty(c, np.float32)
    for i in range(c):
        om[i] = mz[idx[i]]
        oi[i] = it[idx[i]] / mx
    o = np.argsort(om)
    om2 = np.empty(c, np.float32)
    oi2 = np.empty(c, np.float32)
    for i in range(c):
        om2[i] = om[o[i]]
        oi2[i] = oi[o[i]]
    return om2, oi2


@njit(cache=False, fastmath=True)
def _weights(it, power, ent_weight):
    n = len(it)
    p = np.empty(n, np.float64)
    s = 0.0
    for i in range(n):
        v = it[i] ** power
        p[i] = v
        s += v
    if s <= 0:
        return p
    for i in range(n):
        p[i] /= s
    if ent_weight:
        S = 0.0
        for i in range(n):
            if p[i] > 0:
                S -= p[i] * np.log(p[i])
        if S < 3.0:
            w = 0.25 + 0.25 * S
            s2 = 0.0
            for i in range(n):
                p[i] = p[i] ** w
                s2 += p[i]
            if s2 > 0:
                for i in range(n):
                    p[i] /= s2
    return p


@njit(cache=False, fastmath=True)
def prep_query(mz, it, floor, topk, power, ent_weight):
    n = len(mz)
    mx = 0.0
    for i in range(n):
        if it[i] > mx:
            mx = it[i]
    if mx <= 0:
        return np.empty(0, np.float64), np.empty(0, np.float64)
    thr = floor * mx
    c = 0
    for i in range(n):
        if it[i] >= thr:
            c += 1
    idx = np.empty(c, np.int64)
    j = 0
    for i in range(n):
        if it[i] >= thr:
            idx[j] = i
            j += 1
    if c > topk:
        v = np.empty(c, np.float64)
        for i in range(c):
            v[i] = it[idx[i]]
        o = np.argsort(v)[c - topk:]
        k2 = np.empty(topk, np.int64)
        for i in range(topk):
            k2[i] = idx[o[i]]
        k2.sort()
        idx = k2
        c = topk
    om = np.empty(c, np.float64)
    oi = np.empty(c, np.float64)
    for i in range(c):
        om[i] = mz[idx[i]]
        oi[i] = it[idx[i]]
    return om, _weights(oi, power, ent_weight)


@njit(cache=False, fastmath=True)
def entropy_sim(qmz, qp, cmz, cp, tol, ppm_tol):
    n = len(qmz)
    m = len(cmz)
    if n == 0 or m == 0:
        return 0.0
    SA = 0.0
    for x in range(n):
        if qp[x] > 0:
            SA -= qp[x] * np.log(qp[x])
    SB = 0.0
    for x in range(m):
        if cp[x] > 0:
            SB -= cp[x] * np.log(cp[x])
    SAB = 0.0
    i = 0
    j = 0
    while i < n and j < m:
        t = tol
        pt = qmz[i] * ppm_tol * 1e-6
        if pt > t:
            t = pt
        d = qmz[i] - cmz[j]
        if d < -t:
            v = qp[i] * 0.5
            i += 1
        elif d > t:
            v = cp[j] * 0.5
            j += 1
        else:
            v = (qp[i] + cp[j]) * 0.5
            i += 1
            j += 1
        if v > 0:
            SAB -= v * np.log(v)
    while i < n:
        v = qp[i] * 0.5
        if v > 0:
            SAB -= v * np.log(v)
        i += 1
    while j < m:
        v = cp[j] * 0.5
        if v > 0:
            SAB -= v * np.log(v)
        j += 1
    s = 1.0 - (2.0 * SAB - SA - SB) / LOG4
    if s < SIM_EPS:
        s = 0.0
    if s > 1.0:
        s = 1.0
    return s


def nearest_within(mz_sorted: np.ndarray, targets, da: float, ppm: float) -> np.ndarray:
    """For each target m/z, the index of the nearest peak of a sorted spectrum within da or ppm (the larger), or -1"""
    targets = np.asarray(targets, float)
    if not len(mz_sorted) or not len(targets):
        return np.full(len(targets), -1)
    if len(mz_sorted) == 1:
        pick = np.zeros(len(targets), int)
    else:
        at = np.clip(np.searchsorted(mz_sorted, targets), 1, len(mz_sorted) - 1)
        left, right = at - 1, at
        pick = np.where(np.abs(mz_sorted[left] - targets) <= np.abs(mz_sorted[right] - targets), left, right)
    return np.where(np.abs(mz_sorted[pick] - targets) <= np.maximum(da, targets * ppm * 1e-6), pick, -1)


def similarity(entry, prediction) -> float:
    """One plan spectrum against one prediction (m/z, intensity), as score_molecule reads it"""
    qm, qp = np.asarray(entry[0], np.float64), np.asarray(entry[1], np.float64)
    pm, pi = np.asarray(prediction[0], np.float64), np.asarray(prediction[1], np.float64)
    if not len(pm):
        return float("nan")
    pm2, pp2 = prep_query(pm, pi, FLOOR, TOPK, POWER, ENTW)
    return float(entropy_sim(qm, qp, pm2, pp2, TOL, PPM))


def score(plan, prediction, scales=None) -> float | None:
    """score_molecule's mean over a molecule's spectra; `scales` (one array per spectrum, or None) multiplies each
    spectrum's predicted intensities first"""
    if not plan or prediction is None or len(prediction) != len(plan):
        return None
    sims = []
    for s, entry in enumerate(plan):
        found = prediction[s]
        if found is None:
            continue
        pm, pi = np.asarray(found[0], np.float64), np.asarray(found[1], np.float64)
        if scales is not None and scales[s] is not None:
            pi = pi * scales[s]
            keep = pi > 0
            pm, pi = pm[keep], pi[keep]
        if not len(pm):
            continue
        value = similarity(entry, (pm, pi))
        if np.isfinite(value):
            sims.append(value)
    return float(np.mean(sims)) if sims else None


# ---------------------------------------------------------------- features of predicted peaks

def peak_features(pm: np.ndarray, pi: np.ndarray, precursor: float, ce: float, adduct: str, molecule: dict
                  ) -> pd.DataFrame:
    pm, pi = np.asarray(pm, float), np.asarray(pi, float)
    rel_it = pi / pi.max()
    order = np.argsort(-rel_it, kind="stable")
    rank = np.empty(len(pi), float)
    rank[order] = np.arange(len(pi)) / max(len(pi) - 1, 1)
    merged = not np.isfinite(ce)
    frame = {"ce": -1.0 if merged else float(ce), "merged": float(merged), "sodium": float(adduct == "[M+Na]+"),
             "frag_mz": pm, "rel": pm / precursor, "loss": precursor - pm,
             "is_precursor": (np.abs(precursor - pm) < 1.5).astype(float), "log_pred": np.log2(rel_it),
             "rank": rank, "n_peaks": float(len(pi)), "precursor": precursor}
    for name in COMMON:
        mass = MASS[name]
        frame[f"above_{name}"] = (dp.nearest(pm, pm + mass) >= 0).astype(float)
        frame[f"below_{name}"] = (dp.nearest(pm, pm - mass) >= 0).astype(float)
    for column in dp.molecule_columns()[1:]:
        frame[column] = float(molecule[column])
    return pd.DataFrame(frame)


FEATURES = None  # set from the first table


def feature_columns(table: pd.DataFrame) -> list[str]:
    return [c for c in table.columns if c not in ("target", "present", "mid", "mkey", "spectrum", "peak", "candidate")]


# ---------------------------------------------------------------- the enveda-180 training set

def located(name: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise SystemExit(f"{name} is not mounted")
    return Path(hits[0]).parent


def enveda_tables(report: dict, excluded: set, meta: pd.DataFrame):
    """Per model: the true structure's predicted peaks with features and targets; and every candidate's prediction.
    Structures whose metric key is a panel or development answer or window member are dropped (leakage guard)."""
    run = located("sim_enveda_meta.json")
    described = json.loads((run / "sim_enveda_meta.json").read_text())
    extension = run / "sim_enveda_iso_meta.json"  # isomers simulated later for more of the same structures
    if extension.is_file():
        added = 0
        for mid, d in json.loads(extension.read_text()).items():
            if mid in described and d["isomers"]:
                have = {k for k, _ in described[mid]["isomers"]}
                new = [[k, smiles] for k, smiles in d["isomers"] if k not in have]
                described[mid]["isomers"] = described[mid]["isomers"] + new
                added += bool(new)
        report["isomer_extension_structures"] = added
    rows = np.array(sorted({r for d in described.values() for r in d["rows"]}), int)
    peaks = tax.read_peaks(rows)  # the spectra the runners were given, in the order they were given (sim_enveda.py)
    precursor = dict(zip(meta["row"].to_numpy(), meta["precursor_mz"].to_numpy(float)))
    items = {mid: {"spectra": [{"mz": peaks[r][0], "it": peaks[r][1], "prec": float(precursor[r])} for r in d["rows"]]}
             for mid, d in described.items()}
    loaded = veto.load_predictions(run)
    if SMOKE:
        keep = set(sorted(items, key=lambda k: zlib.crc32(k.encode()))[:400])
        items = {k: v for k, v in items.items() if k in keep}
    found = keyed([d["smiles"] for d in described.values()] + [s for d in described.values() for _, s in d["isomers"]])
    for mid, d in described.items():
        d["mkey"] = found.get(d["smiles"]) or mid
        d["isomer_mkeys"] = {found.get(s) for _, s in d["isomers"] if found.get(s)}
    dropped = [mid for mid in items if described[mid]["mkey"] in excluded]
    items = {mid: item for mid, item in items.items() if mid not in set(dropped)}
    report["enveda_dropped_by_metric_key"] = len(dropped)
    stamp(f"enveda: {len(dropped)} structures dropped as panel or development structures by metric key, "
          f"{len(items):,} kept")
    tables, report["enveda"] = {}, {}
    for model, (plans, predictions) in loaded.items():
        rows = []
        for mid, item in items.items():
            plan, found = plans.get(mid), predictions.get(mid, {})
            truth = described[mid]["smiles"]
            prediction = found.get(truth)
            molecule = dp.features_of(truth)
            if not plan or prediction is None or len(prediction) != len(plan) or molecule is None:
                continue
            for s, (entry, spectrum) in enumerate(zip(plan, item["spectra"])):
                if prediction[s] is None:
                    continue
                pm, pi = np.asarray(prediction[s][0], float), np.asarray(prediction[s][1], float)
                ok = np.isfinite(pm) & np.isfinite(pi) & (pi > 0)
                pm, pi = pm[ok], pi[ok]
                if len(pm) < 2:
                    continue
                m1, i1 = clean_peaks(np.asarray(spectrum["mz"], np.float64), np.asarray(spectrum["it"], np.float64),
                                     float(spectrum["prec"]), 0.001, 512, 2.0)
                cm, ci = clean_peaks(m1.astype(np.float64), i1.astype(np.float64), float(spectrum["prec"]), 0.001, 512,
                                     2.0)
                cm, ci = cm.astype(np.float64), ci.astype(np.float64)
                frame = peak_features(pm, pi, float(spectrum["prec"]), float(entry[4]), str(entry[2]), molecule)
                target = np.full(len(pm), np.nan)
                if len(cm):
                    at = nearest_within(cm, pm, TOL, PPM)
                    hit = (at >= 0) & (ci[np.maximum(at, 0)] >= FLOOR)
                    target[hit] = np.log2(ci[at[hit]] / (pi[hit] / pi.max()))
                frame["target"] = target
                frame["present"] = np.isfinite(target).astype(int)
                frame["mid"] = mid
                frame["mkey"] = described[mid]["mkey"]
                frame["spectrum"] = s
                rows.append(frame)
        table = pd.concat(rows, ignore_index=True)
        tables[model] = table
        report["enveda"][model] = {"structures": int(table["mid"].nunique()), "peaks": int(len(table)),
                                   "present_share": round(float(table["present"].mean()), 4)}
        stamp(f"enveda {model}: {table['mid'].nunique():,} structures, {len(table):,} predicted peaks, "
              f"{table['present'].mean():.1%} present")
    return tables, items, described, loaded


# ---------------------------------------------------------------- models

def fit(table: pd.DataFrame, columns: list[str]):
    import lightgbm as lgb
    params = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=100, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, n_jobs=4, verbose=-1, random_state=SEED)
    if len(table) > TRAIN_ROWS:
        table = table.sample(n=TRAIN_ROWS, random_state=SEED)
    matched = table[table["present"] == 1]
    ratio = lgb.LGBMRegressor(**params).fit(matched[columns], matched["target"])
    presence = lgb.LGBMClassifier(**params).fit(table[columns], table["present"])
    return ratio, presence


def scales_of(models, frame: pd.DataFrame, columns: list[str], variant: str) -> np.ndarray:
    ratio, presence = models
    if variant == "presence":
        return presence.predict_proba(frame[columns])[:, 1]
    if variant == "ratio":
        return np.power(2.0, ratio.predict(frame[columns]))
    return np.power(2.0, ratio.predict(frame[columns])) * presence.predict_proba(frame[columns])[:, 1]


def batch_scales(models, jobs: list, columns: list[str]) -> list[dict]:
    """For each job (plan, prediction, precursor per spectrum, structure features): {variant: [scale array or None per
    spectrum]}, the models run once over every job's predicted peaks"""
    frames, spans, offset = [], [], 0
    for plan, prediction, precursors, molecule in jobs:
        job_spans = []
        for s_index, entry in enumerate(plan):
            found = prediction[s_index] if prediction is not None and s_index < len(prediction) else None
            if found is None:
                job_spans.append(None)
                continue
            pm, pi = np.asarray(found[0], float), np.asarray(found[1], float)
            if not len(pm) or not np.isfinite(pi).all() or pi.max() <= 0:
                job_spans.append(None)
                continue
            frame = peak_features(pm, np.maximum(pi, 1e-12), precursors[s_index], float(entry[4]), str(entry[2]),
                                  molecule)
            job_spans.append((offset, len(frame)))
            offset += len(frame)
            frames.append(frame)
        spans.append(job_spans)
    if not frames:
        return [{v: [None] * len(job[0]) for v in VARIANTS} for job in jobs]
    table = pd.concat(frames, ignore_index=True)
    ratio, presence = models
    r = np.power(2.0, ratio.predict(table[columns]))
    p = presence.predict_proba(table[columns])[:, 1]
    values = {"full": r * p, "presence": p, "ratio": r}
    return [{v: [None if sp is None else values[v][sp[0]:sp[0] + sp[1]] for sp in job_spans] for v in VARIANTS}
            for job_spans in spans]


def candidate_scales(models, plan, prediction, precursors, molecule, columns, variants=VARIANTS) -> dict:
    return batch_scales(models, [(plan, prediction, precursors, molecule)], columns)[0]


def bootstrap_mean(values: np.ndarray, rng, n: int = 2000) -> list:
    values = np.asarray(values, float)
    if len(values) < 5:
        return [None, None]
    means = values[rng.integers(0, len(values), size=(n, len(values)))].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def rank_of(values: np.ndarray, index: int) -> float:
    """The 1-based rank of values[index] among the finite ones (ties shared), the last place if it has none"""
    v = values[index]
    finite = np.isfinite(values)
    if not np.isfinite(v):
        return float(finite.sum() + 1)
    return 1.0 + float(np.sum(values[finite] > v)) + 0.5 * float(np.sum(values[finite] == v) - 1)


# ---------------------------------------------------------------- quality inside enveda-180

def enveda_quality(tables, items, described, loaded, rng, report: dict) -> dict:
    """Five folds by structure: the ratio and presence models' held-out quality, the true structure's own similarity
    corrected against uncorrected, and its rank among the pool isomers simulated beside it"""
    out = {}
    final = {}
    for model, table in tables.items():
        columns = feature_columns(table)
        folds = np.array([zlib.crc32(str(k).encode()) % 5 for k in table["mkey"]])
        plans, predictions = loaded[model]
        from sklearn.metrics import r2_score, roc_auc_score
        r2s, aucs, base_aucs, own, iso = [], [], [], [], []
        for fold in range(5):
            held = set(table.loc[folds == fold, "mid"])
            isomer_keys = set().union(*(described[m]["isomer_mkeys"] for m in held)) if held else set()
            train = table[(folds != fold) & ~table["mkey"].isin(isomer_keys)]
            test = table[folds == fold]
            models = fit(train, columns)
            matched = test[test["present"] == 1]
            r2s.append(r2_score(matched["target"], models[0].predict(matched[columns])))
            aucs.append(roc_auc_score(test["present"], models[1].predict_proba(test[columns])[:, 1]))
            base_aucs.append(roc_auc_score(test["present"], test["log_pred"]))
            for mid in test["mid"].unique():
                item, plan = items[mid], plans.get(mid)
                precursors = [float(s["prec"]) for s in item["spectra"]]
                found = predictions.get(mid, {})
                candidates = [described[mid]["smiles"]] + [s for _, s in described[mid]["isomers"]]
                before, after = [np.nan] * len(candidates), [np.nan] * len(candidates)
                jobs, where = [], []
                for c, smiles in enumerate(candidates):
                    prediction, molecule = found.get(smiles), dp.features_of(smiles)
                    if prediction is not None and molecule is not None and plan and len(prediction) == len(plan):
                        jobs.append((plan, prediction, precursors, molecule))
                        where.append(c)
                for c, job, scales in zip(where, jobs, batch_scales(models, jobs, columns) if jobs else []):
                    b, a = score(plan, job[1]), score(plan, job[1], scales["full"])
                    before[c] = np.nan if b is None else b
                    after[c] = np.nan if a is None else a
                before, after = np.array(before), np.array(after)
                if np.isfinite(before[0]) and np.isfinite(after[0]):
                    own.append(after[0] - before[0])
                if len(candidates) > 1 and np.isfinite(before[0]) and np.isfinite(before[1:]).any():
                    iso.append((1.0 / rank_of(before, 0), 1.0 / rank_of(after, 0)))
        iso = np.array(iso) if iso else np.zeros((0, 2))
        out[model] = {"r2_ratio": round(float(np.mean(r2s)), 4), "auc_presence": round(float(np.mean(aucs)), 4),
                      "auc_predicted_intensity": round(float(np.mean(base_aucs)), 4),
                      "own_similarity_change": {"mean": round(float(np.mean(own)), 4),
                                                "median": round(float(np.median(own)), 4),
                                                "ci": bootstrap_mean(np.array(own), rng), "structures": len(own)},
                      "isomer_mrr": {"uncorrected": round(float(iso[:, 0].mean()), 4) if len(iso) else None,
                                     "corrected": round(float(iso[:, 1].mean()), 4) if len(iso) else None,
                                     "change_ci": bootstrap_mean(iso[:, 1] - iso[:, 0], rng) if len(iso) else None,
                                     "structures": int(len(iso)),
                                     "not_first_uncorrected": int((iso[:, 0] < 1).sum()) if len(iso) else 0,
                                     "up": int((iso[:, 1] > iso[:, 0] + 1e-9).sum()) if len(iso) else 0,
                                     "down": int((iso[:, 1] < iso[:, 0] - 1e-9).sum()) if len(iso) else 0}}
        final[model] = fit(table, columns)
        stamp(f"enveda quality {model}: {json.dumps(out[model])}")
    report["enveda_quality"] = out
    return final


# ---------------------------------------------------------------- the panel and the development splits

def windows_of(name: str, splits: list, meta: pd.DataFrame):
    run = rules.located_run(name)
    molecules = pd.read_parquet(run / "molecules.parquet")
    window = pd.read_parquet(run / "candidates.parquet")
    window = window[(window["source"] == "window") & window["split"].isin(splits)]
    answers = veto.answers_of(meta, set(molecules["inchikey14"]), panel=name == veto.PANEL)
    plans = []
    for split in splits:
        chosen = molecules[molecules["split"] == split]
        if SMOKE:
            chosen = chosen.head(40)
        groups = {m: rows for m, rows in window[window["split"] == split].groupby("molecule_id")}
        for molecule, key in zip(chosen["molecule"], chosen["inchikey14"]):
            rows, answer = groups.get(molecule), answers.get(key)
            if rows is None or answer is None:
                continue
            plans.append((split, int(molecule), key, answer, rows.sort_values("reranked", kind="stable")
                          .reset_index(drop=True)))
    needed = {answer for *_, answer, _ in plans} | {s for *_, rows in plans for s in rows["smiles"] if isinstance(s, str)}
    keys = keyed(needed)
    totals = molecules[molecules["split"].isin(splits)].groupby("split")["molecule"].nunique().to_dict()
    return run, plans, keys, totals


def evaluate_run(name: str, splits: list, meta: pd.DataFrame, final: dict, columns: dict, rng, report: dict) -> dict:
    run, plans, keys, totals = windows_of(name, splits, meta)
    loaded = veto.load_predictions(run)
    check = {"ice": [], "gl": []}
    iso = {m: {s: [] for s in splits} for m in ("ice", "gl")}  # one {variant: reciprocal rank} per molecule
    replay = {label: {s: [] for s in splits} for label in ("full", "presence", "ratio", "ice only", "gl only")}
    for split, molecule, key, answer, rows in plans:
        target = keys.get(answer)
        smiles = rows["smiles"].to_numpy()
        is_answer = np.array([isinstance(s, str) and keys.get(s) == target for s in smiles]) if target else \
            np.zeros(len(rows), bool)
        if not is_answer.any():
            continue
        answer_formula = rows["formula"].iloc[int(np.flatnonzero(is_answer)[0])]
        slots = np.flatnonzero((rows["formula"] == answer_formula).to_numpy())
        scored = {}
        for model, column in (("ice", "sim0"), ("gl", "sim1")):
            plan = loaded[model][0].get(str(molecule))
            found = loaded[model][1].get(str(molecule), {})
            if not plan:
                continue
            values = {v: np.full(len(rows), np.nan) for v in ("none",) + VARIANTS}
            jobs, where = [], []
            for slot in slots:
                prediction = found.get(smiles[slot])
                molecule_features = dp.features_of(smiles[slot])
                if prediction is None or len(prediction) != len(plan) or molecule_features is None:
                    continue
                uncorrected = score(plan, prediction)
                if uncorrected is None:
                    continue
                values["none"][slot] = uncorrected
                stored = rows[column].iloc[slot]
                if np.isfinite(stored):
                    check[model].append(abs(uncorrected - float(stored)))
                precursors = [molecule_features["mass"] + dp.SHIFT.get(str(entry[2]), 1.007276) for entry in plan]
                jobs.append((plan, prediction, precursors, molecule_features))
                where.append(slot)
            for slot, job, scales in zip(where, jobs, batch_scales(final[model], jobs, columns[model]) if jobs else []):
                for variant in VARIANTS:
                    corrected = score(plan, job[1], scales[variant])
                    values[variant][slot] = np.nan if corrected is None else corrected
            scored[model] = values
            answer_slot = int(np.flatnonzero(is_answer[slots])[0])
            record = {}
            for variant, v in values.items():
                among = v[slots]
                ok = np.isfinite(among).sum() >= 2 and np.isfinite(among[answer_slot])
                record[variant] = 1.0 / rank_of(among, answer_slot) if ok else np.nan
            if np.isfinite(record["none"]):
                iso[model][split].append(record)
        if len(scored) < 2:
            continue
        base_order = np.array(feat.replay(rows, {}))
        base = rules.outcome(base_order, is_answer)
        settings = {"full": ("full", "full"), "presence": ("presence", "presence"), "ratio": ("ratio", "ratio"),
                    "ice only": ("full", "none"), "gl only": ("none", "full")}
        for label, (ice_variant, gl_variant) in settings.items():
            changed = rows.copy()
            for model, column, variant in (("ice", "sim0", ice_variant), ("gl", "sim1", gl_variant)):
                new = scored[model][variant]
                keep = np.isfinite(new)
                values = changed[column].to_numpy(float).copy()
                values[keep] = new[keep]
                changed[column] = values
            replay[label][split].append(rules.outcome(np.array(feat.replay(changed, {})), is_answer) - base)
    out = {"rescore_check_max_abs": {m: round(float(max(v)), 8) if v else None for m, v in check.items()},
           "rescore_check_members": {m: len(v) for m, v in check.items()}}
    out["isomer_mrr"], paired = {}, {}
    for model in ("ice", "gl"):
        out["isomer_mrr"][model], paired[model] = {}, {}
        for variant in ("none",) + VARIANTS:
            out["isomer_mrr"][model][variant] = {
                s: [round(float(np.nanmean([r[variant] for r in recs])), 4), int(np.isfinite([r[variant] for r in recs]).sum())]
                if recs else None for s, recs in iso[model].items()}
        for variant in VARIANTS:
            diffs, means = [], []
            for split in splits:
                pairs = np.array([(r[variant], r["none"]) for r in iso[model][split] if np.isfinite(r[variant])])
                if len(pairs):
                    d = pairs[:, 0] - pairs[:, 1]
                    diffs.extend(d)
                    means.append(float(d.mean()))
            paired[model][variant] = {"mean_of_splits": round(float(np.mean(means)), 4) if means else None,
                                      "ci": bootstrap_mean(np.array(diffs), rng), "molecules": len(diffs)}
    out["isomer_mrr_change"] = paired
    out["replay"] = {}
    for label, by_split in replay.items():
        out["replay"][label] = {s: {"mrr_change": round(float(np.sum(v)) / max(totals.get(s, len(v)), 1), 4),
                                    "up": int(np.sum(np.array(v) > 1e-9)), "down": int(np.sum(np.array(v) < -1e-9))}
                                for s, v in by_split.items()}
    stamp(f"{name}: re-score check {out['rescore_check_max_abs']}; isomer MRR change {json.dumps(paired)}; "
          f"replay full {json.dumps(out['replay']['full'])}")
    return out


def bars(report: dict) -> dict:
    panel = report["panel"]
    a_values = {m: panel["isomer_mrr_change"][m]["full"] for m in ("ice", "gl")}
    def strong(v):
        return v["mean_of_splits"] is not None and v["mean_of_splits"] >= 0.02 and v["ci"][0] is not None and v["ci"][0] > 0
    def flat(v):
        return v["mean_of_splits"] is not None and abs(v["mean_of_splits"]) <= 0.005
    bar_a = (strong(a_values["ice"]) and strong(a_values["gl"])) or (strong(a_values["ice"]) and flat(a_values["gl"])) \
        or (strong(a_values["gl"]) and flat(a_values["ice"]))
    full = panel["replay"]["full"]
    net = sum(full[s]["up"] - full[s]["down"] for s in ("novel", "np") if s in full)
    bar_b = net >= 3 and all(full[s]["mrr_change"] >= 0 for s in ("lowdoc", "outside") if s in full) \
        and np.mean([full[s]["mrr_change"] for s in full]) >= 0.003
    return {"A": bool(bar_a), "B": bool(bar_b), "novel_np_net": int(net),
            "mean_panel_change": round(float(np.mean([full[s]["mrr_change"] for s in full])), 4)}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    report = {"smoke": SMOKE, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    meta = tax.read_meta()
    stamp(f"meta: {len(meta):,} spectra")
    excluded = excluded_metric_keys(meta, report)
    tables, items, described, loaded = enveda_tables(report, excluded, meta)
    columns = {model: feature_columns(table) for model, table in tables.items()}
    final = enveda_quality(tables, items, described, loaded, rng, report)
    (OUT / "sim_correction.json").write_text(json.dumps(report, indent=1, default=str))
    del tables, loaded
    report["panel"] = evaluate_run(veto.PANEL, ["novel", "np", "lowdoc", "outside"], meta, final, columns, rng, report)
    report["bars"] = bars(report)
    stamp(f"bars: {json.dumps(report['bars'])}")
    (OUT / "sim_correction.json").write_text(json.dumps(report, indent=1, default=str))
    report["development"] = evaluate_run("casmi26-devsim", ["dnovel", "drecord", "doutside"], meta, final, columns, rng,
                                         report)
    report["seconds"] = round(time.time() - T0, 1)
    (OUT / "sim_correction.json").write_text(json.dumps(report, indent=1, default=str))
    stamp("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
