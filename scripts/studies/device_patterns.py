#!/usr/bin/env python3
"""Does each instrument leave its own pattern on a spectrum, and do the simulators' misses on timsTOF follow it?
(the user's question of 19 Nov; docs/device-patterns.md holds the bars, fixed before reading)

1. Loss patterns in measured spectra: the same structure (inchikey14) at the same adduct, single-energy spectra in one
   5 eV bucket, timsTOF (enveda-180) against Orbitrap and against QTOF, beside within-device pairs of the same
   structures. For each known neutral L (the chain study's 26) the structure can lose (its SMARTS), fragments one L
   apart present on both devices: delta = log2(I_lost / I_kept) on timsTOF minus on the other device, and whether
   the lost peak shows on one device only. Stratified by energy band, size band and compound groups.
2. A non-linear device map: every peak of the other device's spectrum, with the structure's and the fragment's
   features, against its intensity on timsTOF (log ratio where matched, presence otherwise): LightGBM against ridge,
   five folds by structure, generic features against generic plus the structure's groups and size; within-device
   pairs fit the same way as the control; each other-device spectrum transformed by the held-out models and its
   cosine to the timsTOF spectrum read against the untransformed one.
3. The simulators on timsTOF: the panel answers' kept predictions (turhantas/casmi26-simdump) against their measured
   spectra: which predicted peaks go missing (by relative m/z, intensity, loss, size, groups); whether a missing
   strong peak has a measured peak one known loss above it (the group kept on timsTOF); the predicted loss series
   against the measured; and whether the device map's presence probability tells missing from present better than
   the predicted intensity.

Usage (Kaggle, CPU): python3 scripts/kaggle/job_on_kaggle.py --kernel turhantas/casmi26-job-device
    --dataset turhantas/casmi26-simdump --only scripts/studies/isomer_taxonomy.py --only scripts/studies/isomer_features.py
    --only scripts/studies/isomer_class_rules.py --only scripts/studies/isomer_spectral_veto.py --only scripts/studies/isomer_chain_filter.py
    --only scripts/studies/device_patterns.py scripts/studies/device_patterns.py [--smoke]
Writes job/device_patterns.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isomer_chain_filter as chain  # noqa: E402
import isomer_class_rules as rules  # noqa: E402
import isomer_spectral_veto as veto  # noqa: E402
import isomer_taxonomy as tax  # noqa: E402

RDLogger.DisableLog("rdApp.*")
OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output/device")
SMOKE = "--smoke" in sys.argv
SEED = 19
MAX_PAIRS = 250 if SMOKE else 9000  # per pair type
PANEL_MOLECULES = 25 if SMOKE else None
FLOOR = 0.02  # relative intensity a peak needs for the loss reading (the devices' noise floors differ below it)
MAP_FLOOR = 0.01  # and for the device map
TOL_DA, TOL_PPM = 0.01, 20.0  # one peak across two spectra
LOSS_TOL = (chain.TOLERANCE_DA, chain.TOLERANCE_PPM)  # one neutral between two peaks of a spectrum
SHIFT = {"[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989218}
DEVICES = ("timsTOF", "Orbitrap", "QTOF")
CROSS = ("timsTOF-Orbitrap", "timsTOF-QTOF")
WITHIN = ("timsTOF-timsTOF", "Orbitrap-Orbitrap", "QTOF-QTOF")
ORBITRAP = ("orbitrap", "exactive", "lumos", "fusion", "eclipse", "astral", "qft", "itft", "ft-ms", "ftms", "hcd",
            "velos", "elite", "tribrid")
QTOF = ("qtof", "q-tof", "tof", "maxis", "impact", "compact", "synapt", "xevo", "tripletof", "triple tof", "5600",
        "6600", "6530", "6540", "6545", "6550", "zeno")
SUGAR_GROUPS = ("hexose", "deoxyhexose", "pentose", "uronic")
FLAGS = {
    "glycoside": lambda f: any(f["g_" + s] for s in SUGAR_GROUPS),
    "acid": lambda f: f["g_HCOOH"] > 0,
    "methoxy": lambda f: f["g_CH3OH"] > 0,
    "nitrogen": lambda f: f["n_N"] > 0,
    "aromatic_2plus": lambda f: f["aromatic_rings"] >= 2,
    "no_aromatic": lambda f: f["aromatic_rings"] == 0,
}
T0 = time.time()


def stamp(message: str) -> None:
    print(f"[{time.time() - T0:7.1f} s] {message}", flush=True)


def device_of(library, instrument) -> str:
    if library in ("enveda-180", "enveda-np-examples"):
        return "timsTOF"
    text = str(instrument or "").lower()
    if "tims" in text:
        return "timsTOF"
    if any(k in text for k in ORBITRAP):
        return "Orbitrap"
    if any(k in text for k in QTOF):
        return "QTOF"
    return "other"


def energy_band(bucket: float) -> str:
    return "<=25 eV" if bucket <= 25 else "30-45 eV" if bucket <= 45 else ">=50 eV"


def size_band(mass: float) -> str:
    return "<300" if mass < 300 else "300-500" if mass < 500 else ">=500"


def read_meta() -> pd.DataFrame:
    columns = ["ingest_lib", "inchikey14", "normalized_smiles", "molecular_formula", "ionization_mode",
               "instrument_type", "adduct", "precursor_mz", "collision_energy_ev", "collision_energy_orig_units"]
    table = pq.read_table(tax.TRAIN, columns=columns)
    energies = table.column("collision_energy_ev").combine_chunks()
    lengths = pc.list_value_length(energies).fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
    flat = np.append(pc.list_flatten(energies).to_numpy(zero_copy_only=False).astype(float), 0.0)
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    sums = np.add.reduceat(flat, offsets[:-1])
    frame = table.drop(["collision_energy_ev"]).to_pandas()
    frame["ce_n"] = lengths
    frame["ce"] = np.where(lengths > 0, sums / np.maximum(lengths, 1), np.nan)
    frame["row"] = np.arange(len(frame))
    combos = frame[["ingest_lib", "instrument_type"]].drop_duplicates()
    mapping = {(l, i): device_of(l, i) for l, i in combos.itertuples(index=False)}
    frame["device"] = [mapping[(l, i)] for l, i in zip(frame["ingest_lib"], frame["instrument_type"])]
    return frame


def describe_devices(meta: pd.DataFrame, report: dict) -> None:
    counts = meta.groupby(["device", "ingest_lib", "instrument_type"], dropna=False, observed=True).size()
    counts = counts.sort_values(ascending=False)
    report["mapping"] = [[d, str(l), str(i), int(n)] for (d, l, i), n in counts.head(80).items()]
    units = meta.groupby(["device", "ingest_lib", "collision_energy_orig_units"], dropna=False, observed=True).size()
    report["energy_units"] = [[d, str(l), str(u), int(n)] for (d, l, u), n in
                              units.sort_values(ascending=False).head(60).items()]
    single = meta[meta["ce_n"] == 1]
    report["single_energy_spectra"] = {d: int((single["device"] == d).sum()) for d in DEVICES}
    report["energy_quantiles"] = {d: [round(float(v), 1) for v in
                                      single.loc[single["device"] == d, "ce"].quantile([0.1, 0.5, 0.9])]
                                  for d in DEVICES if (single["device"] == d).any()}
    stamp(f"devices: {json.dumps(report['single_energy_spectra'])}")


_FEATURES: dict = {}


def features_of(smiles):
    """The structure's size, ring, element and leaving-group counts (the chain study's SMARTS and sugar units)"""
    if smiles in _FEATURES:
        return _FEATURES[smiles]
    molecule = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    out = None
    if molecule is not None:
        try:
            groups = chain.groups_of(smiles) or {}
        except Exception:  # noqa: BLE001 - a structure the group finder cannot read keeps no groups
            groups = {}
        atoms = [a.GetAtomicNum() for a in molecule.GetAtoms()]
        out = {"heavy": molecule.GetNumHeavyAtoms(), "rings": molecule.GetRingInfo().NumRings(),
               "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(molecule), "n_N": atoms.count(7),
               "n_O": atoms.count(8), "n_S": atoms.count(16), "n_hal": sum(a in (9, 17, 35, 53) for a in atoms),
               "mass": Descriptors.ExactMolWt(molecule)}
        for name in chain.NEUTRAL_NAMES:
            out["g_" + name] = len(groups.get(name, []))
    _FEATURES[smiles] = out
    return out


def flags_of(features: dict) -> list[str]:
    return [name for name, test in FLAGS.items() if test(features)]


def tol_of(mz, da: float, ppm: float):
    return np.maximum(da, np.asarray(mz, float) * ppm * 1e-6)


def clean(mz: np.ndarray, intensity: np.ndarray, precursor: float, floor: float):
    keep = np.isfinite(mz) & np.isfinite(intensity) & (intensity > 0) & (mz <= precursor + 1.5)
    mz, intensity = mz[keep], intensity[keep]
    if not len(intensity):
        return mz, intensity
    intensity = intensity / intensity.max()
    keep = intensity >= floor
    mz, intensity = mz[keep], intensity[keep]
    if len(mz) > 150:
        top = np.argsort(intensity)[-150:]
        mz, intensity = mz[top], intensity[top]
    order = np.argsort(mz, kind="stable")
    return mz[order], intensity[order]


def match(mz_a: np.ndarray, mz_b: np.ndarray):
    """One-to-one peak pairs (index in a, index in b) within the cross-spectrum tolerance, closest first"""
    if not len(mz_a) or not len(mz_b):
        return np.zeros(0, int), np.zeros(0, int)
    distance = np.abs(mz_a[:, None] - mz_b[None, :])
    i, j = np.nonzero(distance <= tol_of(np.maximum(mz_a[:, None], mz_b[None, :]), TOL_DA, TOL_PPM))
    used_a, used_b, keep = set(), set(), []
    for k in np.argsort(distance[i, j], kind="stable"):
        if i[k] in used_a or j[k] in used_b:
            continue
        used_a.add(i[k])
        used_b.add(j[k])
        keep.append(k)
    keep = np.array(keep, int)
    return i[keep], j[keep]


def cosine(mz_a, it_a, mz_b, it_b) -> float:
    if not len(mz_a) or not len(mz_b):
        return float("nan")
    i, j = match(mz_a, mz_b)
    wa, wb = np.sqrt(it_a), np.sqrt(it_b)
    na, nb = float(np.sqrt((wa ** 2).sum())), float(np.sqrt((wb ** 2).sum()))
    if na == 0 or nb == 0:
        return float("nan")
    return float((wa[i] * wb[j]).sum() / (na * nb))


def nearest(mz: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """For each target m/z, the index of a peak within the loss tolerance of it, or -1"""
    targets = np.asarray(targets, float)
    if not len(mz) or not len(targets):
        return np.full(len(targets), -1)
    if len(mz) == 1:
        pick = np.zeros(len(targets), int)
    else:
        at = np.clip(np.searchsorted(mz, targets), 1, len(mz) - 1)
        left, right = at - 1, at
        pick = np.where(np.abs(mz[left] - targets) <= np.abs(mz[right] - targets), left, right)
    return np.where(np.abs(mz[pick] - targets) <= tol_of(targets, *LOSS_TOL), pick, -1)


def bootstrap(values: np.ndarray, rng, n: int = 1000) -> list:
    values = np.asarray(values, float)
    if len(values) < 5:
        return [None, None]
    medians = np.median(values[rng.integers(0, len(values), size=(n, len(values)))], axis=1)
    return [round(float(np.quantile(medians, 0.025)), 3), round(float(np.quantile(medians, 0.975)), 3)]


# ---------------------------------------------------------------- pairs

def build_pairs(meta: pd.DataFrame, rng, report: dict) -> pd.DataFrame:
    panel_keys = set(meta.loc[meta["ingest_lib"] == "enveda-np-examples", "inchikey14"].dropna())
    base = meta[meta["adduct"].isin(["[M+H]+", "[M-H]-"]) & (meta["ce_n"] == 1) & meta["ce"].notna()
                & meta["inchikey14"].notna() & (meta["device"] != "other")
                & (meta["ingest_lib"] != "enveda-np-examples") & ~meta["inchikey14"].isin(panel_keys)].copy()
    base["bucket"] = (np.round(base["ce"] / 5) * 5).astype(int)
    tims_keys = set(base.loc[base["device"] == "timsTOF", "inchikey14"])
    base = base[base["inchikey14"].isin(tims_keys)]
    stamp(f"pairs: {len(base):,} single-energy spectra of {len(tims_keys):,} structures timsTOF holds")
    found = {t: [] for t in CROSS + WITHIN}
    for (key, adduct, bucket), group in base.groupby(["inchikey14", "adduct", "bucket"], sort=False):
        if len(group) < 2:
            continue
        devices, rows = group["device"].to_numpy(), group["row"].to_numpy()
        smiles = group["normalized_smiles"].iloc[0]
        tims = rows[devices == "timsTOF"]
        for other in ("Orbitrap", "QTOF"):
            others = rows[devices == other]
            if len(tims) and len(others):
                found[f"timsTOF-{other}"].append((key, adduct, int(bucket), int(rng.choice(tims)),
                                                  int(rng.choice(others)), smiles))
        for device in DEVICES:
            same = rows[devices == device]
            if len(same) >= 2:
                a, b = rng.choice(same, size=2, replace=False)
                found[f"{device}-{device}"].append((key, adduct, int(bucket), int(a), int(b), smiles))
    report["pairs_available"] = {t: len(v) for t, v in found.items()}
    stamp(f"pairs available: {json.dumps(report['pairs_available'])}")
    frames = []
    for kind, rows in found.items():
        if not rows:
            continue
        frame = pd.DataFrame(rows, columns=["key", "adduct", "bucket", "row_a", "row_b", "smiles"])
        if len(frame) > MAX_PAIRS:
            frame = frame.sample(n=MAX_PAIRS, random_state=SEED)
        frame["kind"] = kind
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- 1. loss patterns

def loss_read(a, b, features: dict) -> dict:
    """Per neutral the structure can lose: (median delta over the series both spectra show, or None,
    [lost peak on both, on a only, on b only]) over the kept fragments matched between the spectra"""
    (mz_a, it_a), (mz_b, it_b) = a, b
    i, j = match(mz_a, mz_b)
    out = {}
    if not len(i):
        return out
    for name, mass in zip(chain.NEUTRAL_NAMES, chain.NEUTRAL_MASSES):
        if not features.get("g_" + name):
            continue
        keep = mz_a[i] > mass + 20
        if not keep.any():
            continue
        ia, jb = i[keep], j[keep]
        la, lb = nearest(mz_a, mz_a[ia] - mass), nearest(mz_b, mz_b[jb] - mass)
        has_a, has_b = la >= 0, lb >= 0
        counts = [int((has_a & has_b).sum()), int((has_a & ~has_b).sum()), int((~has_a & has_b).sum())]
        if not any(counts):
            continue
        both = has_a & has_b
        delta = None
        if both.any():
            ratio_a = np.log2(it_a[la[both]] / it_a[ia[both]])
            ratio_b = np.log2(it_b[lb[both]] / it_b[jb[both]])
            delta = float(np.median(ratio_a - ratio_b))
        out[name] = (delta, counts)
    return out


def summarize(rows: pd.DataFrame, rng) -> dict:
    deltas = rows["delta"].dropna().to_numpy(float)
    both, only_a, only_b = (int(rows[c].sum()) for c in ("both", "only_a", "only_b"))
    median = float(np.median(deltas)) if len(deltas) else None
    return {"pairs": int(len(rows)), "with_delta": int(len(deltas)),
            "median": None if median is None else round(median, 3), "ci": bootstrap(deltas, rng),
            "same_sign": None if median is None or median == 0 else
            round(float(np.mean(np.sign(deltas) == np.sign(median))), 3),
            "iqr": None if len(deltas) < 5 else [round(float(q), 3) for q in np.quantile(deltas, [0.25, 0.75])],
            "lost_both": both, "lost_tims_only": only_a, "lost_other_only": only_b}


def passes(summary: dict, n_min: int = 50) -> bool:
    lo, hi = summary["ci"]
    return (summary["with_delta"] >= n_min and summary["median"] is not None and abs(summary["median"]) >= 1.0
            and lo is not None and (lo > 0 or hi < 0) and (summary["same_sign"] or 0) >= 0.7)


def loss_patterns(pairs: pd.DataFrame, spectra: dict, rng, report: dict) -> pd.DataFrame:
    records, similarity = [], []
    for p in pairs.itertuples(index=False):
        features = features_of(p.smiles)
        if features is None:
            continue
        precursor = features["mass"] + SHIFT[p.adduct]
        a = clean(*spectra[p.row_a], precursor, FLOOR)
        b = clean(*spectra[p.row_b], precursor, FLOOR)
        if len(a[0]) < 2 or len(b[0]) < 2:
            continue
        similarity.append({"kind": p.kind, "band": energy_band(p.bucket), "cosine": cosine(*a, *b)})
        flags = flags_of(features)
        for name, (delta, counts) in loss_read(a, b, features).items():
            records.append({"kind": p.kind, "key": p.key, "loss": name, "delta": delta, "both": counts[0],
                            "only_a": counts[1], "only_b": counts[2], "band": energy_band(p.bucket),
                            "size": size_band(features["mass"]), "flags": flags})
    sim = pd.DataFrame(similarity)
    report["cosine"] = {kind: {band: [round(float(v), 3) for v in rows["cosine"].dropna().quantile([0.25, 0.5, 0.75])]
                               + [int(rows["cosine"].notna().sum())]
                               for band, rows in by_kind.groupby("band")}
                        for kind, by_kind in sim.groupby("kind")}
    frame = pd.DataFrame(records)
    if frame.empty:
        report["losses"], report["losses_passing"], report["loss_bar"] = {}, {}, {kind: False for kind in CROSS}
        stamp("loss patterns: no readings")
        return frame
    out, flagged = {}, {}
    for kind, by_kind in frame.groupby("kind"):
        out[kind] = {}
        for loss, rows in by_kind.groupby("loss"):
            entry = {"all": summarize(rows, rng)}
            for column in ("band", "size"):
                for value, part in rows.groupby(column):
                    if len(part) >= 20:
                        entry[f"{column}:{value}"] = summarize(part, rng)
            for flag in FLAGS:
                part = rows[[flag in f for f in rows["flags"]]]
                if len(part) >= 20:
                    entry[f"group:{flag}"] = summarize(part, rng)
            out[kind][loss] = entry
            if kind in CROSS:
                hits = [stratum for stratum, s in entry.items() if passes(s)]
                if hits:
                    flagged.setdefault(kind, {})[loss] = hits
    report["losses"] = out
    report["losses_passing"] = flagged
    report["loss_bar"] = {kind: len(flagged.get(kind, {})) >= 3 for kind in CROSS}
    stamp(f"loss patterns: {len(frame):,} structure-pair readings; passing {json.dumps(flagged)[:600]}")
    return frame


# ---------------------------------------------------------------- 2. the device map

GENERIC = ["ce", "frag_mz", "rel", "loss", "is_precursor", "log_it", "rank", "n_peaks", "negative"]


def molecule_columns() -> list[str]:
    return ["precursor", "heavy", "rings", "aromatic_rings", "n_N", "n_O", "n_S", "n_hal"] + \
        ["g_" + n for n in chain.NEUTRAL_NAMES]


def peak_rows(pair_id: int, key: str, ce: float, adduct: str, features: dict, precursor: float, b) -> pd.DataFrame:
    """One row per peak of spectrum b (the spectrum to be transformed), with the fragment's and structure's features"""
    mz, it = b
    order = np.argsort(-it, kind="stable")
    rank = np.empty(len(it), float)
    rank[order] = np.arange(len(it)) / max(len(it) - 1, 1)
    frame = pd.DataFrame({"pair": pair_id, "key": key, "ce": float(ce), "frag_mz": mz, "rel": mz / precursor,
                          "loss": precursor - mz, "is_precursor": (np.abs(precursor - mz) < 1.5).astype(float),
                          "log_it": np.log2(it), "rank": rank, "n_peaks": float(len(it)),
                          "negative": float(adduct.endswith("-")), "precursor": precursor})
    for column in molecule_columns()[1:]:
        frame[column] = float(features[column])
    return frame


def map_table(pairs: pd.DataFrame, spectra: dict, kind: str):
    rows, spectra_of = [], {}
    for pair_id, p in enumerate(pairs[pairs["kind"] == kind].itertuples(index=False)):
        features = features_of(p.smiles)
        if features is None:
            continue
        precursor = features["mass"] + SHIFT[p.adduct]
        a = clean(*spectra[p.row_a], precursor, MAP_FLOOR)
        b = clean(*spectra[p.row_b], precursor, MAP_FLOOR)
        if len(a[0]) < 2 or len(b[0]) < 2:
            continue
        frame = peak_rows(pair_id, p.key, p.bucket, p.adduct, features, precursor, b)
        i, j = match(*([a[0], b[0]]))
        target = np.full(len(b[0]), np.nan)
        target[j] = np.log2(a[1][i] / b[1][j])
        frame["present"] = np.isfinite(target).astype(int)
        frame["target"] = target
        rows.append(frame)
        spectra_of[pair_id] = (a, b)
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), spectra_of


def fit_map(table: pd.DataFrame, spectra_of: dict, rng, label: str) -> dict:
    """Five folds by structure: ridge and LightGBM on the log ratio of matched peaks, LightGBM on presence; generic
    features against generic plus the structure's; the held-out transform's cosine change"""
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import r2_score, roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    full = GENERIC + molecule_columns()
    keys = table["key"].to_numpy()
    folds = list(GroupKFold(n_splits=5).split(table, groups=keys))
    matched = table["present"].to_numpy() == 1
    y = table["target"].to_numpy()
    present = table["present"].to_numpy()
    oof = {name: np.full(len(table), np.nan) for name in ("ridge", "gbm_generic", "gbm_full", "p_generic", "p_full",
                                                         "logit_full")}
    gain = np.zeros(len(full))
    gain_presence = np.zeros(len(full))
    params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=60, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, n_jobs=4, verbose=-1, random_state=SEED)
    for train, test in folds:
        tr = train[matched[train]]
        x_tr, x_te = table.iloc[tr], table.iloc[test]
        scaler = StandardScaler().fit(x_tr[full])
        ridge = Ridge(alpha=1.0).fit(scaler.transform(x_tr[full]), y[tr])
        oof["ridge"][test] = ridge.predict(scaler.transform(x_te[full]))
        for name, columns in (("gbm_generic", GENERIC), ("gbm_full", full)):
            model = lgb.LGBMRegressor(**params).fit(x_tr[columns], y[tr])
            oof[name][test] = model.predict(x_te[columns])
            if name == "gbm_full":
                gain += model.booster_.feature_importance(importance_type="gain")
        x_all = table.iloc[train]
        for name, columns in (("p_generic", GENERIC), ("p_full", full)):
            model = lgb.LGBMClassifier(**params).fit(x_all[columns], present[train])
            oof[name][test] = model.predict_proba(x_te[columns])[:, 1]
            if name == "p_full":
                gain_presence += model.booster_.feature_importance(importance_type="gain")
        scaler_all = StandardScaler().fit(x_all[full])
        logit = LogisticRegression(max_iter=300).fit(scaler_all.transform(x_all[full]), present[train])
        oof["logit_full"][test] = logit.predict_proba(scaler_all.transform(x_te[full]))[:, 1]
    out = {"peaks": int(len(table)), "matched": int(matched.sum()), "structures": int(len(set(keys))),
           "pairs": int(table["pair"].nunique())}
    out["r2"] = {name: round(float(r2_score(y[matched], oof[name][matched])), 4)
                 for name in ("ridge", "gbm_generic", "gbm_full")}
    out["auc_presence"] = {name: round(float(roc_auc_score(present, oof[name])), 4)
                           for name in ("p_generic", "p_full", "logit_full")}
    out["auc_presence"]["intensity_only"] = round(float(roc_auc_score(present, table["log_it"])), 4)
    out["importance_ratio"] = sorted(([c, round(float(g / max(gain.sum(), 1e-9)), 4)] for c, g in zip(full, gain)),
                                     key=lambda r: -r[1])[:15]
    out["importance_presence"] = sorted(([c, round(float(g / max(gain_presence.sum(), 1e-9)), 4)]
                                         for c, g in zip(full, gain_presence)), key=lambda r: -r[1])[:15]
    # the shape of the map: mean held-out predicted ratio by energy band, size band and relative m/z
    shape = table.assign(pred=oof["gbm_full"], band=[energy_band(c) for c in table["ce"]],
                         size=[size_band(m) for m in table["precursor"]],
                         relbin=pd.cut(table["rel"], [0, 0.2, 0.4, 0.6, 0.8, 0.97, 1.05], labels=False))
    out["shape"] = {column: {str(k): [round(float(v["pred"].mean()), 3), round(float(np.nanmean(v["target"])), 3)
                                      if v["present"].any() else None, int(len(v))]
                             for k, v in shape.groupby(column)} for column in ("band", "size", "relbin")}
    # the transform: each held-out spectrum b scaled by the predicted ratio and presence, against a
    changes = []
    table = table.assign(scale=np.power(2.0, oof["gbm_full"]) * oof["p_full"])
    for pair_id, rows in table.groupby("pair"):
        a, b = spectra_of[pair_id]
        before = cosine(*a, *b)
        after = cosine(a[0], a[1], b[0], b[1] * rows["scale"].to_numpy())
        if np.isfinite(before) and np.isfinite(after):
            changes.append(after - before)
    changes = np.array(changes)
    out["cosine_change"] = {"median": round(float(np.median(changes)), 4), "ci": bootstrap(changes, rng),
                            "mean": round(float(changes.mean()), 4), "pairs": int(len(changes))}
    stamp(f"device map {label}: R2 {out['r2']}, presence AUC {out['auc_presence']}, cosine change "
          f"{out['cosine_change']}")
    return out


def presence_model(table: pd.DataFrame):
    """The presence model on every row of a cross-device table, for the simulators' predicted peaks"""
    import lightgbm as lgb
    params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=60, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, n_jobs=4, verbose=-1, random_state=SEED)
    columns = GENERIC + molecule_columns()
    return lgb.LGBMClassifier(**params).fit(table[columns], table["present"].to_numpy()), columns


# ---------------------------------------------------------------- 3. the simulators on timsTOF

def simulators(meta: pd.DataFrame, models: dict, flagged: dict, rng, report: dict) -> None:
    from sklearn.metrics import roc_auc_score
    run = rules.located_run("casmi26-simdump")
    molecules = pd.read_parquet(run / "molecules.parquet").drop_duplicates("molecule")
    if PANEL_MOLECULES:
        molecules = molecules.head(PANEL_MOLECULES)
    loaded = veto.load_predictions(run)
    measured = veto.measured_spectra(loaded, molecules, True, meta, report.setdefault("measured", {}))
    answers = veto.answers_of(meta, set(molecules["inchikey14"]), panel=True)
    answer_keys = {key: tax.metric_key(smiles) for key, smiles in answers.items()}
    formula_of = lambda s: rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) else None
    candidates = {}
    for mid, key in zip(molecules["molecule"].astype(str), molecules["inchikey14"]):
        answer = answers.get(key)
        if answer is None:
            continue
        target_formula = formula_of(answer)
        names = set(loaded["ice"][1].get(mid, {})) | set(loaded["gl"][1].get(mid, {}))
        candidates[mid] = [s for s in names if formula_of(s) == target_formula]
    keyed = tax.keyed(sorted({s for v in candidates.values() for s in v}))
    rows, series_rows = [], []
    for mid, key in zip(molecules["molecule"].astype(str), molecules["inchikey14"]):
        hits = [s for s in candidates.get(mid, []) if keyed.get(s) == answer_keys.get(key)]
        if not hits:
            continue
        answer = hits[0]
        features = features_of(answer)
        if features is None:
            continue
        flags = flags_of(features)
        for model in ("ice", "gl"):
            plan = loaded[model][0].get(mid)
            prediction = loaded[model][1].get(mid, {}).get(answer)
            if not plan or prediction is None or len(prediction) != len(plan):
                continue
            for s, (query_mz, _, adduct, _, energy) in enumerate(plan):
                found = prediction[s]
                m_rel = measured.get((model, mid, s))
                if found is None or m_rel is None or adduct not in SHIFT:
                    continue
                pmz, pit = np.asarray(found[0], float), np.asarray(found[1], float)
                ok = np.isfinite(pmz) & np.isfinite(pit) & (pit > 0)
                pmz, pit = pmz[ok], pit[ok]
                if not len(pit):
                    continue
                pit = pit / pit.max()
                keep = pit >= 0.05
                pmz, pit = pmz[keep], pit[keep]
                order = np.argsort(pmz)
                pmz, pit = pmz[order], pit[order]
                qmz = np.asarray(query_mz, float)
                q_order = np.argsort(qmz)
                qmz, m_rel_sorted = qmz[q_order], np.asarray(m_rel, float)[q_order]
                present_peaks = m_rel_sorted >= 0.01
                mmz, mit = qmz[present_peaks], m_rel_sorted[present_peaks]
                precursor = features["mass"] + SHIFT[adduct]
                d = np.abs(pmz[:, None] - mmz[None, :]) if len(mmz) else np.zeros((len(pmz), 0))
                hit = (d <= tol_of(pmz[:, None], TOL_DA, TOL_PPM)).any(axis=1) if len(mmz) else np.zeros(len(pmz), bool)
                strong_mmz = mmz[mit >= 0.05]
                above = np.zeros(len(pmz), bool)
                above_name = np.array([""] * len(pmz), dtype=object)
                for name, mass in zip(chain.NEUTRAL_NAMES, chain.NEUTRAL_MASSES):
                    near = nearest(strong_mmz, pmz + mass) >= 0 if len(strong_mmz) else np.zeros(len(pmz), bool)
                    above_name[near & ~above] = name
                    above |= near
                first_loss = np.array([""] * len(pmz), dtype=object)
                for name, mass in zip(chain.NEUTRAL_NAMES, chain.NEUTRAL_MASSES):
                    close = np.abs(precursor - mass - pmz) <= tol_of(pmz, *LOSS_TOL)
                    first_loss[close & (first_loss == "")] = name
                rank = np.empty(len(pit), float)
                rank[np.argsort(-pit, kind="stable")] = np.arange(len(pit)) / max(len(pit) - 1, 1)
                for k in range(len(pmz)):
                    rows.append({"model": model, "mid": mid, "key": key, "pred": float(pit[k]), "present": bool(hit[k]),
                                 "rel": float(pmz[k] / precursor), "first_loss": first_loss[k],
                                 "above": bool(above[k]), "above_name": above_name[k], "size": size_band(features["mass"]),
                                 "flags": flags, "ce": float(energy or 0.0), "frag_mz": float(pmz[k]),
                                 "loss": float(precursor - pmz[k]), "is_precursor": float(abs(precursor - pmz[k]) < 1.5),
                                 "log_it": float(np.log2(pit[k])), "rank": float(rank[k]), "n_peaks": float(len(pit)),
                                 "negative": float(adduct.endswith("-")), "precursor": precursor,
                                 **{c: float(features[c]) for c in molecule_columns()[1:]}})
                # the predicted loss series against the measured: lost and kept both predicted, kept measured
                for name, mass in zip(chain.NEUTRAL_NAMES, chain.NEUTRAL_MASSES):
                    if not features.get("g_" + name):
                        continue
                    lost = nearest(pmz, pmz - mass)
                    for kept_index in np.flatnonzero((lost >= 0) & hit):
                        lost_index = lost[kept_index]
                        m_kept = mit[np.argmin(np.abs(mmz - pmz[kept_index]))]
                        m_lost_idx = nearest(mmz, np.array([pmz[lost_index]]))[0]
                        m_lost = mit[m_lost_idx] if m_lost_idx >= 0 else 0.0
                        series_rows.append({"model": model, "loss": name,
                                            "pred_ratio": float(np.log2(pit[lost_index] / pit[kept_index])),
                                            "lost_measured": bool(m_lost_idx >= 0),
                                            "meas_ratio": float(np.log2(m_lost / m_kept)) if m_lost > 0 else None})
    frame = pd.DataFrame(rows)
    out = {"predicted_peaks": int(len(frame)), "molecules": int(frame["mid"].nunique()) if len(frame) else 0}
    if frame.empty:
        report["simulators"] = out
        return
    frame["pred_band"] = pd.cut(frame["pred"], [0, 0.2, 0.5, 1.01], labels=["5-20%", "20-50%", ">=50%"])
    frame["rel_bin"] = pd.cut(frame["rel"], [0, 0.2, 0.4, 0.6, 0.8, 0.97, 1.05],
                              labels=["<0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-0.97", "precursor"])
    for model, part in frame.groupby("model"):
        entry = {}
        entry["missing_by_pred_band"] = {str(k): [round(float(1 - v["present"].mean()), 3), int(len(v))]
                                         for k, v in part.groupby("pred_band", observed=True)}
        strong = part[part["pred"] >= 0.2]
        entry["missing_strong_by_rel"] = {str(k): [round(float(1 - v["present"].mean()), 3), int(len(v))]
                                          for k, v in strong.groupby("rel_bin", observed=True)}
        entry["missing_strong_by_size"] = {str(k): [round(float(1 - v["present"].mean()), 3), int(len(v))]
                                           for k, v in strong.groupby("size")}
        entry["missing_strong_by_group"] = {flag: [round(float(1 - v["present"].mean()), 3), int(len(v))]
                                            for flag in FLAGS
                                            for v in [strong[[flag in f for f in strong["flags"]]]] if len(v) >= 20}
        entry["missing_strong_by_first_loss"] = {str(k): [round(float(1 - v["present"].mean()), 3), int(len(v))]
                                                 for k, v in strong.groupby("first_loss") if len(v) >= 10}
        missing_strong, present_strong = strong[~strong["present"]], strong[strong["present"]]
        entry["one_loss_above"] = {
            "missing_strong": [round(float(missing_strong["above"].mean()), 3), int(len(missing_strong))],
            "present_strong": [round(float(present_strong["above"].mean()), 3), int(len(present_strong))],
            "missing_by_loss": missing_strong.loc[missing_strong["above"], "above_name"].value_counts().head(12).to_dict()}
        entry["auc_missing"] = {"intensity_only": round(float(roc_auc_score(part["present"], part["log_it"])), 4)}
        for kind, (model_fit, columns) in models.items():
            p = model_fit.predict_proba(part[columns])[:, 1]
            entry["auc_missing"][f"map {kind}"] = round(float(roc_auc_score(part["present"], p)), 4)
            entry["auc_missing"][f"intensity x map {kind}"] = round(float(roc_auc_score(part["present"], part["pred"] * p)), 4)
        out[model] = entry
    series = pd.DataFrame(series_rows)
    if not series.empty:
        out["series"] = {}
        for (model, loss), part in series.groupby(["model", "loss"]):
            both = part[part["meas_ratio"].notna()]
            out["series"].setdefault(model, {})[loss] = {
                "pairs": int(len(part)), "lost_missing_share": round(float(1 - part["lost_measured"].mean()), 3),
                "measured_minus_predicted": None if len(both) < 5 else round(float(np.median(both["meas_ratio"] - both["pred_ratio"])), 3),
                "ci": bootstrap((both["meas_ratio"] - both["pred_ratio"]).to_numpy(float), rng) if len(both) >= 5 else [None, None]}
    report["simulators"] = out
    stamp(f"simulators: {json.dumps({m: out[m]['auc_missing'] for m in ('ice', 'gl') if m in out})}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    report = {"smoke": SMOKE, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    meta = read_meta()
    stamp(f"meta: {len(meta):,} spectra")
    describe_devices(meta, report)
    pairs = build_pairs(meta, rng, report)
    spectra = tax.read_peaks(np.concatenate([pairs["row_a"], pairs["row_b"]]).astype(int))
    stamp(f"peaks of {len(spectra):,} spectra read")
    loss_patterns(pairs, spectra, rng, report)
    (OUT / "device_patterns.json").write_text(json.dumps(report, indent=1, default=str))
    report["map"], presence = {}, {}
    for kind in CROSS + WITHIN:
        table, spectra_of = map_table(pairs, spectra, kind)
        if len(table) < 2000 or table["key"].nunique() < 50:
            report["map"][kind] = {"skipped": int(len(table))}
            continue
        report["map"][kind] = fit_map(table, spectra_of, rng, kind)
        if kind in CROSS:
            presence[kind] = presence_model(table)
        (OUT / "device_patterns.json").write_text(json.dumps(report, indent=1, default=str))
    control = max((report["map"].get(k, {}).get("r2", {}).get("gbm_full", 0.0) for k in WITHIN), default=0.0)
    control_cos = max((report["map"].get(k, {}).get("cosine_change", {}).get("median", 0.0) for k in WITHIN),
                      default=0.0)
    report["map_bar"] = {kind: {"r2_over_control": round(report["map"][kind]["r2"]["gbm_full"] - control, 4),
                                "nonlinear": round(report["map"][kind]["r2"]["gbm_full"] - report["map"][kind]["r2"]["ridge"], 4),
                                "cosine_over_control": round(report["map"][kind]["cosine_change"]["median"] - control_cos, 4),
                                "passes": bool(report["map"][kind]["r2"]["gbm_full"] - control >= 0.10
                                               and report["map"][kind]["cosine_change"]["median"] - control_cos >= 0.03
                                               and (report["map"][kind]["cosine_change"]["ci"][0] or 0) > 0)}
                         for kind in CROSS if "r2" in report["map"].get(kind, {})}
    stamp(f"map bar: {json.dumps(report['map_bar'])}")
    simulators(meta, presence, report.get("losses_passing", {}), rng, report)
    report["seconds"] = round(time.time() - T0, 1)
    (OUT / "device_patterns.json").write_text(json.dumps(report, indent=1, default=str))
    stamp("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
