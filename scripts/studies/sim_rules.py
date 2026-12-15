#!/usr/bin/env python3
"""The user's simple protocols for the simulators' predicted spectra (remove, soften, shift), the library energy census
and the hard-isomer table (docs/device-patterns.md, 20 Nov; fixed before any reading).

Default run: the shift table read on the enveda-180 training structures (turhantas/casmi26-ensim, never the panel),
the negletein example with the simulators' own predictions, the protocols on the panel (bars A and B, as the closed
correction was judged) and on the development splits (reported, not judged), and the library energy census on the
panel's timsTOF queries.
- P1 remove: predicted peaks with no query peak within the runners' tolerance dropped.
- P2 soften: those peaks times SOFT.
- P3 shift: for each loss whose loss product the simulator over-predicts on timsTOF (shift table), the predicted
  product scaled by 2^median and the removed intensity added to the predicted fragment one loss above it.

--table (sim_enveda.py --hard's dumps mounted in turhantas/casmi26-ensim): one multiplier per class of predicted peak
(position bin by energy band), chosen per simulator by coordinate ascent on the true structure's MRR among its hard
isomers on half the structures, read on the other half and once on the panel; the protocols read on the hard
structures too.

Usage (Kaggle, CPU): python3 scripts/kaggle/job_on_kaggle.py --kernel turhantas/casmi26-job-simrules
    --dataset turhantas/casmi26-ensim --dataset turhantas/casmi26-simdump --dataset turhantas/casmi26-devsim
    --only scripts/studies/isomer_taxonomy.py --only scripts/studies/isomer_features.py --only scripts/studies/isomer_class_rules.py
    --only scripts/studies/isomer_spectral_veto.py --only scripts/studies/isomer_chain_filter.py --only scripts/studies/device_patterns.py
    --only scripts/studies/sim_correction.py --only scripts/studies/sim_rules.py scripts/studies/sim_rules.py [--table] [--smoke]
Writes job/sim_rules.json (job/sim_rules_table.json with --table).
"""
import json
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_correction as sc  # noqa: E402  (the runners' scoring, copied and checked against sim0 and sim1)
import isomer_class_rules as rules  # noqa: E402
import isomer_features as feat  # noqa: E402
import isomer_spectral_veto as veto  # noqa: E402
import isomer_taxonomy as tax  # noqa: E402

OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output/simrules")
SMOKE = sc.SMOKE
TABLE = "--table" in sys.argv
SEED = 29
MODELS = (("ice", "sim0"), ("gl", "sim1"))
PROTOCOLS = ("none", "P1", "P2", "P3")
AMPLIFIED = {"P4": 2.0, "P5": 4.0}  # --table: the unmatched peaks weighed up, gated on the hard set first
SOFT = 0.5
SHIFT_MIN_PAIRS = 100
SHIFT_MAX_MEDIAN = -0.3
PAIR_FLOOR = 0.02  # predicted relative intensity both peaks of a shift pair need
LIBRARY_TOL, LIBRARY_PPM = 0.01, 20.0
MATCHED_COSINE = 0.8  # main's POOL_DOC_MATCHED_COSINE
NEGLETEIN = "COc1cc2oc(-c3ccccc3)cc(=O)c2c(O)c1O"  # 5,6-dihydroxy-7-methoxyflavone
OROXYLIN_A = "COc1c(O)cc2oc(-c3ccccc3)cc(=O)c2c1O"  # 5,7-dihydroxy-6-methoxyflavone
POSITION_BINS = (0.2, 0.35, 0.5, 0.65, 0.8, 0.95)  # m/z over precursor m/z; the last bin is the precursor's
ENERGY_BANDS = (30.0, 45.0)  # eV; merged predictions (NaN energy) go with the middle band
MULTIPLIERS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
PASSES = 3
T0 = time.time()


def stamp(message: str) -> None:
    print(f"[{time.time() - T0:7.1f} s] {message}", flush=True)


def save(report: dict, name: str = "sim_rules.json") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(report, indent=1, default=str))


def guarded(report: dict, label: str, function, *args):
    try:
        return function(*args)
    except Exception:  # one section's failure must not lose the others
        report.setdefault("errors", {})[label] = traceback.format_exc()[-3000:]
        stamp(f"{label} failed:\n{report['errors'][label]}")
        return None


# ---------------------------------------------------------------- the shift table (enveda-180 only)

def cleaned(mz, it, precursor: float):
    m1, i1 = sc.clean_peaks(np.asarray(mz, np.float64), np.asarray(it, np.float64), float(precursor), 0.001, 512, 2.0)
    cm, ci = sc.clean_peaks(m1.astype(np.float64), i1.astype(np.float64), float(precursor), 0.001, 512, 2.0)
    return cm.astype(np.float64), ci.astype(np.float64)


def shift_table(meta: pd.DataFrame, excluded: set, rng, report: dict) -> dict:
    """Per simulator and common loss: measured minus predicted log2(I_lost / I_kept) over predicted pairs (both at
    PAIR_FLOOR or more) whose two peaks the measured spectrum holds, on enveda-180 structures; the losses at
    SHIFT_MAX_MEDIAN or lower with SHIFT_MIN_PAIRS pairs or more make the table"""
    run = sc.located("sim_enveda_meta.json")
    described = json.loads((run / "sim_enveda_meta.json").read_text())
    if SMOKE:
        described = {k: described[k] for k in sorted(described, key=lambda k: zlib.crc32(k.encode()))[:300]}
    found = sc.keyed([d["smiles"] for d in described.values()])
    kept = {mid: d for mid, d in described.items() if (found.get(d["smiles"]) or mid) not in excluded}
    report["shift_structures"] = len(kept)
    rows = np.array(sorted({r for d in kept.values() for r in d["rows"]}), int)
    peaks = tax.read_peaks(rows)
    precursor = dict(zip(meta["row"].to_numpy(), meta["precursor_mz"].to_numpy(float)))
    loaded = veto.load_predictions(run)
    table, chosen = {}, {}
    for model, _ in MODELS:
        plans, predictions = loaded[model]
        diffs = {name: [] for name in sc.COMMON}
        for mid, d in kept.items():
            plan, prediction = plans.get(mid), predictions.get(mid, {}).get(d["smiles"])
            if not plan or prediction is None or len(prediction) != len(plan):
                continue
            for s, row in enumerate(d["rows"]):
                if s >= len(plan) or prediction[s] is None:
                    continue
                pm, pi = np.asarray(prediction[s][0], float), np.asarray(prediction[s][1], float)
                ok = np.isfinite(pm) & np.isfinite(pi) & (pi > 0)
                pm, pi = pm[ok], pi[ok]
                if len(pm) < 2:
                    continue
                order = np.argsort(pm, kind="stable")
                pm, pi = pm[order], pi[order]
                rel = pi / pi.max()
                cm, ci = cleaned(peaks[row][0], peaks[row][1], precursor[row])
                if not len(cm):
                    continue
                at = sc.nearest_within(cm, pm, sc.TOL, sc.PPM)
                present = (at >= 0) & (ci[np.maximum(at, 0)] >= sc.FLOOR)
                for name in sc.COMMON:
                    above = sc.nearest_within(pm, pm + sc.MASS[name], sc.TOL, sc.PPM)
                    for i in np.flatnonzero(above >= 0):
                        k = above[i]
                        if k == i or rel[i] < PAIR_FLOOR or rel[k] < PAIR_FLOOR or not (present[i] and present[k]):
                            continue
                        diffs[name].append(np.log2(ci[at[i]] / ci[at[k]]) - np.log2(pi[i] / pi[k]))
        table[model], chosen[model] = {}, []
        for name, values in diffs.items():
            v = np.asarray(values, float)
            if not len(v):
                table[model][name] = {"pairs": 0}
                continue
            medians = np.median(v[rng.integers(0, len(v), size=(300, len(v)))], axis=1) if len(v) >= 5 else v
            table[model][name] = {"pairs": int(len(v)), "median": round(float(np.median(v)), 3),
                                  "ci": [round(float(np.quantile(medians, 0.025)), 3),
                                         round(float(np.quantile(medians, 0.975)), 3)]}
            if len(v) >= SHIFT_MIN_PAIRS and np.median(v) <= SHIFT_MAX_MEDIAN:
                chosen[model].append((name, float(sc.MASS[name]), float(np.median(v))))
        stamp(f"shift table {model}: {json.dumps(table[model])}; chosen {chosen[model]}")
    del loaded
    report["shift_table"] = table
    report["shift_chosen"] = {m: [[n, round(mass, 4), round(med, 3)] for n, mass, med in v] for m, v in chosen.items()}
    return {m: [(mass, med) for _, mass, med in v] for m, v in chosen.items()}


# ---------------------------------------------------------------- the protocols

def query_mz(entry) -> np.ndarray:
    return np.sort(np.asarray(entry[0], np.float64))


def transformed(protocol: str, pm: np.ndarray, pi: np.ndarray, entry, model: str, shifts: dict):
    if protocol in ("P1", "P2", *AMPLIFIED):
        hit = sc.nearest_within(query_mz(entry), pm, sc.TOL, sc.PPM) >= 0
        if protocol == "P1":
            return pm[hit], pi[hit]
        pi = pi.copy()
        pi[~hit] *= SOFT if protocol == "P2" else AMPLIFIED[protocol]
        return pm, pi
    if protocol == "P3":
        order = np.argsort(pm, kind="stable")
        pm, pi = pm[order], pi[order].copy()
        for mass, median in shifts.get(model, []):
            factor = 2.0 ** median
            above = sc.nearest_within(pm, pm + mass, sc.TOL, sc.PPM)
            for i in np.flatnonzero(above >= 0):
                k = above[i]
                if k != i:
                    moved = pi[i] * (1.0 - factor)
                    pi[i] -= moved
                    pi[k] += moved
        return pm, pi
    raise ValueError(protocol)


def scored_with(plan, prediction, protocol: str, model: str, shifts: dict):
    """score()'s mean over the plan's spectra, each prediction changed by the protocol first; a prediction the
    protocol empties scores 0"""
    if protocol == "none":
        return sc.score(plan, prediction)
    if not plan or prediction is None or len(prediction) != len(plan):
        return None
    sims = []
    for s, entry in enumerate(plan):
        found = prediction[s]
        if found is None:
            continue
        pm, pi = np.asarray(found[0], np.float64), np.asarray(found[1], np.float64)
        if not len(pm):
            continue
        pm, pi = transformed(protocol, pm, pi, entry, model, shifts)
        if not len(pm) or not np.isfinite(pi).any() or np.nanmax(pi) <= 0:
            sims.append(0.0)
            continue
        value = sc.similarity(entry, (pm, pi))
        if np.isfinite(value):
            sims.append(value)
    return float(np.mean(sims)) if sims else None


def unmatched_share(plan, prediction):
    """The mean over spectra of the prepared predicted weight with no query peak within the runners' tolerance"""
    shares = []
    for s, entry in enumerate(plan or []):
        found = prediction[s] if prediction is not None and s < len(prediction) else None
        if found is None or not len(found[0]):
            continue
        pm2, pp2 = sc.prep_query(np.asarray(found[0], np.float64), np.asarray(found[1], np.float64), sc.FLOOR, sc.TOPK,
                                 sc.POWER, sc.ENTW)
        if not len(pm2):
            continue
        hit = sc.nearest_within(query_mz(entry), pm2, sc.TOL, sc.PPM) >= 0
        shares.append(float(pp2[~hit].sum() / max(pp2.sum(), 1e-12)))
    return float(np.mean(shares)) if shares else float("nan")


def spectra_of(plan, prediction) -> list:
    """For a figure: each plan spectrum's query and the prepared prediction, each predicted peak flagged matched"""
    out = []
    for s, entry in enumerate(plan or []):
        found = prediction[s] if prediction is not None and s < len(prediction) else None
        qm, qp = np.asarray(entry[0], float), np.asarray(entry[1], float)
        record = {"adduct": str(entry[2]), "instrument": str(entry[3]), "energy": float(entry[4]),
                  "query": [[round(float(m), 4), round(float(p), 5)] for m, p in zip(qm, qp)]}
        if found is not None and len(found[0]):
            pm2, pp2 = sc.prep_query(np.asarray(found[0], np.float64), np.asarray(found[1], np.float64), sc.FLOOR,
                                     sc.TOPK, sc.POWER, sc.ENTW)
            hit = sc.nearest_within(query_mz(entry), pm2, sc.TOL, sc.PPM) >= 0
            record["predicted"] = [[round(float(m), 4), round(float(p), 5), bool(h)] for m, p, h in zip(pm2, pp2, hit)]
            record["similarity"] = round(float(sc.entropy_sim(np.asarray(qm, np.float64), np.asarray(qp, np.float64),
                                                              pm2, pp2, sc.TOL, sc.PPM)), 4)
        out.append(record)
    return out


def paired_change(iso: dict, splits: list, variants, rng) -> dict:
    out = {}
    for model in iso:
        out[model] = {}
        for variant in variants:
            diffs, means = [], []
            for split in splits:
                pairs = np.array([(r[variant], r["none"]) for r in iso[model][split] if np.isfinite(r[variant])])
                if len(pairs):
                    d = pairs[:, 0] - pairs[:, 1]
                    diffs.extend(d)
                    means.append(float(d.mean()))
            out[model][variant] = {"mean_of_splits": round(float(np.mean(means)), 4) if means else None,
                                   "ci": sc.bootstrap_mean(np.array(diffs), rng), "molecules": len(diffs)}
    return out


def bars_for(change: dict, replay: dict) -> dict:
    def strong(v):
        return v["mean_of_splits"] is not None and v["mean_of_splits"] >= 0.02 and v["ci"][0] is not None \
            and v["ci"][0] > 0

    def flat(v):
        return v["mean_of_splits"] is not None and abs(v["mean_of_splits"]) <= 0.005
    ice, gl = change["ice"], change["gl"]
    bar_a = (strong(ice) and strong(gl)) or (strong(ice) and flat(gl)) or (strong(gl) and flat(ice))
    net = sum(replay[s]["up"] - replay[s]["down"] for s in ("novel", "np") if s in replay)
    mean = float(np.mean([replay[s]["mrr_change"] for s in replay]))
    bar_b = net >= 3 and all(replay[s]["mrr_change"] >= 0 for s in ("lowdoc", "outside") if s in replay) \
        and mean >= 0.003
    return {"A": bool(bar_a), "B": bool(bar_b), "novel_np_net": int(net), "mean_panel_change": round(mean, 4)}


def evaluate(name: str, splits: list, meta: pd.DataFrame, protocols: dict, rng, report: dict,
             watch: dict | None = None) -> dict:
    """`protocols` {label: function(plan, prediction, model, smiles) -> score or None}; the answer's MRR among its formula's
    window members by each simulator under each, main's 238cf34 replay with both simulators so scored, and the
    unmatched-weight diagnostic; `watch` {metric key: name} keeps those molecules' details"""
    run, plans, keys, totals = sc.windows_of(name, splits, meta)
    loaded = veto.load_predictions(run)
    labels = list(protocols)
    check = {m: [] for m, _ in MODELS}
    iso = {m: {s: [] for s in splits} for m, _ in MODELS}
    replay = {label: {s: [] for s in splits} for label in labels if label != "none"}
    share_diff = {m: [] for m, _ in MODELS}
    watched = {}
    for split, molecule, key, answer, rows in plans:
        target = keys.get(answer)
        smiles = rows["smiles"].to_numpy()
        is_answer = np.array([isinstance(s, str) and keys.get(s) == target for s in smiles]) if target else \
            np.zeros(len(rows), bool)
        if not is_answer.any():
            continue
        answer_formula = rows["formula"].iloc[int(np.flatnonzero(is_answer)[0])]
        slots = np.flatnonzero((rows["formula"] == answer_formula).to_numpy())
        answer_slot = int(np.flatnonzero(is_answer[slots])[0])
        scored, shares_of = {}, {}
        for model, column in MODELS:
            plan = loaded[model][0].get(str(molecule))
            found = loaded[model][1].get(str(molecule), {})
            if not plan:
                continue
            values = {label: np.full(len(rows), np.nan) for label in labels}
            shares = np.full(len(rows), np.nan)
            for slot in slots:
                prediction = found.get(smiles[slot])
                if prediction is None or len(prediction) != len(plan):
                    continue
                for label, function in protocols.items():
                    value = function(plan, prediction, model, smiles[slot])
                    values[label][slot] = np.nan if value is None else value
                stored = rows[column].iloc[slot]
                if np.isfinite(values["none"][slot]) and np.isfinite(stored):
                    check[model].append(abs(values["none"][slot] - float(stored)))
                shares[slot] = unmatched_share(plan, prediction)
            scored[model], shares_of[model] = values, shares
            record = {}
            for label, v in values.items():
                among = v[slots]
                ok = np.isfinite(among).sum() >= 2 and np.isfinite(among[answer_slot])
                record[label] = 1.0 / sc.rank_of(among, answer_slot) if ok else np.nan
            if np.isfinite(record["none"]):
                iso[model][split].append(record)
                own = shares[slots]
                others = np.delete(own, answer_slot)
                others = others[np.isfinite(others)]
                if np.isfinite(own[answer_slot]) and len(others):
                    share_diff[model].append(own[answer_slot] - float(np.median(others)))
        if watch and target in watch and len(scored):
            members = []
            for slot in slots:
                entry = {"smiles": smiles[slot], "key": keys.get(smiles[slot]), "answer": bool(is_answer[slot]),
                         "name": watch.get(keys.get(smiles[slot]))}
                for model, column in MODELS:
                    if model in scored:
                        entry[model] = {label: (None if not np.isfinite(scored[model][label][slot])
                                                else round(float(scored[model][label][slot]), 4)) for label in labels}
                        entry[model]["unmatched_share"] = None if not np.isfinite(shares_of[model][slot]) else \
                            round(float(shares_of[model][slot]), 4)
                members.append(entry)
            figures = {}
            for model, _ in MODELS:
                if model not in scored:
                    continue
                v = scored[model]["none"][slots]
                order = [int(i) for i in np.argsort(-np.nan_to_num(v, nan=-1.0), kind="stable")]
                rival = next((slots[i] for i in order if i != answer_slot and np.isfinite(v[i])), None)
                show = {int(slots[answer_slot])} | ({int(rival)} if rival is not None else set()) | \
                    {int(s) for s in slots if watch.get(keys.get(smiles[s]))}
                plan = loaded[model][0].get(str(molecule))
                found = loaded[model][1].get(str(molecule), {})
                figures[model] = {smiles[s]: spectra_of(plan, found.get(smiles[s])) for s in sorted(show)}
            watched.setdefault(watch[target], {})[split] = {"molecule": int(molecule), "members": members,
                                                            "spectra": figures}
        if len(scored) < 2:
            continue
        base = rules.outcome(np.array(feat.replay(rows, {})), is_answer)
        for label in replay:
            changed = rows.copy()
            for model, column in MODELS:
                new = scored[model][label]
                keep = np.isfinite(new)
                values = changed[column].to_numpy(float).copy()
                values[keep] = new[keep]
                changed[column] = values
            replay[label][split].append(rules.outcome(np.array(feat.replay(changed, {})), is_answer) - base)
    out = {"rescore_check_max_abs": {m: round(float(max(v)), 8) if v else None for m, v in check.items()},
           "rescore_check_members": {m: len(v) for m, v in check.items()}}
    out["isomer_mrr"] = {m: {label: {s: [round(float(np.nanmean([r[label] for r in recs])), 4),
                                         int(np.isfinite([r[label] for r in recs]).sum())] if recs else None
                                     for s, recs in iso[m].items()} for label in labels} for m in iso}
    out["isomer_mrr_change"] = paired_change(iso, splits, [label for label in labels if label != "none"], rng)
    out["replay"] = {label: {s: {"mrr_change": round(float(np.sum(v)) / max(totals.get(s, len(v)), 1), 4),
                                 "up": int(np.sum(np.array(v) > 1e-9)), "down": int(np.sum(np.array(v) < -1e-9))}
                             for s, v in by_split.items()} for label, by_split in replay.items()}
    out["unmatched_share_answer_minus_median_decoy"] = {
        m: {"mean": round(float(np.mean(v)), 4) if v else None, "ci": sc.bootstrap_mean(np.array(v), rng),
            "answer_lower_share": round(float(np.mean(np.array(v) < 0)), 4) if v else None, "molecules": len(v)}
        for m, v in share_diff.items()}
    if watched:
        out["watched"] = watched
    stamp(f"{name}: re-score check {out['rescore_check_max_abs']}; isomer MRR change "
          f"{json.dumps(out['isomer_mrr_change'])}; replay {json.dumps(out['replay'])}; unmatched share "
          f"{json.dumps(out['unmatched_share_answer_minus_median_decoy'])}")
    return out


def protocol_functions(shifts: dict) -> dict:
    return {label: (lambda plan, prediction, model, smiles=None, label=label:
                    scored_with(plan, prediction, label, model, shifts)) for label in PROTOCOLS}


# ---------------------------------------------------------------- the library energy census

def cosine(a_mz, a_it, b_mz, b_it) -> float:
    """Square-root intensities, each library peak matched at most once (its best query peak), within LIBRARY_TOL or
    LIBRARY_PPM"""
    if not len(a_mz) or not len(b_mz):
        return 0.0
    a, b = np.sqrt(np.maximum(a_it, 0)), np.sqrt(np.maximum(b_it, 0))
    na, nb = np.sqrt((a * a).sum()), np.sqrt((b * b).sum())
    if na <= 0 or nb <= 0:
        return 0.0
    at = sc.nearest_within(b_mz, a_mz, LIBRARY_TOL, LIBRARY_PPM)
    ok = at >= 0
    if not ok.any():
        return 0.0
    best = np.zeros(len(b_mz))
    np.maximum.at(best, at[ok], a[ok] * b[at[ok]])
    return float(best.sum() / (na * nb))


def energy_class(query_ce: float, row_ce: float, row_n: int) -> str:
    if row_n > 1:
        return "merged"
    if not np.isfinite(row_ce) or row_n == 0:
        return "unknown"
    gap = abs(row_ce - query_ce) if np.isfinite(query_ce) else np.inf
    return "within 5 eV" if gap <= 5 else "5-15 eV off" if gap <= 15 else "over 15 eV off"


def census(meta: pd.DataFrame, rng, report: dict) -> dict:
    run = rules.located_run(veto.PANEL)
    molecules = pd.read_parquet(run / "molecules.parquet")
    keys = set(molecules["inchikey14"].dropna().astype(str))
    queries = meta[(meta["ingest_lib"] == "enveda-np-examples") & meta["inchikey14"].isin(keys)]
    formulas = set(queries["molecular_formula"].dropna())
    library = meta[meta["molecular_formula"].isin(formulas) & (meta["ingest_lib"] != "enveda-np-examples")
                   & meta["inchikey14"].notna()]
    stamp(f"census: {queries['inchikey14'].nunique()} panel answers, {len(queries):,} queries, {len(library):,} "
          f"library spectra of their formulas")
    peaks = tax.read_peaks(np.concatenate([queries["row"].to_numpy(), library["row"].to_numpy()]))
    by_formula = {f: g for f, g in library.groupby("molecular_formula")}
    negletein_key = None
    try:
        from rdkit import Chem
        negletein_key = Chem.MolToInchiKey(Chem.MolFromSmiles(NEGLETEIN))[:14]
    except Exception:
        pass
    per_molecule, decoy_sources, examples = [], {}, {}
    for key, rows in queries.groupby("inchikey14"):
        formula = rows["molecular_formula"].iloc[0]
        lib = by_formula.get(formula)
        if lib is None:
            continue
        best = {}  # library key: {"all": (cosine, class, ce), "closest": (cosine, ce)} over the molecule's queries
        for q in rows.itertuples(index=False):
            qm, qi = peaks.get(int(q.row), ([], []))
            qm, qi = np.asarray(qm, float), np.asarray(qi, float)
            if not len(qm):
                continue
            order = np.argsort(qm)
            qm, qi = qm[order], qi[order]
            same = lib[lib["adduct"] == q.adduct]
            for lib_key, group in same.groupby("inchikey14"):
                values = []
                for r in group.itertuples(index=False):
                    bm, bi = peaks.get(int(r.row), ([], []))
                    bm, bi = np.asarray(bm, float), np.asarray(bi, float)
                    o = np.argsort(bm)
                    values.append((cosine(qm, qi, bm[o], bi[o]), float(r.ce), int(r.ce_n)))
                if not values:
                    continue
                top = max(values, key=lambda t: t[0])
                gaps = [abs(ce - q.ce) if (n == 1 and np.isfinite(ce) and np.isfinite(q.ce)) else
                        (abs(ce - q.ce) + 0.5 if (np.isfinite(ce) and np.isfinite(q.ce)) else np.inf)
                        for _, ce, n in values]
                nearest = min(gaps)
                closest = max((v for v, g in zip(values, gaps) if g == nearest), key=lambda t: t[0]) \
                    if np.isfinite(nearest) else top
                entry = best.setdefault(lib_key, {"all": (0.0, "", np.nan, np.nan), "closest": (0.0, np.nan)})
                if top[0] > entry["all"][0]:
                    entry["all"] = (top[0], energy_class(q.ce, top[1], top[2]), top[1], q.ce)
                if closest[0] > entry["closest"][0]:
                    entry["closest"] = (closest[0], closest[1])
        decoys = {k: v for k, v in best.items() if k != key}
        if not decoys:
            continue
        for v in decoys.values():
            decoy_sources[v["all"][1]] = decoy_sources.get(v["all"][1], 0) + 1
        top_all = max(v["all"][0] for v in decoys.values())
        top_closest = max(v["closest"][0] for v in decoys.values())
        own = best.get(key)
        record = {"key": key, "decoys": len(decoys), "top_all": top_all, "top_closest": top_closest,
                  "answer_all": own["all"][0] if own else None, "answer_closest": own["closest"][0] if own else None}
        per_molecule.append(record)
        if key == negletein_key:
            examples["negletein"] = {"record": record, "decoys": {k: {"all": [round(v["all"][0], 4), v["all"][1],
                                                                              v["all"][2], v["all"][3]],
                                                                      "closest": [round(v["closest"][0], 4),
                                                                                  v["closest"][1]]}
                                                                  for k, v in decoys.items()},
                                     "answer": None if not own else {"all": [round(own["all"][0], 4), own["all"][1],
                                                                             own["all"][2]],
                                                                     "closest": [round(own["closest"][0], 4),
                                                                                 own["closest"][1]]}}
    frame = pd.DataFrame(per_molecule)
    out = {"panel_answers": int(queries["inchikey14"].nunique()), "with_library_decoys": int(len(frame)),
           "decoy_best_spectrum_by_energy": decoy_sources}
    if len(frame):
        out["top_decoy_matched_all"] = int((frame["top_all"] >= MATCHED_COSINE).sum())
        out["top_decoy_matched_closest"] = int((frame["top_closest"] >= MATCHED_COSINE).sum())
        out["top_decoy_drops_below_matched"] = int(((frame["top_all"] >= MATCHED_COSINE)
                                                    & (frame["top_closest"] < MATCHED_COSINE)).sum())
        out["top_decoy_cosine_median"] = {"all": round(float(frame["top_all"].median()), 4),
                                          "closest": round(float(frame["top_closest"].median()), 4)}
        record_case = frame[frame["answer_all"].notna()]
        if len(record_case):
            wins_all = record_case["answer_all"] > record_case["top_all"]
            wins_closest = record_case["answer_closest"] > record_case["top_closest"]
            out["record_case"] = {"molecules": int(len(record_case)), "answer_beats_decoys_all": int(wins_all.sum()),
                                  "answer_beats_decoys_closest": int(wins_closest.sum()),
                                  "fixed_by_closest": int((~wins_all & wins_closest).sum()),
                                  "broken_by_closest": int((wins_all & ~wins_closest).sum())}
    out["examples"] = examples
    stamp(f"census: {json.dumps({k: v for k, v in out.items() if k != 'examples'})}")
    return out


# ---------------------------------------------------------------- the hard-isomer table (--table)

CELLS = (len(POSITION_BINS) + 1) * (len(ENERGY_BANDS) + 1)
_MASSES: dict = {}


def precursor_mz(smiles: str, adduct: str) -> float:
    """The precursor m/z a candidate stands for: its exact mass plus the adduct's shift (dp.SHIFT)"""
    if smiles not in _MASSES:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
        molecule = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        _MASSES[smiles] = float(rdMolDescriptors.CalcExactMolWt(molecule)) if molecule is not None else float("nan")
    return _MASSES[smiles] + sc.dp.SHIFT.get(str(adduct), 1.007276)


def peak_class(pm: np.ndarray, precursor: float, energy: float) -> np.ndarray:
    """Each predicted peak's cell: its position bin (m/z over precursor m/z) by the spectrum's energy band"""
    if not np.isfinite(precursor) or precursor <= 0:
        precursor = float(np.max(pm))
    position = np.searchsorted(np.array(POSITION_BINS), pm / precursor, side="right")
    band = 1 if not np.isfinite(energy) else int(np.searchsorted(np.array(ENERGY_BANDS), energy, side="right"))
    return position * (len(ENERGY_BANDS) + 1) + band


def tabled_score(plan, spectra, weights: np.ndarray):
    """The mean similarity over the plan's spectra of a candidate's predictions, each peak's intensity times its cell's
    weight; `spectra` holds (m/z, intensity, cells) per plan spectrum or None; a prediction the table empties scores 0"""
    sims = []
    for s, entry in enumerate(plan):
        if spectra[s] is None:
            continue
        pm, pi, cells = spectra[s]
        pi2 = pi * weights[cells]
        keep = pi2 > 0
        if not keep.any():
            sims.append(0.0)
            continue
        value = sc.similarity(entry, (pm[keep], pi2[keep]))
        if np.isfinite(value):
            sims.append(value)
    return float(np.mean(sims)) if sims else None


def with_cells(plan, prediction, smiles: str):
    """A candidate's predictions with each peak's cell, per plan spectrum (None where missing)"""
    out = []
    for s, entry in enumerate(plan):
        found = prediction[s] if s < len(prediction) else None
        if found is None or not len(found[0]):
            out.append(None)
            continue
        pm, pi = np.asarray(found[0], np.float64), np.asarray(found[1], np.float64)
        out.append((pm, pi, peak_class(pm, precursor_mz(smiles, entry[2]), float(entry[4]))))
    return out


def hard_sets(excluded: set, report: dict):
    """Per simulator, per hard structure: (plan, [each candidate's with_cells or None], [candidate SMILES]), the
    true structure first; structures whose metric key the guard holds dropped, and decoys that are guarded or share the
    true structure's metric key"""
    run = sc.located("sim_enveda_hard_meta.json")
    described = json.loads((run / "sim_enveda_hard_meta.json").read_text())
    if SMOKE:
        described = {k: described[k] for k in sorted(described, key=lambda k: zlib.crc32(k.encode()))[:150]}
    found = sc.keyed([d["smiles"] for d in described.values()] + [s for d in described.values() for _, s, _ in d["decoys"]])
    loaded = veto.load_predictions(run)
    sets = {m: {} for m, _ in MODELS}
    dropped_structures, dropped_decoys = 0, 0
    for mid, d in described.items():
        own = found.get(d["smiles"])
        if own is None or own in excluded:
            dropped_structures += 1
            continue
        decoys = [s for _, s, _ in d["decoys"] if found.get(s) and found.get(s) != own and found.get(s) not in excluded]
        dropped_decoys += len(d["decoys"]) - len(decoys)
        candidates = [d["smiles"]] + list(dict.fromkeys(decoys))
        for model, _ in MODELS:
            plan, predictions = loaded[model][0].get(mid), loaded[model][1].get(mid, {})
            if not plan:
                continue
            per = []
            for smiles in candidates:
                prediction = predictions.get(smiles)
                per.append(None if prediction is None or len(prediction) != len(plan)
                           else with_cells(plan, prediction, smiles))
            if per[0] is None or sum(p is not None for p in per[1:]) < 2:
                continue
            sets[model][mid] = (plan, per, candidates, own)
    del loaded
    report["hard_structures_dropped_by_metric_key"] = dropped_structures
    report["hard_decoys_dropped"] = dropped_decoys
    report["hard_sets"] = {m: len(v) for m, v in sets.items()}
    stamp(f"hard sets: {report['hard_sets']}, {dropped_structures} structures and {dropped_decoys} decoys dropped")
    return sets


def reciprocal_ranks(sets: dict, mids: list, weights: np.ndarray) -> np.ndarray:
    rr = []
    for mid in mids:
        plan, per, _, _ = sets[mid]
        values = []
        for spectra in per:
            value = None if spectra is None else tabled_score(plan, spectra, weights)
            values.append(np.nan if value is None else value)  # an emptied true structure scores 0, not nothing
        values = np.array(values, float)
        if np.isfinite(values[0]) and np.isfinite(values[1:]).any():
            rr.append(1.0 / sc.rank_of(values, 0))
        else:
            rr.append(np.nan)
    return np.array(rr, float)


def learn_table(model: str, sets: dict, train: list, report: dict) -> np.ndarray:
    """Coordinate ascent over the cells, each over MULTIPLIERS, PASSES passes at most, on the training half's MRR"""
    weights = np.ones(CELLS)
    best = float(np.nanmean(reciprocal_ranks(sets, train, weights)))
    history = [round(best, 4)]
    for _ in range(PASSES):
        changed = False
        for cell in range(CELLS):
            for value in MULTIPLIERS:
                if value == weights[cell]:
                    continue
                trial = weights.copy()
                trial[cell] = value
                score = float(np.nanmean(reciprocal_ranks(sets, train, trial)))
                if score > best + 1e-6:
                    best, weights, changed = score, trial, True
            stamp(f"table {model}: cell {cell} -> {weights[cell]}, training MRR {best:.4f}")
        history.append(round(best, 4))
        if not changed:
            break
    report.setdefault("table_history", {})[model] = history
    return weights


def run_table(meta: pd.DataFrame, excluded: set, shifts: dict, rng, report: dict) -> None:
    sets = hard_sets(excluded, report)
    tables, readings = {}, {}
    for model, _ in MODELS:
        mids = sorted(sets[model])
        half = {mid: zlib.crc32(str(sets[model][mid][3]).encode()) % 2 for mid in mids}  # by metric key
        train, held = [m for m in mids if half[m] == 0], [m for m in mids if half[m] == 1]
        weights = learn_table(model, sets[model], train, report)
        tables[model] = weights
        before, after = reciprocal_ranks(sets[model], held, np.ones(CELLS)), reciprocal_ranks(sets[model], held, weights)
        ok = np.isfinite(before) & np.isfinite(after)
        diffs = after[ok] - before[ok]
        readings[model] = {"train_structures": len(train), "held_structures": int(ok.sum()),
                           "held_mrr_none": round(float(before[ok].mean()), 4) if ok.any() else None,
                           "held_mrr_table": round(float(after[ok].mean()), 4) if ok.any() else None,
                           "held_change_ci": sc.bootstrap_mean(diffs, rng), "up": int((diffs > 1e-9).sum()),
                           "down": int((diffs < -1e-9).sum())}
        stamp(f"table {model}: weights {weights.tolist()}; held-out {json.dumps(readings[model])}")
        protocols = {}  # the protocols on every hard structure (nothing was fit on them)
        for label in (*PROTOCOLS[1:], *AMPLIFIED):
            pairs = []
            for mid in mids:
                plan, per, _, _ = sets[model][mid]
                base, changed = [], []
                for spectra in per:
                    prediction = None if spectra is None else [None if x is None else (x[0], x[1]) for x in spectra]
                    b = None if prediction is None else scored_with(plan, prediction, "none", model, shifts)
                    a = None if prediction is None else scored_with(plan, prediction, label, model, shifts)
                    base.append(np.nan if b is None else b)
                    changed.append(np.nan if a is None else a)
                base, changed = np.array(base, float), np.array(changed, float)
                if np.isfinite(base[0]) and np.isfinite(changed[0]) and np.isfinite(base[1:]).any():
                    pairs.append((1.0 / sc.rank_of(base, 0), 1.0 / sc.rank_of(changed, 0)))
            pairs = np.array(pairs) if pairs else np.zeros((0, 2))
            protocols[label] = {"structures": int(len(pairs)),
                                "mrr_none": round(float(pairs[:, 0].mean()), 4) if len(pairs) else None,
                                "mrr_protocol": round(float(pairs[:, 1].mean()), 4) if len(pairs) else None,
                                "change_ci": sc.bootstrap_mean(pairs[:, 1] - pairs[:, 0], rng) if len(pairs) else None}
        readings[model]["protocols_on_hard"] = protocols
        stamp(f"protocols on the hard structures {model}: {json.dumps(protocols)}")
        report["table"] = {m: w.tolist() for m, w in tables.items()}
        report["table_readings"] = readings
        save(report, "sim_rules_table.json")
    del sets

    def tabled(plan, prediction, model, smiles=None):
        if not plan or prediction is None or len(prediction) != len(plan):
            return None
        return tabled_score(plan, with_cells(plan, prediction, smiles), tables[model])
    protocols = {"none": lambda plan, prediction, model, smiles=None: sc.score(plan, prediction), "table": tabled}
    report["table_panel"] = evaluate(veto.PANEL, ["novel", "np", "lowdoc", "outside"], meta, protocols, rng, report)
    report["table_bars"] = bars_for({m: report["table_panel"]["isomer_mrr_change"][m]["table"] for m, _ in MODELS},
                                    report["table_panel"]["replay"]["table"])
    stamp(f"table bars: {json.dumps(report['table_bars'])}")
    save(report, "sim_rules_table.json")
    report["table_development"] = evaluate("casmi26-devsim", ["dnovel", "drecord", "doutside"], meta, protocols, rng,
                                           report)
    save(report, "sim_rules_table.json")
    gate = {}  # P4 and P5: the hard set first (bar A's form on its readings), the panel only past it
    for label in AMPLIFIED:
        values = {m: readings[m]["protocols_on_hard"][label] for m, _ in MODELS}
        change = {m: {"mean_of_splits": None if v["mrr_none"] is None else round(v["mrr_protocol"] - v["mrr_none"], 4),
                      "ci": v["change_ci"] or [None, None]} for m, v in values.items()}
        gate[label] = bars_for(change, {"novel": {"up": 0, "down": 0, "mrr_change": 0.0}})["A"]
    report["amplified_gate"] = gate
    stamp(f"amplified gate on the hard set: {gate}")
    passed = [label for label, ok in gate.items() if ok]
    if passed:
        amplified = {"none": lambda plan, prediction, model, smiles=None: sc.score(plan, prediction)}
        for label in passed:
            amplified[label] = (lambda plan, prediction, model, smiles=None, label=label:
                                scored_with(plan, prediction, label, model, shifts))
        report["amplified_panel"] = evaluate(veto.PANEL, ["novel", "np", "lowdoc", "outside"], meta, amplified, rng,
                                             report)
        report["amplified_bars"] = {
            label: bars_for({m: report["amplified_panel"]["isomer_mrr_change"][m][label] for m, _ in MODELS},
                            report["amplified_panel"]["replay"][label]) for label in passed}
        stamp(f"amplified bars: {json.dumps(report['amplified_bars'])}")
    save(report, "sim_rules_table.json")


# ---------------------------------------------------------------- main

def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    report = {"smoke": SMOKE, "table_mode": TABLE, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    meta = tax.read_meta()
    stamp(f"meta: {len(meta):,} spectra")
    excluded = sc.excluded_metric_keys(meta, report)
    shifts = guarded(report, "shift_table", shift_table, meta, excluded, rng, report) or {}
    save(report, "sim_rules_table.json" if TABLE else "sim_rules.json")
    if TABLE:
        guarded(report, "table", run_table, meta, excluded, shifts, rng, report)
        report["seconds"] = round(time.time() - T0, 1)
        save(report, "sim_rules_table.json")
        stamp("done")
        return 0
    watch = {}
    try:
        found = sc.keyed([NEGLETEIN, OROXYLIN_A])
        watch = {found[NEGLETEIN]: "negletein", found[OROXYLIN_A]: "oroxylin A"}
    except Exception:
        report.setdefault("errors", {})["watch"] = traceback.format_exc()[-2000:]
    report["panel"] = guarded(report, "panel", evaluate, veto.PANEL, ["novel", "np", "lowdoc", "outside"], meta,
                              protocol_functions(shifts), rng, report, watch)
    if report["panel"]:
        report["bars"] = {label: bars_for({m: report["panel"]["isomer_mrr_change"][m][label] for m, _ in MODELS},
                                          report["panel"]["replay"][label]) for label in PROTOCOLS[1:]}
        stamp(f"bars: {json.dumps(report['bars'])}")
    save(report)
    report["census"] = guarded(report, "census", census, meta, rng, report)
    save(report)
    report["development"] = guarded(report, "development", evaluate, "casmi26-devsim", ["dnovel", "drecord", "doutside"],
                                    meta, protocol_functions(shifts), rng, report)
    report["seconds"] = round(time.time() - T0, 1)
    save(report)
    stamp("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
