#!/usr/bin/env python3
"""Spectral vetoes for isomers (the user's goal of 19 Nov; docs/isomer-spectral-veto.md): remove a formula's members
whose simulated spectrum the measured one contradicts -- a peak the member should give that is missing, a strong
measured peak it cannot make, an intensity far from its prediction -- as the formula lists removed formulas the
spectrum rules out.

The only per-isomer reference spectrum is a forward simulator's prediction: ICEBERG's and GLACIER's kept predictions
(turhantas/casmi26-simdump for the panel's splits, turhantas/casmi26-devsim version 2 for the development splits), one
per window isomer and measured spectrum. For each covered molecule, its answer's formula's window members and each
spectrum the runners compared:

  absolute contradictions of a member's own prediction with the spectrum
    missing       the strongest predicted peak (relative intensity) with no measured peak of 1% or more within tolerance
    unexplained   the strongest measured peak (1% or more) with no predicted peak within tolerance
    ratio         the largest |log10| ratio of measured to predicted intensity over the member's five strongest peaks
  contrastive contradictions, read against the formula's other members
    dmissing      the strongest of the member's predicted peaks (10% or more) that at most half the others predict (5%)
                  and the spectrum lacks (under 1%)
    dunexplained  the strongest measured peak (1% or more) the member does not predict (under 1%) but another does (10%)
    ll            a likelihood over every position any member predicts at 1% or more: the measured intensity's bin given
                  the member's predicted bin, the table counted on the answers of the other fold (two folds by answer
                  key); its margin to the formula's best is the veto
  and, as a diagnostic, ppm: the median error of the member's matched predicted peaks of 20% or more.

Each statistic is read per spectrum, then as the worst (max) and the mean over the molecule's spectra, for each model
and for both (a member is vetoed by both only when each model's statistic is over the threshold; for ll, the two
likelihoods summed), at the runners' tolerance (0.01 Da or 20 ppm) and a tight one (0.002 Da or 6 ppm).

Read per split: survival (the share of answers a threshold vetoes against the share of wrong members and of the wrong
members main ranks above the answer it vetoes); the filter (vetoed members moved below the formula's others in main's
replayed order: MRR change, molecules up and down) with each threshold chosen on the other fold's answers at 90, 95, 97
and 99% survival; the panel's thresholds and table carried to the development splits (the deployable reading); ll as
an isomer score (MRR among the formula's members) and as a re-rank term (0.25, 0.5, 1); the peak-level table itself.
The bar fixed before reading is in the doc; the primary rule is ll of both models at the runners' tolerance at 97%.

Usage (Kaggle, CPU): python3 scripts/kaggle/job_on_kaggle.py --kernel turhantas/casmi26-job-specveto
    --dataset turhantas/casmi26-simdump --dataset turhantas/casmi26-devsim --only scripts/studies/isomer_taxonomy.py
    --only scripts/studies/isomer_features.py --only scripts/studies/isomer_class_rules.py --only scripts/studies/isomer_spectral_veto.py
    scripts/studies/isomer_spectral_veto.py [--smoke]
Writes job/isomer_spectral_veto.json and job/spectral_veto_members.parquet.
"""
import json
import pickle
import sys
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isomer_class_rules as rules  # noqa: E402
import isomer_features as feat  # noqa: E402
import isomer_taxonomy as tax  # noqa: E402

RDLogger.DisableLog("rdApp.*")
warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices: a member no spectrum's prediction reaches stays NaN

SMOKE = "--smoke" in sys.argv
OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output/specveto")
PANEL = "casmi26-simdump"
RUNS = {PANEL: tax.PANEL_SPLITS, "casmi26-devsim": ["dnovel", "drecord", "doutside"]}
MODELS = {"ice": "ice_runner-*.pickle", "gl": "gl_runner-*.pickle"}
TOLERANCES = {"runner": (0.01, 20.0), "tight": (0.002, 6.0)}  # Da and ppm, the larger of the two
BIN_EDGES = np.array([0.01, 0.05, 0.2, 0.5])  # relative intensity: under 1%, 1-5%, 5-20%, 20-50%, 50% or more
NB = len(BIN_EDGES) + 1
PRESENT = 0.01  # a measured peak at 1% of the base peak or more is there
UNION_FLOOR = 0.01  # predicted peaks at 1% or more are the positions the likelihood reads
DISTINCT_OWN, DISTINCT_OTHER, DISTINCT_SHARE = 0.1, 0.05, 0.5  # a peak only this member gives: 10% or more of its
# own spectrum, at 5% or more in at most half of the formula's other members
TOP = 5  # the strongest predicted peaks the intensity ratio reads
STATS = ["missing", "unexplained", "ratio", "dmissing", "dunexplained", "ppm"]
VETO_STATS = ["missing", "unexplained", "ratio", "dmissing", "dunexplained"]
AGGREGATES = ["max", "mean"]
SURVIVALS = (0.90, 0.95, 0.97, 0.99)
REPLAY_WEIGHTS = (0.25, 0.5, 1.0)
PRIMARY = "ll_both_runner"
PRIMARY_SURVIVAL = 0.97
MOLECULES_PER_SPLIT = 12 if SMOKE else None


def stamp(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def fold_of(key: str) -> int:
    return zlib.crc32(str(key).encode()) % 2


def tolerance(mz: np.ndarray, tol: tuple) -> np.ndarray:
    return np.maximum(tol[0], np.asarray(mz, float) * tol[1] * 1e-6)


def nearest_within(query: np.ndarray, targets: np.ndarray, tol: tuple) -> np.ndarray:
    """For each query m/z, the index of the nearest of `targets` (sorted ascending) within the query's tolerance, or -1"""
    out = np.full(len(query), -1)
    if not len(targets) or not len(query):
        return out
    at = np.searchsorted(targets, query)
    left = np.clip(at - 1, 0, len(targets) - 1)
    right = np.clip(at, 0, len(targets) - 1)
    pick = np.where(np.abs(targets[left] - query) <= np.abs(targets[right] - query), left, right)
    ok = np.abs(targets[pick] - query) <= tolerance(query, tol)
    out[ok] = pick[ok]
    return out


def entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def relative(weights: np.ndarray) -> np.ndarray:
    """The measured relative intensities (base peak 1) behind a runner's prepared weights, the fallback where no raw
    train row matches a spectrum. prep_query normalises the intensities to sum 1 and, when their entropy S is under 3,
    raises them to w = 0.25 + 0.25 S and normalises again; w is a fixed point of that rule on q ** (1 / w), but the rule
    can have several (the map is not one to one), so the largest is taken (the least sharpening). Weights of entropy
    3 or more are read as unweighted."""
    q = np.clip(np.asarray(weights, float), 0.0, None)
    if not len(q) or q.sum() <= 0:
        return np.zeros(len(q))
    q = q / q.sum()
    if entropy(q) >= 3.0:
        return q / q.max()

    def gap(w: float) -> float:
        p = q ** (1.0 / w)
        return 0.25 + 0.25 * entropy(p / p.sum()) - w

    grid = np.linspace(1.0, 0.25, 301)
    above = next((i for i, w in enumerate(grid) if gap(w) >= 0), len(grid) - 1)
    low, high = grid[above], grid[max(above - 1, 0)]  # gap(low) >= 0 > gap(high)
    for _ in range(40):
        w = 0.5 * (low + high)
        if gap(w) >= 0:
            low = w
        else:
            high = w
    p = q ** (1.0 / (0.5 * (low + high)))
    return p / p.max()


def measured_spectra(loaded: dict, molecules: pd.DataFrame, panel: bool, meta: pd.DataFrame, report: dict) -> dict:
    """{(model, mid, spectrum): measured relative intensities of the plan spectrum's peaks}, read from train's raw row
    of the molecule whose float32 m/z hold every peak the runner kept (its cleaning casts m/z to float32), each peak's
    intensity over the kept peaks' strongest (the runner's base peak); the weights inverted where no row matches"""
    covered = ["[M+H]+", "[M+Na]+"]
    rows = meta[meta["inchikey14"].isin(set(molecules["inchikey14"])) & meta["adduct"].isin(covered)]
    if panel:
        rows = rows[rows["ingest_lib"] == "enveda-np-examples"]
    else:
        library_of = dict(zip(molecules["inchikey14"], molecules["library"]))
        rows = rows[[library_of.get(k) == l for k, l in zip(rows["inchikey14"], rows["ingest_lib"])]]
    peaks = tax.read_peaks(rows["row"].to_numpy())
    by_key = {}
    for row, key, adduct in zip(rows["row"], rows["inchikey14"], rows["adduct"]):
        mz, intensity = peaks[int(row)]
        order = np.argsort(mz.astype(np.float32), kind="stable")
        by_key.setdefault(key, []).append((adduct, mz.astype(np.float32)[order], intensity[order]))
    key_of = dict(zip(molecules["molecule"].astype(str), molecules["inchikey14"]))
    out, counts = {}, {"matched": 0, "inverted": 0}
    for model, (plans, _) in loaded.items():
        for mid, plan in plans.items():
            candidates = by_key.get(key_of.get(mid), [])
            for s, (query_mz, weights, adduct, *_) in enumerate(plan):
                wanted = np.asarray(query_mz).astype(np.float32)
                found = None
                for row_adduct, mz32, intensity in candidates:
                    if row_adduct != adduct or not len(mz32) or not len(wanted):
                        continue
                    at = np.clip(np.searchsorted(mz32, wanted), 0, len(mz32) - 1)
                    if np.array_equal(mz32[at], wanted):
                        found = np.asarray(intensity[at], float)
                        break
                if found is not None and found.max() > 0:
                    out[(model, mid, s)] = found / found.max()
                    counts["matched"] += 1
                else:
                    out[(model, mid, s)] = relative(weights)
                    counts["inverted"] += 1
    report["measured_spectra"] = counts
    stamp(f"measured intensities: {counts['matched']:,} spectra matched to train rows, {counts['inverted']:,} inverted")
    return out


def self_check(report: dict) -> None:
    """relative() against the runner's own prep_query on random spectra: the largest error in relative intensity"""
    import importlib.util
    path = Path("data/external/casmi26-iceberg/ice_runner.py")
    if not path.exists():
        report["self_check"] = "no ice_runner.py"
        return
    spec = importlib.util.spec_from_file_location("ice_runner_module", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    generator, errors = np.random.default_rng(13), []
    for size in (3, 8, 30, 120, 400):
        for _ in range(40):
            intensity = generator.pareto(1.5, size) + 1e-3
            mz = np.sort(generator.uniform(50, 800, size))
            qm, qp = runner.prep_query(mz, intensity, runner.FLOOR, runner.TOPK, runner.POWER, runner.ENTW)
            kept = intensity[np.isin(mz, qm)]
            errors.append(float(np.max(np.abs(relative(qp) - kept / kept.max()))))
    errors = np.array(errors)
    report["self_check"] = {"fallback_max_error": round(float(errors.max()), 6),
                            "fallback_share_over_0.01": round(float((errors > 0.01).mean()), 3)}
    stamp(f"self check (the inversion fallback): largest error {errors.max():.2e}, "
          f"{(errors > 0.01).mean():.1%} of random spectra off by more than 0.01")


def bins(values: np.ndarray) -> np.ndarray:
    return np.searchsorted(BIN_EDGES, values, side="right")


def read_spectrum(query_mz: np.ndarray, measured: np.ndarray, predictions: list, tol: tuple):
    """One measured spectrum against a formula's members' predictions for it (each (m/z, intensity) or None).
    Returns {statistic: per-member values, NaN where a member has no prediction}, per-member counts [members, NB, NB]
    of (predicted bin, measured bin) over every position any member predicts at UNION_FLOOR or more, and the members
    read."""
    n = len(predictions)
    stats = {name: np.full(n, np.nan) for name in STATS}
    counts = np.zeros((n, NB, NB))
    peaks = {}
    for i, prediction in enumerate(predictions):
        if prediction is None:
            continue
        mz, intensity = np.asarray(prediction[0], float), np.asarray(prediction[1], float)
        keep = np.isfinite(mz) & np.isfinite(intensity) & (intensity > 0)
        if not keep.any():
            continue
        mz, intensity = mz[keep], intensity[keep]
        order = np.argsort(mz, kind="stable")
        peaks[i] = (mz[order], intensity[order] / intensity.max())
    if not peaks:
        return stats, counts, []
    scored = sorted(peaks)
    order = np.argsort(query_mz, kind="stable")
    query_mz, measured = np.asarray(query_mz, float)[order], np.asarray(measured, float)[order]
    present = measured >= PRESENT
    # the positions: every member's peaks at UNION_FLOOR or more, merged within tolerance of their neighbour
    kept = {i: peaks[i][1] >= UNION_FLOOR for i in scored}
    position_mz = np.concatenate([peaks[i][0][kept[i]] for i in scored])
    position_r = np.concatenate([peaks[i][1][kept[i]] for i in scored])
    owner = np.concatenate([np.full(int(kept[i].sum()), i) for i in scored])
    by_mz = np.argsort(position_mz, kind="stable")
    position_mz, position_r, owner = position_mz[by_mz], position_r[by_mz], owner[by_mz]
    if len(position_mz):
        cluster = np.concatenate([[0], np.cumsum(np.diff(position_mz) > tolerance(position_mz[:-1], tol))])
        n_positions = int(cluster[-1]) + 1
    else:
        cluster, n_positions = np.zeros(0, int), 0
    predicted = np.zeros((n, n_positions))
    np.maximum.at(predicted, (owner, cluster), position_r)
    seen_at = nearest_within(position_mz, query_mz, tol)
    seen_value = np.where(seen_at >= 0, measured[np.clip(seen_at, 0, None)], 0.0) if len(query_mz) else \
        np.zeros(len(position_mz))
    seen = np.zeros(n_positions)
    np.maximum.at(seen, cluster, seen_value)
    seen_bin = bins(seen)
    for i in scored:
        mz, r = peaks[i]
        at = nearest_within(mz, query_mz, tol)
        here = np.where(at >= 0, measured[np.clip(at, 0, None)], 0.0) if len(query_mz) else np.zeros(len(mz))
        missing = r[here < PRESENT]
        stats["missing"][i] = float(missing.max()) if len(missing) else 0.0
        if present.any():
            covered = nearest_within(query_mz[present], mz, tol) >= 0
            stats["unexplained"][i] = float(measured[present][~covered].max()) if (~covered).any() else 0.0
        else:
            stats["unexplained"][i] = 0.0
        top = np.argsort(-r, kind="stable")[:TOP]
        stats["ratio"][i] = float(np.max(np.abs(np.log10((here[top] + 0.01) / (r[top] + 0.01)))))
        strong = (r >= 0.2) & (at >= 0)
        if strong.any():
            stats["ppm"][i] = float(np.median(np.abs(query_mz[at[strong]] - mz[strong]) / mz[strong] * 1e6))
        others = [k for k in scored if k != i]
        own = predicted[i]
        if others and n_positions:
            rest = predicted[others]
            share = (rest >= DISTINCT_OTHER).mean(axis=0)
            mask = (own >= DISTINCT_OWN) & (share <= DISTINCT_SHARE) & (seen < PRESENT)
            stats["dmissing"][i] = float(own[mask].max()) if mask.any() else 0.0
            mask = (seen >= PRESENT) & (own < UNION_FLOOR) & (rest.max(axis=0) >= DISTINCT_OWN)
            stats["dunexplained"][i] = float(seen[mask].max()) if mask.any() else 0.0
        else:
            stats["dmissing"][i] = stats["dunexplained"][i] = 0.0
        if n_positions:
            counts[i] = np.bincount(bins(own) * NB + seen_bin, minlength=NB * NB).reshape(NB, NB)
    return stats, counts, scored


def read_group(plan: list, member_predictions: list, tol: tuple, measured: list):
    """A formula's members against a molecule's spectra (`measured`: each spectrum's relative intensities): each
    statistic's worst and mean over the spectra, the counts summed over them and the number of spectra each member was
    read on"""
    n = len(member_predictions)
    per_spectrum = {name: [] for name in STATS}
    total = np.zeros((n, NB, NB))
    read = np.zeros(n, int)
    for s, (query_mz, *_) in enumerate(plan):
        predictions = [found[s] if found is not None else None for found in member_predictions]
        stats, counts, scored = read_spectrum(np.asarray(query_mz, float), measured[s], predictions, tol)
        for name in STATS:
            per_spectrum[name].append(stats[name])
        total += counts
        read[scored] += 1
    out = {}
    for name in STATS:
        values = np.array(per_spectrum[name]).reshape(len(plan), n)
        out[f"{name}_max"] = np.nanmax(values, axis=0) if len(plan) else np.full(n, np.nan)
        out[f"{name}_mean"] = np.nanmean(values, axis=0) if len(plan) else np.full(n, np.nan)
    return out, total, read


def load_predictions(run: Path) -> dict:
    """{model: (plans {mid: [(m/z, weights, adduct, instrument, energy), ...]}, predictions {mid: {SMILES: [...]}})},
    every kept dump of the run merged (the splits share one cache: a later dump holds only new candidates)"""
    loaded = {}
    for model, pattern in MODELS.items():
        plans, predictions = {}, {}
        for path in sorted(run.glob(pattern)):
            with open(path, "rb") as file:
                dump = pickle.load(file)
            for mid, plan in dump["spectra"].items():
                plans.setdefault(str(mid), plan)
            for mid, by_smiles in dump["predictions"].items():
                kept = predictions.setdefault(str(mid), {})
                for smiles, found in by_smiles.items():
                    kept.setdefault(smiles, found)
            del dump
        loaded[model] = (plans, predictions)
        stamp(f"{run.name} {model}: spectra of {len(plans)} molecules, "
              f"{sum(len(v) for v in predictions.values()):,} candidates predicted")
    return loaded


def formula(smiles: str):
    molecule = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return rdMolDescriptors.CalcMolFormula(molecule) if molecule is not None else None


def answers_of(meta: pd.DataFrame, keys: set, panel: bool) -> dict:
    table = meta[meta["inchikey14"].isin(keys)]
    if panel:
        table = table[table["ingest_lib"] == "enveda-np-examples"]
    return table.groupby("inchikey14")["normalized_smiles"].first().to_dict()


def members_of_run(name: str, splits: list, meta: pd.DataFrame, report: dict):
    """The answer's formula's window members of every molecule, each read by every model and tolerance, and the
    windows the filters are replayed on"""
    run = rules.located_run(name)
    molecules = pd.read_parquet(run / "molecules.parquet")
    window = pq.read_table(run / "candidates.parquet", filters=[("source", "=", "window")]).to_pandas()
    window = window[window["split"].isin(splits)]
    groups = {key: rows for key, rows in window.groupby(["split", "molecule_id"])}
    loaded = load_predictions(run)
    if not any(loaded[model][1] for model in MODELS):
        raise SystemExit(f"{name}: no kept predictions beside {run}")
    report.setdefault(name, {})
    measured = measured_spectra(loaded, molecules.drop_duplicates("molecule"), name == PANEL, meta, report[name])
    answers = answers_of(meta, set(molecules["inchikey14"]), panel=name == PANEL)
    plans = []
    for split in splits:
        chosen = molecules[molecules["split"] == split]
        if MOLECULES_PER_SPLIT:
            chosen = chosen.head(MOLECULES_PER_SPLIT)
        for molecule, answer_key in zip(chosen["molecule"], chosen["inchikey14"]):
            answer, rows = answers.get(answer_key), groups.get((split, molecule))
            if answer is None or rows is None or rows.empty:
                continue
            plans.append((split, int(molecule), answer_key, answer,
                          rows.sort_values("reranked", kind="stable").reset_index(drop=True)))
    formulas = {answer: formula(answer) for answer in {plan[3] for plan in plans}}
    needed = set(formulas)
    for split, molecule, answer_key, answer, rows in plans:
        same = rows["formula"] == formulas[answer]
        needed.update(rows.loc[same, "smiles"] if same.any() else rows["smiles"])
    keys = tax.keyed(sorted(s for s in needed if isinstance(s, str)))
    stamp(f"{name}: {len(plans)} windows, {len(keys):,} structures keyed")
    records, windows = [], {}
    coverage = {split: {"molecules": 0, "answer_in_window": 0, "formula_simulated": 0, "replay_exact": 0}
                for split in splits}
    for split, molecule, answer_key, answer, rows in plans:
        coverage[split]["molecules"] += 1
        target = keys.get(answer)
        smiles = rows["smiles"].to_numpy()
        is_answer = np.array([isinstance(s, str) and keys.get(s) == target for s in smiles]) if target else \
            np.zeros(len(rows), bool)
        if not is_answer.any():
            continue
        coverage[split]["answer_in_window"] += 1
        answer_formula = rows["formula"].iloc[int(np.flatnonzero(is_answer)[0])]
        mates = (rows["formula"] == answer_formula).to_numpy()
        order = np.array(feat.replay(rows, {}))
        coverage[split]["replay_exact"] += int(np.array_equal(order[:25], np.arange(min(25, len(rows)))))
        windows[(split, molecule)] = (rows, order, is_answer, mates)
        position = np.empty(len(rows), int)
        position[order] = np.arange(len(rows))
        slots = np.flatnonzero(mates)
        base = {"split": split, "molecule": molecule, "answer_key": answer_key, "fold": fold_of(answer_key)}
        member_rows = [dict(base, slot=int(slot), smiles=smiles[slot], is_answer=bool(is_answer[slot]),
                            position=int(position[slot]), sim0=float(rows["sim0"].iloc[slot]),
                            sim1=float(rows["sim1"].iloc[slot])) for slot in slots]
        simulated = False
        for model in MODELS:
            plan = loaded[model][0].get(str(molecule))
            found = loaded[model][1].get(str(molecule), {})
            member_predictions = []
            for slot in slots:
                prediction = found.get(smiles[slot]) if plan else None
                member_predictions.append(prediction if prediction is not None and len(prediction) == len(plan)
                                          else None)
            for tol_name, tol in TOLERANCES.items():
                prefix = f"{model}_{tol_name}"
                if not plan or all(p is None for p in member_predictions):
                    for record in member_rows:
                        record[f"{prefix}_read"] = 0
                    continue
                out, total, read = read_group(plan, member_predictions, tol,
                                              [measured[(model, str(molecule), s)] for s in range(len(plan))])
                for k, record in enumerate(member_rows):
                    record[f"{prefix}_read"] = int(read[k])
                    record[f"{prefix}_counts"] = total[k].ravel().tolist()
                    for column, values in out.items():
                        record[f"{prefix}_{column}"] = float(values[k])
                simulated = simulated or int((read > 0).sum()) >= 2
        coverage[split]["formula_simulated"] += int(simulated)
        records.extend(member_rows)
    report[name]["coverage"] = coverage
    stamp(f"{name} coverage: {json.dumps(coverage)}")
    return pd.DataFrame(records), windows


def table_of(frame: pd.DataFrame, column: str, read: str) -> np.ndarray:
    """The summed (predicted bin, measured bin) counts of the rows read, Laplace-smoothed, as log P(measured | predicted)"""
    rows = frame[frame[read] > 0]
    counts = np.ones((NB, NB))
    if len(rows):
        counts = counts + np.sum(np.stack([np.asarray(c, float) for c in rows[column]]), axis=0).reshape(NB, NB)
    return np.log(counts / counts.sum(axis=1, keepdims=True))


def likelihoods(frame: pd.DataFrame, model: str, tol: str, source: pd.DataFrame | None = None) -> np.ndarray:
    """Each member's mean log-likelihood per spectrum under the table of the other fold's answers (or, given `source`,
    of all of `source`'s answers: the panel's table carried to another run)"""
    column, read = f"{model}_{tol}_counts", f"{model}_{tol}_read"
    if column not in frame:
        return np.full(len(frame), np.nan)
    if source is None:
        tables = {fold: table_of(frame[(frame["fold"] != fold) & frame["is_answer"]], column, read) for fold in (0, 1)}
    else:
        shared = table_of(source[source["is_answer"]], column, read)
        tables = {0: shared, 1: shared}
    out = np.full(len(frame), np.nan)
    for i, (fold, counts, spectra) in enumerate(zip(frame["fold"], frame[column], frame[read])):
        if spectra > 0 and isinstance(counts, (list, np.ndarray)):
            out[i] = float((np.asarray(counts, float).reshape(NB, NB) * tables[fold]).sum() / spectra)
    return out


def add_likelihoods(frame: pd.DataFrame, source: pd.DataFrame | None = None) -> pd.DataFrame:
    frame = frame.copy()
    for tol in TOLERANCES:
        for model in MODELS:
            frame[f"ll_{model}_{tol}"] = likelihoods(frame, model, tol, source)
        both = frame[f"ll_ice_{tol}"] + frame[f"ll_gl_{tol}"]  # NaN unless both models read the member
        frame[f"ll_both_{tol}"] = both
    return frame


def veto_values(frame: pd.DataFrame) -> dict:
    """Every veto statistic per member, higher meaning more contradicted: {config: values}"""
    group = frame.groupby(["split", "molecule"], sort=False)
    values = {}
    for tol in TOLERANCES:
        for model in ("ice", "gl", "both"):
            ll = frame[f"ll_{model}_{tol}"]
            values[f"ll_{model}_{tol}"] = (group[f"ll_{model}_{tol}"].transform("max") - ll).to_numpy(float)
            for stat in VETO_STATS:
                for aggregate in AGGREGATES:
                    if model == "both":
                        a = frame.get(f"ice_{tol}_{stat}_{aggregate}")
                        b = frame.get(f"gl_{tol}_{stat}_{aggregate}")
                        v = np.minimum(a, b).to_numpy(float) if a is not None and b is not None else \
                            np.full(len(frame), np.nan)
                    else:
                        column = frame.get(f"{model}_{tol}_{stat}_{aggregate}")
                        v = column.to_numpy(float) if column is not None else np.full(len(frame), np.nan)
                    values[f"{stat}_{aggregate}_{model}_{tol}"] = v
    return values


def threshold(values: np.ndarray, survival: float) -> float:
    """The smallest value over which at most 1 - survival of `values` lie (a member is vetoed above it)"""
    values = values[np.isfinite(values)]
    return float(np.quantile(values, survival, method="higher")) if len(values) else np.inf


def group_index(frame: pd.DataFrame, splits: list) -> dict:
    """{split: [(molecule, the frame's row positions of its formula's members)]}"""
    out = {split: [] for split in splits}
    for (split, molecule), index in frame.groupby(["split", "molecule"], sort=False).indices.items():
        out[split].append((molecule, np.asarray(index)))
    return out


def apply_filter(frame: pd.DataFrame, groups: dict, windows: dict, vetoed: np.ndarray, acting: np.ndarray,
                 splits: list) -> dict:
    """Vetoed members moved below their formula's others in main's replayed order: per split [MRR change, up, down,
    answers vetoed, molecules where the veto could act, share of wrong members vetoed, share of those above the
    answer vetoed]"""
    slot, is_answer, position = (frame["slot"].to_numpy(), frame["is_answer"].to_numpy(bool),
                                 frame["position"].to_numpy())
    out = {}
    for split in splits:
        changes, answers_cut, acted, wrong, wrong_cut, above, above_cut = [], 0, 0, 0, 0, 0, 0
        for molecule, index in groups[split]:
            rows, order, answer_rows, mates = windows[(split, molecule)]
            cut, answer = vetoed[index], is_answer[index]
            wrong_rows = ~answer
            above_rows = wrong_rows & (position[index] < position[index][answer].min())
            wrong += int(wrong_rows.sum())
            wrong_cut += int((cut & wrong_rows).sum())
            above += int(above_rows.sum())
            above_cut += int((cut & above_rows).sum())
            answers_cut += int((cut & answer).any())
            acted += int(acting[index].any())
            if cut.any():
                demoted = np.zeros(len(rows), bool)
                demoted[slot[index]] = cut
                changes.append(rules.outcome(rules.demote(order, mates, demoted), answer_rows)
                               - rules.outcome(order, answer_rows))
            else:
                changes.append(0.0)
        changes = np.array(changes) if changes else np.zeros(1)
        out[split] = [round(float(changes.mean()), 4), int((changes > 1e-9).sum()), int((changes < -1e-9).sum()),
                      answers_cut, acted, round(wrong_cut / max(wrong, 1), 3), round(above_cut / max(above, 1), 3)]
    return out


def evaluate_filters(frame: pd.DataFrame, windows: dict, splits: list, transfer_from: pd.DataFrame | None = None):
    """Every veto statistic as a filter, its threshold cross-fitted (or, given `transfer_from`, the panel's)"""
    values = veto_values(frame)
    source_values = veto_values(transfer_from) if transfer_from is not None else None
    groups = group_index(frame, splits)
    folds, answers = frame["fold"].to_numpy(), frame["is_answer"].to_numpy(bool)
    readings, thresholds = {}, {}
    for config, v in values.items():
        scorable = frame.assign(v=v).groupby(["split", "molecule"], sort=False)["v"].transform("count").to_numpy() >= 2
        readings[config], thresholds[config] = {}, {}
        for survival in SURVIVALS:
            if source_values is None:
                cut = {fold: threshold(v[(folds != fold) & answers], survival) for fold in (0, 1)}
                limit = np.where(folds == 0, cut[0], cut[1])
                thresholds[config][str(survival)] = [round(cut[0], 4), round(cut[1], 4)]
            else:
                cut = threshold(source_values[config][transfer_from["is_answer"].to_numpy(bool)], survival)
                limit = np.full(len(frame), cut)
                thresholds[config][str(survival)] = round(cut, 4)
            vetoed = scorable & np.isfinite(v) & (v > limit)
            readings[config][str(survival)] = apply_filter(frame, groups, windows, vetoed, scorable, splits)
    return readings, thresholds


def isomer_ranking(frame: pd.DataFrame, splits: list) -> dict:
    """MRR of the answer among its formula's members by each score (unscored members last, ties at random)"""
    scores = {"position": -frame["position"].to_numpy(float), "sim0": frame["sim0"].to_numpy(float),
              "sim1": frame["sim1"].to_numpy(float)}
    for tol in TOLERANCES:
        for model in ("ice", "gl", "both"):
            scores[f"ll_{model}_{tol}"] = frame[f"ll_{model}_{tol}"].to_numpy(float)
    groups, answers = group_index(frame, splits), frame["is_answer"].to_numpy(bool)
    out = {}
    for split in splits:
        out[split] = {name: round(float(np.mean([feat.expected_rr(values[index], answers[index])
                                                 for _, index in groups[split]])), 4) if groups[split] else None
                      for name, values in scores.items()}
    return out


def soft(frame: pd.DataFrame, windows: dict, splits: list) -> dict:
    """ll (cross-fitted) as a re-rank term beside the simulators, at each weight: per split [change, up, down]"""
    groups, slot = group_index(frame, splits), frame["slot"].to_numpy()
    out = {}
    for config in ("ll_both_runner", "ll_ice_runner", "ll_gl_runner", "ll_both_tight"):
        out[config] = {}
        values = frame[config].to_numpy(float)
        for weight in REPLAY_WEIGHTS:
            out[config][str(weight)] = {}
            for split in splits:
                changes = []
                for molecule, index in groups[split]:
                    rows, order, is_answer, mates = windows[(split, molecule)]
                    scored = rows.copy()
                    column = np.full(len(rows), np.nan)
                    column[slot[index]] = values[index]
                    scored["ll"] = column
                    after = np.array(feat.replay(scored, {"ll": weight}))
                    changes.append(rules.outcome(after, is_answer) - rules.outcome(order, is_answer))
                changes = np.array(changes) if changes else np.zeros(1)
                out[config][str(weight)][split] = [round(float(changes.mean()), 4), int((changes > 1e-9).sum()),
                                                   int((changes < -1e-9).sum())]
    return out


def peak_tables(frame: pd.DataFrame) -> dict:
    """P(measured bin | predicted bin) over the positions, for answers and for wrong members, by model (runner
    tolerance): what the likelihood reads"""
    out = {}
    for model in MODELS:
        column, read = f"{model}_runner_counts", f"{model}_runner_read"
        out[model] = {}
        for label, rows in (("answer", frame[frame["is_answer"]]), ("wrong", frame[~frame["is_answer"]])):
            rows = rows[rows[read] > 0] if read in rows else rows.iloc[:0]
            if not len(rows):
                continue
            counts = np.sum(np.stack([np.asarray(c, float) for c in rows[column]]), axis=0).reshape(NB, NB)
            out[model][label] = {"positions": int(counts.sum()),
                                 "per_predicted_bin": (counts.sum(axis=1)).astype(int).tolist(),
                                 "p_measured_given_predicted": np.round(counts / np.maximum(counts.sum(axis=1,
                                                                        keepdims=True), 1), 3).tolist()}
    return out


def answer_diagnostics(frame: pd.DataFrame) -> dict:
    """How the answers' own predictions sit against their spectra: the m/z error of strong matched peaks and each
    absolute statistic's quantiles for answers and for wrong members (runner tolerance, worst over spectra)"""
    out = {}
    for model in MODELS:
        out[model] = {}
        column = f"{model}_runner_ppm_mean"
        if column in frame:
            ppm = frame.loc[frame["is_answer"], column].dropna()
            out[model]["answer_ppm_median_p90"] = [round(float(ppm.median()), 2), round(float(ppm.quantile(0.9)), 2)] \
                if len(ppm) else None
        for stat in VETO_STATS:
            column = f"{model}_runner_{stat}_max"
            if column not in frame:
                continue
            a = frame.loc[frame["is_answer"], column].dropna()
            w = frame.loc[~frame["is_answer"], column].dropna()
            out[model][stat] = {"answer_q50_q90": [round(float(a.quantile(q)), 3) for q in (0.5, 0.9)] if len(a) else None,
                                "wrong_q50_q90": [round(float(w.quantile(q)), 3) for q in (0.5, 0.9)] if len(w) else None}
    return out


def best_configs(readings: dict, splits: list, survival: str, count: int = 12) -> list:
    rows = []
    for config, by_survival in readings.items():
        reading = by_survival.get(survival)
        if reading:
            rows.append((float(np.mean([reading[s][0] for s in splits])), config,
                         {s: reading[s][:3] for s in splits}))
    return [(round(mean, 4), config, detail) for mean, config, detail in sorted(rows, reverse=True)[:count]]


def bar(report: dict) -> dict:
    """The bar fixed before reading (docs/isomer-spectral-veto.md) on the primary rule"""
    survival = str(PRIMARY_SURVIVAL)
    panel = report[PANEL]["filters"][PRIMARY][survival]
    dev = report["casmi26-devsim"]["filters"][PRIMARY][survival]
    net_documented = sum(panel[s][1] - panel[s][2] for s in ("novel", "np"))
    checks = {
        "novel+np net molecules >= 3": net_documented >= 3,
        "lowdoc, outside MRR not down": all(panel[s][0] >= 0 for s in ("lowdoc", "outside")),
        "development net molecules >= 0": sum(dev[s][1] - dev[s][2] for s in dev) >= 0,
        "no development MRR down": all(dev[s][0] >= 0 for s in dev),
        "mean change over seven splits >= +0.003": float(np.mean([v[0] for v in [*panel.values(), *dev.values()]])) >= 0.003,
    }
    return {"primary": PRIMARY, "survival": PRIMARY_SURVIVAL, "checks": checks, "passes": all(checks.values()),
            "novel+np net": net_documented}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"smoke": SMOKE, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    self_check(report)
    meta = tax.read_meta()
    stamp(f"train metadata: {len(meta):,} rows")
    frames, windows = {}, {}
    for name, splits in RUNS.items():
        started = time.time()
        frame, windows[name] = members_of_run(name, splits, meta, report)
        frames[name] = add_likelihoods(frame)
        report[name]["member_rows"] = len(frame)
        report[name]["read_seconds"] = round(time.time() - started, 1)
        stamp(f"{name}: {len(frame):,} member rows read in {time.time() - started:.0f} s")
        report[name]["peak_tables"] = peak_tables(frames[name])
        report[name]["answer_diagnostics"] = answer_diagnostics(frames[name])
        report[name]["isomer_mrr"] = isomer_ranking(frames[name], splits)
        stamp(f"{name} isomer MRR: {json.dumps(report[name]['isomer_mrr'])}")
        report[name]["filters"], report[name]["thresholds"] = evaluate_filters(frames[name], windows[name], splits)
        report[name]["soft"] = soft(frames[name], windows[name], splits)
        stamp(f"{name} primary {PRIMARY}: {json.dumps(report[name]['filters'][PRIMARY])}")
        stamp(f"{name} soft: {json.dumps(report[name]['soft'])}")
        for survival in ("0.97", "0.99"):
            stamp(f"{name} best at {survival}: {json.dumps(best_configs(report[name]['filters'], splits, survival))}")
        (OUT / "isomer_spectral_veto.json").write_text(json.dumps(report, indent=1, default=str))
    dev = "casmi26-devsim"
    carried = add_likelihoods(frames[dev], source=frames[PANEL])
    report[dev]["transfer"], report[dev]["transfer_thresholds"] = evaluate_filters(
        carried, windows[dev], RUNS[dev], transfer_from=frames[PANEL])
    stamp(f"{dev} transfer {PRIMARY}: {json.dumps(report[dev]['transfer'][PRIMARY])}")
    report["bar"] = bar(report)
    stamp(f"bar: {json.dumps(report['bar'])}")
    (OUT / "isomer_spectral_veto.json").write_text(json.dumps(report, indent=1, default=str))
    members = pd.concat([frame.assign(run=name) for name, frame in frames.items()], ignore_index=True)
    members.to_parquet(OUT / "spectral_veto_members.parquet", index=False)
    stamp("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
