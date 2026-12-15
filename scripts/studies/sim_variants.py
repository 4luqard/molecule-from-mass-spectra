#!/usr/bin/env python3
"""Scoring variants of the simulators' kept predictions (SIMULATOR_PREDICTIONS), read on a validation run's window
dump without simulating again.

For each kept molecule, each spectrum the runner compared (its prepared query: m/z and entropy weights at intensity
power 1) and each candidate's prediction for it, the variants score the candidate:
  entropy   the runner's own (power 1): reproduces the cached scores, the check
  sqrt      entropy similarity of the square roots of both spectra's weights (power 0.5)
  cosine    plain cosine of the two spectra's square-rooted weights, peaks matched within the runner's tolerance
  explained the query's weight the prediction's peaks explain (within tolerance), whatever their predicted intensity
and combine a molecule's spectra by their mean (the runner's) or their best. Each variant's two columns (one per
simulator) replace sim0 and sim1 in main's formula re-rank, replayed on the run's window dump (main's re-rank: no pool documentation, the support at SUPPORT_WEIGHT), and the change per split is printed.

Usage: python3 scripts/studies/sim_variants.py RUN_DIR PREDICTIONS_DIR [RUNNER_DIR]
  RUN_DIR          a validation run's directory (molecules.parquet, candidates.parquet with window rows)
  PREDICTIONS_DIR  the run's kept predictions (ice_runner-*.pickle, gl_runner-*.pickle)
  RUNNER_DIR       where ice_runner.py is (for its similarity and tolerances); data/external/casmi26-iceberg
"""
import glob
import importlib.util
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


SUPPORT_WEIGHT = 0.0  # the re-rank's support weight in the replay: 0, main's (the support is parked, 13 Nov)


def load_runner(directory: Path):
    spec = importlib.util.spec_from_file_location("ice_runner_module", directory / "ice_runner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def matched(qm, cm, tol, ppm):
    """For each query peak, the index of the nearest predicted peak within tolerance, or -1"""
    if not len(cm) or not len(qm):
        return np.full(len(qm), -1)
    order = np.argsort(cm)
    cm_sorted = cm[order]
    at = np.clip(np.searchsorted(cm_sorted, qm), 1, len(cm_sorted) - 1) if len(cm_sorted) > 1 else np.zeros(len(qm), int)
    best = np.where(np.abs(cm_sorted[at - 1] - qm) < np.abs(cm_sorted[at] - qm), at - 1, at) if len(cm_sorted) > 1 else at
    limit = np.maximum(tol, qm * ppm * 1e-6)
    ok = np.abs(cm_sorted[best] - qm) <= limit
    return np.where(ok, order[best], -1)


def variants(runner, query, prediction):
    qm, qp = np.asarray(query[0], float), np.asarray(query[1], float)
    if prediction is None:
        return None
    pm, pp = runner.prep_query(np.asarray(prediction[0], float), np.asarray(prediction[1], float), runner.FLOOR,
                               runner.TOPK, runner.POWER, runner.ENTW)
    out = {"entropy": runner.entropy_sim(qm, qp, pm, pp, runner.TOL, runner.PPM)}
    sq, sp = np.sqrt(np.clip(qp, 0, None)), np.sqrt(np.clip(pp, 0, None))
    sq, sp = sq / max(sq.sum(), 1e-12), sp / max(sp.sum(), 1e-12)
    out["sqrt"] = runner.entropy_sim(qm, sq, pm, sp, runner.TOL, runner.PPM)
    index = matched(qm, pm, runner.TOL, runner.PPM)
    hit = index >= 0
    dot = float((sq[hit] * sp[index[hit]]).sum())
    out["cosine"] = dot / max(float(np.sqrt((sq ** 2).sum() * (sp ** 2).sum())), 1e-12)
    out["explained"] = float(qp[hit].sum() / max(qp.sum(), 1e-12))
    return out


def z(values, ddof=0):
    known = np.isfinite(values)
    out = np.zeros(len(values))
    if known.sum() > 1:
        spread = float(np.std(values[known], ddof=ddof))
        if spread > 0:
            out[known] = (values[known] - values[known].mean()) / spread
    return out


def replay(window, sims):
    window = window.sort_values("place", kind="stable")
    keys = window["key"].tolist()
    weight = z(window["fused"].to_numpy(float))
    fragments = window["fragment"].to_numpy(float)
    if np.isfinite(fragments).sum() > 1:
        known = np.isfinite(fragments)
        weight[known] += 0.5 * z(fragments[known])
    formulas = window["formula"].tolist()
    order = list(range(len(keys)))
    for formula in set(f for f in formulas if isinstance(f, str)):
        slots = [i for i, f in enumerate(formulas) if f == formula]
        rank = dict(zip(slots, weight[slots]))
        columns = [(window[s].to_numpy(float)[slots], 1.0) for s in sims]
        if SUPPORT_WEIGHT and "support" in window:
            columns += [(window["support"].to_numpy(float)[slots], SUPPORT_WEIGHT)]
        columns = [(c, w) for c, w in columns if np.isfinite(c).sum() > 1]
        if len(slots) > 1 and columns:
            final = z(weight[slots], ddof=1) + sum(w * z(c, ddof=1) for c, w in columns)
            rank = dict(zip(slots, np.round(final / 1e-9)))
        for slot, index in zip(slots, sorted(slots, key=lambda i: -rank[i])):
            order[slot] = index
    return [keys[i] for i in order]


def main_() -> int:
    run, kept = Path(sys.argv[1]), Path(sys.argv[2])
    runner = load_runner(Path(sys.argv[3]) if len(sys.argv) > 3 else Path("data/external/casmi26-iceberg"))
    molecules = pd.read_parquet(run / "molecules.parquet")
    answer_of = {}  # a kept molecule's answer: the splits' runs number the panel's molecules alike, the cache shares them
    for molecule, answer in zip(molecules["molecule"].astype(str), molecules["inchikey14"].astype(str)):
        answer_of.setdefault(molecule, answer)
    scores = {}  # (model, answer, smiles) -> {variant: [per spectrum]}
    for model, pattern in (("sim0", "ice_runner-*.pickle"), ("sim1", "gl_runner-*.pickle")):
        for path in sorted(glob.glob(str(kept / pattern))):
            dump = pickle.load(open(path, "rb"))
            for mid, by_smiles in dump["predictions"].items():
                plan = dump["spectra"].get(mid, [])
                for smiles, predictions in by_smiles.items():
                    found = [variants(runner, (qm, qp), prediction) for (qm, qp, *_), prediction in zip(plan, predictions)]
                    found = [f for f in found if f is not None]
                    if found:
                        scores[(model, answer_of.get(mid, mid), smiles)] = {name: [f[name] for f in found]
                                                                             for name in found[0]}
    print(f"{len(scores):,} (model, molecule, candidate) scores kept", flush=True)
    names = ["entropy", "sqrt", "cosine", "explained"]
    for split in molecules["split"].unique():
        window = pq.read_table(run / "candidates.parquet",
                               filters=[("split", "=", split), ("source", "=", "window")]).to_pandas()
        if "smiles" not in window.columns:
            print(f"{split}: the dump has no SMILES column; scores are keyed by SMILES", flush=True)
            continue
        answers = dict(zip(molecules.loc[molecules["split"] == split, "molecule"].astype(str),
                           molecules.loc[molecules["split"] == split, "inchikey14"].astype(str)))
        window["molecule_id"] = window["molecule_id"].astype(str)
        for model in ("sim0", "sim1"):
            for name in names:
                for how, combine in (("mean", np.mean), ("best", np.max)):
                    window[f"{model}_{name}_{how}"] = [
                        combine(scores[(model, answers.get(m), s)][name]) if (model, answers.get(m), s) in scores
                        else np.nan for m, s in zip(window["molecule_id"], window["smiles"])]
        for model in ("sim0", "sim1"):  # the check: the runner's own similarity, recomputed, is its cached score
            both = window[model].notna() & window[f"{model}_entropy_mean"].notna()
            if both.any():
                gap = (window.loc[both, model] - window.loc[both, f"{model}_entropy_mean"]).abs()
                print(f"{split}: {model} recomputed on {int(both.sum()):,} rows, largest gap {gap.max():.2e}, "
                      f"median {gap.median():.2e}", flush=True)
        base, results = [], {}
        for molecule, group in window.groupby("molecule_id"):
            answer = answers.get(molecule)
            if answer is None:
                continue
            def rr(sims):
                ranked = replay(group, sims)[:25]
                return 1 / (ranked.index(answer) + 1) if answer in ranked else 0.0
            base.append(rr(["sim0", "sim1"]))
            for name in names:
                for how in ("mean", "best"):
                    results.setdefault(f"{name}_{how}", []).append(rr([f"sim0_{name}_{how}", f"sim1_{name}_{how}"]))
        base = np.array(base)
        print(f"== {split}: base {base.mean():.4f}", flush=True)
        for variant, values in results.items():
            delta = np.array(values) - base
            print(f"   {variant:16s} {delta.mean():+.4f} up {int((delta > 1e-9).sum())} down {int((delta < -1e-9).sum())}",
                  flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main_())
