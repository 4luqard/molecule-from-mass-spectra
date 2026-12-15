#!/usr/bin/env python3
"""The competition data page's curation methods on the isomer evidence: ICEBERG's and GLACIER's similarity to the
query and the fragment score, each re-scored on curated query spectra and replayed in main's formula re-rank on the
panel's window dump (turhantas/casmi26-simdump: run 20261114T191502Z-simdump, every window isomer of the panel's np,
novel, lowdoc and outside splits simulated live and the predictions kept).

Each variant changes the raw query before the runner's own cleaning (<= precursor + 2 Da, 0.1% floor, top 512, then
0.2% floor, top 256, entropy weights), which stays as it is; the fragment score reads the variant's peaks as given:
  floor0.5, floor1, floor2, floor5  peaks under that share of the base peak dropped
  floor1b, floor2b                  the same floor on the query and on each prediction (simulators only)
  deiso                             13C companions dropped: a peak 1.003355 Da above a more intense one
  top6w50                           the 6 most intense peaks of each 50 Da window
  top128, top64                     the most intense 128 / 64 peaks
  log                               log-scaled intensities, log10(1 + 1000 I) / 3 (both sides for the simulators)
  sqrt                              square-rooted intensities (the fragment score only; closed for the simulators)
  min5                              a molecule's spectra with under 5 peaks left out of its mean, unless none is left
  mm                                matchms-like: floor 1%, then deiso, then top6w50
Reads: each scorer alone, how often it puts the answer first among its formula's window members; and each variant's
change of the replayed re-rank's MRR@25 per split against the base, which recomputes the dump's own scores (the check).

Usage (a Kaggle job): python3 scripts/studies/curation_isomers.py [auto]
"""
import glob
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

STARTED = time.time()
ROOT = Path(__file__).resolve().parents[2]
OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else ROOT / "build" / "job-output" / "curation"
ISOTOPE = 1.003355  # Da between a fragment and its 13C companion
FRAGMENT_WEIGHT = 0.5  # main's FRAGMENT_RERANK
VARIANTS = ["base", "floor0.5", "floor1", "floor2", "floor5", "floor1b", "floor2b", "deiso", "top6w50", "top128",
            "top64", "log", "sqrt", "min5", "mm"]
SIM_VARIANTS = [v for v in VARIANTS if v != "sqrt"]
FRAGMENT_VARIANTS = [v for v in VARIANTS if not v.endswith("b")]
BOOTSTRAP = 2000


def log(message: str) -> None:
    print(f"[{time.time() - STARTED:7.1f} s] {message}", flush=True)


# ---- the curation methods, on raw peaks ----

def floored(mz, it, share):
    if not len(it) or it.max() <= 0:
        return mz, it
    keep = it >= share * it.max()
    return mz[keep], it[keep]


def deisotoped(mz, it):
    """Drops each peak lying 1.003355 Da (within 0.003 Da or 5 ppm) above a more intense peak"""
    if len(mz) < 2:
        return mz, it
    order = np.argsort(mz, kind="stable")
    mz, it = mz[order], it[order]
    limit = np.maximum(0.003, mz * 5e-6)
    low = np.searchsorted(mz, mz - ISOTOPE - limit, side="left")
    high = np.searchsorted(mz, mz - ISOTOPE + limit, side="right")
    drop = np.zeros(len(mz), dtype=bool)
    for index in np.flatnonzero(high > low):
        if it[low[index]:high[index]].max() > it[index]:
            drop[index] = True
    return mz[~drop], it[~drop]


def windowed(mz, it, per=6, width=50.0):
    if not len(mz):
        return mz, it
    windows = np.floor(mz / width).astype(np.int64)
    keep = np.zeros(len(mz), dtype=bool)
    for window in np.unique(windows):
        members = np.flatnonzero(windows == window)
        keep[members[np.argsort(-it[members], kind="stable")[:per]]] = True
    return mz[keep], it[keep]


def topped(mz, it, n):
    if len(mz) <= n:
        return mz, it
    keep = np.sort(np.argsort(-it, kind="stable")[:n])
    return mz[keep], it[keep]


def logged(mz, it):
    if not len(it) or it.max() <= 0:
        return mz, it
    return mz, np.log10(1.0 + 1000.0 * it / it.max()) / 3.0


def curated(mz, it, variant: str):
    """A raw spectrum's peaks under a variant (min5, floorXb's prediction side and base leave the peaks as they are)"""
    mz, it = np.asarray(mz, dtype=np.float64), np.asarray(it, dtype=np.float64)
    if variant.startswith("floor"):
        return floored(mz, it, float(variant[5:].rstrip("b")) / 100.0)
    if variant == "deiso":
        return deisotoped(mz, it)
    if variant == "top6w50":
        return windowed(mz, it)
    if variant.startswith("top"):
        return topped(mz, it, int(variant[3:]))
    if variant == "log":
        return logged(mz, it)
    if variant == "sqrt":
        return mz, np.sqrt(np.clip(it, 0, None))
    if variant == "mm":
        return windowed(*deisotoped(*floored(mz, it, 0.01)))
    return mz, it


# ---- inputs ----

def located(marker: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{marker}", recursive=True))
    if not hits:
        raise SystemExit(f"no {marker} under /kaggle/input")
    return Path(hits[0]).parent


def load_runner(path: Path):
    spec = importlib.util.spec_from_file_location("ice_runner_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def panel_spectra(answers: set) -> pd.DataFrame:
    """The panel's raw spectra: enveda-np-examples rows of the answers' InChIKey14s, in train order"""
    table = pq.read_table(ROOT / "data" / "raw" / "train.parquet",
                          columns=["inchikey14", "ingest_lib", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz",
                                   "adduct", "ionization_mode"],
                          filters=[("ingest_lib", "=", "enveda-np-examples")])
    frame = table.to_pandas()
    frame = frame[frame["inchikey14"].isin(answers)].reset_index(drop=True)
    frame["mz"] = [np.asarray(values, dtype=np.float64) for values in frame["ms2_mzs"]]
    frame["it"] = [np.asarray(values, dtype=np.float64) for values in frame["ms2_normalized_intensities"]]
    return frame


# ---- the replay (scripts/studies/sim_variants.py's, main's formula re-rank without the vetoes) ----

def z(values, ddof=0):
    known = np.isfinite(values)
    out = np.zeros(len(values))
    if known.sum() > 1:
        spread = float(np.std(values[known], ddof=ddof))
        if spread > 0:
            out[known] = (values[known] - values[known].mean()) / spread
    return out


def replay(window: pd.DataFrame, fragment: str, sims: list[str]) -> list[str]:
    keys = window["key"].tolist()
    weight = z(window["fused"].to_numpy(float))
    fragments = window[fragment].to_numpy(float)
    if np.isfinite(fragments).sum() > 1:
        known = np.isfinite(fragments)
        weight[known] += FRAGMENT_WEIGHT * z(fragments[known])
    formulas = window["formula"].tolist()
    order = list(range(len(keys)))
    for formula in set(f for f in formulas if isinstance(f, str)):
        slots = [i for i, f in enumerate(formulas) if f == formula]
        rank = dict(zip(slots, weight[slots]))
        columns = [window[s].to_numpy(float)[slots] for s in sims]
        columns = [c for c in columns if np.isfinite(c).sum() > 1]
        if len(slots) > 1 and columns:
            final = z(weight[slots], ddof=1) + sum(z(c, ddof=1) for c in columns)
            rank = dict(zip(slots, np.round(final / 1e-9)))
        for slot, index in zip(slots, sorted(slots, key=lambda i: -rank[i])):
            order[slot] = index
    return [keys[i] for i in order]


def first_in_formula(window: pd.DataFrame, answer: str, column: str) -> float | None:
    """1 if the column scores the answer above every other member of its formula in the window, 0 if not, None if
    the answer is not there or fewer than two members have a score"""
    rows = window[window["key"] == answer]
    if rows.empty or not isinstance(rows["formula"].iat[0], str):
        return None
    members = window[(window["formula"] == rows["formula"].iat[0]) & np.isfinite(window[column].to_numpy(float))]
    if len(members) < 2 or answer not in set(members["key"]):
        return None
    values = members[column].to_numpy(float)
    own = float(members.loc[members["key"] == answer, column].max())
    return float(own >= values.max() and (values == own).sum() == 1)


def interval(deltas: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    if not len(deltas):
        return float("nan"), float("nan")
    means = deltas[rng.integers(0, len(deltas), size=(BOOTSTRAP, len(deltas)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main_() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    dump = located("ice_runner-1.pickle")
    runner = load_runner(ROOT / "data" / "external" / "casmi26-iceberg" / "ice_runner.py")
    molecules = pd.read_parquet(dump / "molecules.parquet")
    molecules["molecule"] = molecules["molecule"].astype(str)
    answer_of = dict(zip(molecules["molecule"], molecules["inchikey14"].astype(str)))
    raw = panel_spectra(set(answer_of.values()))
    log(f"{len(raw):,} raw panel spectra of {raw['inchikey14'].nunique()} structures")
    covered = raw[(raw["ionization_mode"].astype(str) == "positive") & raw["adduct"].astype(str).isin(runner.COV)]
    by_answer = {key: group for key, group in covered.groupby("inchikey14")}
    report = {"variants": VARIANTS, "checks": {}}

    # ---- the simulators: each plan entry's raw spectrum, every variant's query, every prediction re-scored ----
    import pickle
    prepared = {}  # (mid, entry) -> {variant: (qm, qp)}; None when the raw spectrum was not found
    sims = {}  # (model, mid, smiles) -> {variant: per-spectrum similarities}
    found = missed = 0
    for model, pattern in (("sim0", "ice_runner-*.pickle"), ("sim1", "gl_runner-*.pickle")):
        for path in sorted(dump.glob(pattern)):
            kept = pickle.load(open(path, "rb"))
            for mid, by_smiles in kept["predictions"].items():
                mid = str(mid)
                plan = kept["spectra"].get(mid, [])
                for entry, (qm, qp, *_) in enumerate(plan):
                    if (mid, entry) in prepared:
                        continue
                    match = None
                    for row in (by_answer.get(answer_of.get(mid)) if answer_of.get(mid) in by_answer
                                else pd.DataFrame()).itertuples():
                        cm, cp = runner.prep_spectrum({"mz": row.mz, "it": row.it, "prec": float(row.precursor_mz)})
                        if len(cm) == len(qm) and np.array_equal(cm, np.asarray(qm)) and np.allclose(cp, qp):
                            match = row
                            break
                    if match is None:
                        missed += 1
                        prepared[(mid, entry)] = None
                        continue
                    found += 1
                    keep = match.mz <= float(match.precursor_mz) + 2.0
                    mz, it = match.mz[keep], match.it[keep]
                    queries = {}
                    for variant in SIM_VARIANTS:
                        cmz, cit = curated(mz, it, variant)
                        queries[variant] = runner.prep_spectrum({"mz": cmz, "it": cit, "prec": float(match.precursor_mz)})
                    queries["base"] = (np.asarray(qm, dtype=np.float64), np.asarray(qp, dtype=np.float64))
                    prepared[(mid, entry)] = queries
                for smiles, predictions in by_smiles.items():
                    per = {variant: [] for variant in SIM_VARIANTS}
                    peaks = []
                    for entry, prediction in enumerate(predictions):
                        if prediction is None or entry >= len(plan):
                            continue
                        queries = prepared.get((mid, entry))
                        pmz, pit = np.asarray(prediction[0], dtype=np.float64), np.asarray(prediction[1], dtype=np.float64)
                        peaks.append(len(plan[entry][0]))
                        for variant in SIM_VARIANTS:
                            if queries is None:
                                qm, qp = (np.asarray(plan[entry][0], dtype=np.float64),
                                          np.asarray(plan[entry][1], dtype=np.float64))
                            else:
                                qm, qp = queries["base" if variant == "min5" else variant]
                            side = (pmz, pit)
                            if variant in ("floor1b", "floor2b"):
                                side = floored(pmz, pit, float(variant[5:-1]) / 100.0)
                            elif variant == "log":
                                side = logged(pmz, pit)
                            cm, cp = runner.prep_query(side[0], side[1], runner.FLOOR, runner.TOPK, runner.POWER,
                                                       runner.ENTW)
                            value = runner.entropy_sim(qm, qp, cm, cp, runner.TOL, runner.PPM)
                            per[variant].append(value if np.isfinite(value) else np.nan)
                    if peaks:
                        per["_peaks"] = peaks
                        sims[(model, mid, smiles)] = per
            log(f"{path.name}: {len(sims):,} (model, molecule, candidate) kept; raw spectra found {found}, missed {missed}")
    report["checks"]["plan_entries_found"] = found
    report["checks"]["plan_entries_missed"] = missed

    def combined(per: dict, variant: str) -> float:
        values = np.asarray(per["base" if variant == "min5" else variant], dtype=float)
        if variant == "min5":
            enough = np.asarray(per["_peaks"]) >= 5
            if enough.any():
                values = values[enough]
        values = values[np.isfinite(values)]
        return float(values.mean()) if len(values) else np.nan

    # ---- the fragment score: main's own, on each variant of the molecule's first FRAGMENT_SPECTRA spectra ----
    sys.path.insert(0, str(ROOT))
    from casmi26 import pipeline as main
    spectra_of = {}
    for key, group in raw.groupby("inchikey14", sort=False):
        spectra_of[key] = [(mz, it, str(adduct), str(mode)) for mz, it, adduct, mode in
                           zip(group["mz"], group["it"], group["adduct"], group["ionization_mode"])][:main.FRAGMENT_SPECTRA]

    def fragment_spectra(key: str, variant: str) -> list:
        spectra = spectra_of.get(key, [])
        if variant == "min5":
            enough = [spectrum for spectrum in spectra if len(spectrum[0]) >= 5]
            return enough or spectra
        return [(*curated(mz, it, variant), adduct, mode) for mz, it, adduct, mode in spectra]

    rng = np.random.default_rng(13)
    splits = list(molecules["split"].unique())
    report["splits"] = {}
    gaps = {"sim0": [], "sim1": [], "fragment": []}
    for split in splits:
        window = pq.read_table(dump / "candidates.parquet",
                               filters=[("split", "=", split), ("source", "=", "window")]).to_pandas()
        window["molecule_id"] = window["molecule_id"].astype(str)
        window = window.sort_values(["molecule_id", "place"], kind="stable").reset_index(drop=True)
        answers = dict(zip(molecules.loc[molecules["split"] == split, "molecule"],
                           molecules.loc[molecules["split"] == split, "inchikey14"].astype(str)))
        for model in ("sim0", "sim1"):
            for variant in SIM_VARIANTS:
                window[f"{model}_{variant}"] = [
                    combined(sims[(model, m, s)], variant) if (model, m, s) in sims else np.nan
                    for m, s in zip(window["molecule_id"], window["smiles"])]
            both = window[model].notna() & window[f"{model}_base"].notna()
            gap = (window.loc[both, model] - window.loc[both, f"{model}_base"]).abs()
            gaps[model].append(float(gap.max()) if len(gap) else 0.0)
            log(f"{split}: {model} base recomputed on {int(both.sum()):,} rows, largest gap "
                f"{gap.max() if len(gap) else 0:.2e}; dump-only {int((window[model].notna() & window[f'{model}_base'].isna()).sum())}")
        for variant in FRAGMENT_VARIANTS:
            column = np.full(len(window), np.nan)
            for molecule, rows in window.groupby("molecule_id", sort=False).groups.items():
                key = answers.get(molecule)
                spectra = fragment_spectra(key, variant)
                scores = main._fragment_scores(spectra, window.loc[rows, "smiles"].tolist())
                column[np.asarray(rows)] = [np.nan if value is None else value for value in scores]
            window[f"fragment_{variant}"] = column
            if variant == "base":
                both = window["fragment"].notna() & np.isfinite(column)
                gap = (window.loc[both, "fragment"] - window.loc[both, "fragment_base"]).abs()
                gaps["fragment"].append(float(gap.max()) if len(gap) else 0.0)
                log(f"{split}: fragment base recomputed on {int(both.sum()):,} rows, largest gap "
                    f"{gap.max() if len(gap) else 0:.2e}, median {gap.median() if len(gap) else 0:.2e}")
            log(f"{split}: fragment {variant} scored")

        result = {"molecules": 0, "base": None, "sim": {}, "fragment": {}, "first": {}}
        rows_base, deltas = [], {}
        firsts = {}
        for molecule, group in window.groupby("molecule_id", sort=False):
            answer = answers.get(molecule)
            if answer is None:
                continue

            def rr(fragment: str, simulated: list[str]) -> float:
                ranked = replay(group, fragment, simulated)[:25]
                return 1.0 / (ranked.index(answer) + 1) if answer in ranked else 0.0

            base = rr("fragment", ["sim0", "sim1"])
            rows_base.append(base)
            for variant in SIM_VARIANTS:
                deltas.setdefault(("sim", variant), []).append(rr("fragment", [f"sim0_{variant}", f"sim1_{variant}"]) - base)
            for variant in FRAGMENT_VARIANTS:
                deltas.setdefault(("fragment", variant), []).append(rr(f"fragment_{variant}", ["sim0", "sim1"]) - base)
            for column in [f"sim0_{v}" for v in SIM_VARIANTS] + [f"sim1_{v}" for v in SIM_VARIANTS] + \
                    [f"fragment_{v}" for v in FRAGMENT_VARIANTS]:
                value = first_in_formula(group, answer, column)
                if value is not None:
                    firsts.setdefault(column, []).append(value)
        result["molecules"] = len(rows_base)
        result["base"] = float(np.mean(rows_base)) if rows_base else None
        for (kind, variant), values in deltas.items():
            values = np.asarray(values)
            low, high = interval(values, rng)
            result[kind][variant] = {"delta": float(values.mean()), "low": low, "high": high,
                                     "up": int((values > 1e-9).sum()), "down": int((values < -1e-9).sum())}
        result["first"] = {column: {"rate": float(np.mean(values)), "n": len(values)} for column, values in firsts.items()}
        report["splits"][split] = result
        log(f"== {split}: {result['molecules']} molecules, base MRR {result['base']:.4f}")
        for kind in ("sim", "fragment"):
            for variant, read in result[kind].items():
                log(f"   {kind:8s} {variant:9s} {read['delta']:+.4f} [{read['low']:+.4f}, {read['high']:+.4f}] "
                    f"up {read['up']} down {read['down']}")
        for column, read in sorted(result["first"].items()):
            log(f"   first in formula {column:18s} {read['rate']:.3f} of {read['n']}")
        (OUT / "curation_isomers.json").write_text(json.dumps(report, indent=1))
    report["checks"]["largest_gaps"] = gaps
    (OUT / "curation_isomers.json").write_text(json.dumps(report, indent=1))
    log(f"written {OUT / 'curation_isomers.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main_())
