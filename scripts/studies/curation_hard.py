#!/usr/bin/env python3
"""The simulators' query curation (scripts/studies/curation_isomers.py's variants) on the 2,000 hard enveda-180 isomer sets
(scripts/build/sim_enveda.py --hard, kept in turhantas/casmi26-ensim v3; nothing was fit on them): each structure's own
enveda-180 spectra against its ~20 nearest pool formula-mates, every candidate predicted by both runners. Each variant
of the raw query is prepared by the runner as before and re-scores every kept prediction; the read is the true
structure's MRR among its candidates per simulator, paired against the runners' own scoring (which the base
reproduces: the check).

Usage (a Kaggle job): python3 scripts/studies/curation_hard.py
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import curation_isomers as ci  # noqa: E402

STARTED = time.time()
ROOT = Path(__file__).resolve().parents[2]
OUT = ci.OUT
VARIANTS = ["base", "floor0.5", "floor1", "floor2", "floor5", "floor1b", "deiso", "top6w50", "top128", "top64", "mm",
            "f1w", "dw"]
MODELS = (("ICEBERG", "ice_runner-enveda-hard.pickle"), ("GLACIER", "gl_runner-enveda-hard.pickle"))


def log(message: str) -> None:
    print(f"[{time.time() - STARTED:7.1f} s] {message}", flush=True)


def curated(mz, it, variant: str):
    if variant == "f1w":
        return ci.windowed(*ci.floored(mz, it, 0.01))
    if variant == "dw":
        return ci.windowed(*ci.deisotoped(mz, it))
    return ci.curated(mz, it, variant)


def read_rows(rows: list[int]) -> dict:
    """{train row: (m/z, intensities, precursor m/z)}"""
    wanted_all = np.array(sorted(set(rows)), dtype=np.int64)
    file = pq.ParquetFile(ROOT / "data" / "raw" / "train.parquet")
    out, start = {}, 0
    for group in range(file.num_row_groups):
        stop = start + file.metadata.row_group(group).num_rows
        wanted = wanted_all[np.searchsorted(wanted_all, start):np.searchsorted(wanted_all, stop)]
        if len(wanted):
            table = file.read_row_group(group, columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"])
            table = table.take(pa.array(wanted - start)).to_pydict()
            for row, mz, it, prec in zip(wanted, table["ms2_mzs"], table["ms2_normalized_intensities"],
                                         table["precursor_mz"]):
                out[int(row)] = (np.asarray(mz or [], dtype=np.float64), np.asarray(it or [], dtype=np.float64),
                                 float(prec))
        start = stop
    return out


def rank_of(values: np.ndarray) -> float:
    own = values[0]
    others = values[1:][np.isfinite(values[1:])]
    return 1.0 + float((others > own + 1e-12).sum()) + 0.5 * float((np.abs(others - own) <= 1e-12).sum())


def main_() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    run = ci.located("sim_enveda_hard_meta.json")
    described = json.loads((run / "sim_enveda_hard_meta.json").read_text())
    runner = ci.load_runner(ROOT / "data" / "external" / "casmi26-iceberg" / "ice_runner.py")
    raw = read_rows([row for d in described.values() for row in d["rows"]])
    log(f"{len(described):,} hard structures, {len(raw):,} raw spectra read")
    report = {"variants": VARIANTS, "models": {}}
    rng = np.random.default_rng(13)
    for model, name in MODELS:
        with open(run / name, "rb") as file:
            dump = pickle.load(file)
        plans, predictions = dump["spectra"], dump["predictions"]
        del dump
        found = missed = 0
        rr = {variant: [] for variant in VARIANTS}
        sizes = []
        for mid, d in described.items():
            plan = plans.get(mid) or plans.get(str(mid))
            by_smiles = predictions.get(mid) or predictions.get(str(mid)) or {}
            if not plan:
                continue
            queries = []  # per plan entry: {variant: (qm, qp)}
            for qm, qp, *_ in plan:
                match = None
                for row in d["rows"]:
                    if int(row) not in raw:
                        continue
                    mz, it, prec = raw[int(row)]
                    cm, cp = runner.prep_spectrum({"mz": mz, "it": it, "prec": prec})
                    if len(cm) == len(qm) and np.array_equal(cm, np.asarray(qm)) and np.allclose(cp, qp):
                        match = (mz, it, prec)
                        break
                prepared = {"base": (np.asarray(qm, dtype=np.float64), np.asarray(qp, dtype=np.float64))}
                if match is None:
                    missed += 1
                else:
                    found += 1
                    mz, it, prec = match
                    keep = mz <= prec + 2.0
                    for variant in VARIANTS[1:]:
                        cmz, cit = curated(mz[keep], it[keep], variant)
                        prepared[variant] = runner.prep_spectrum({"mz": cmz, "it": cit, "prec": prec})
                queries.append(prepared)
            candidates = [d["smiles"]] + list(dict.fromkeys(s for key, s, _ in d["decoys"] if key != d["key"]))
            scores = {variant: [] for variant in VARIANTS}
            for smiles in candidates:
                found_predictions = by_smiles.get(smiles)
                if found_predictions is None or len(found_predictions) != len(plan):
                    for variant in VARIANTS:
                        scores[variant].append(np.nan)
                    continue
                per = {variant: [] for variant in VARIANTS}
                for prepared, prediction in zip(queries, found_predictions):
                    if prediction is None:
                        continue
                    pmz, pit = np.asarray(prediction[0], dtype=np.float64), np.asarray(prediction[1], dtype=np.float64)
                    for variant in VARIANTS:
                        qm, qp = prepared.get(variant, prepared["base"])
                        side = ci.floored(pmz, pit, 0.01) if variant == "floor1b" else (pmz, pit)
                        cm, cp = runner.prep_query(side[0], side[1], runner.FLOOR, runner.TOPK, runner.POWER, runner.ENTW)
                        value = runner.entropy_sim(qm, qp, cm, cp, runner.TOL, runner.PPM)
                        if np.isfinite(value):
                            per[variant].append(value)
                for variant in VARIANTS:
                    scores[variant].append(float(np.mean(per[variant])) if per[variant] else np.nan)
            base = np.array(scores["base"], dtype=float)
            if not np.isfinite(base[0]) or np.isfinite(base[1:]).sum() < 2:
                continue
            sizes.append(int(np.isfinite(base).sum()))
            for variant in VARIANTS:
                values = np.array(scores[variant], dtype=float)
                rr[variant].append(1.0 / rank_of(values) if np.isfinite(values[0]) else 0.0)
        base = np.array(rr["base"])
        reading = {"structures": len(base), "base_mrr": float(base.mean()), "found": found, "missed": missed,
                   "median_candidates": float(np.median(sizes)) if sizes else None, "variants": {}}
        for variant in VARIANTS[1:]:
            delta = np.array(rr[variant]) - base
            means = delta[rng.integers(0, len(delta), size=(ci.BOOTSTRAP, len(delta)))].mean(axis=1)
            reading["variants"][variant] = {
                "mrr": float(np.mean(rr[variant])), "delta": float(delta.mean()),
                "low": float(np.quantile(means, 0.025)), "high": float(np.quantile(means, 0.975)),
                "up": int((delta > 1e-9).sum()), "down": int((delta < -1e-9).sum())}
        report["models"][model] = reading
        log(f"{model}: {reading['structures']} structures (raw spectra found {found}, missed {missed}), base MRR "
            f"{reading['base_mrr']:.4f}")
        for variant, read in reading["variants"].items():
            log(f"   {variant:9s} {read['delta']:+.4f} [{read['low']:+.4f}, {read['high']:+.4f}] up {read['up']} "
                f"down {read['down']}")
        (OUT / "curation_hard.json").write_text(json.dumps(report, indent=1))
    log(f"written {OUT / 'curation_hard.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main_())
