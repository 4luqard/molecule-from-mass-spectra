#!/usr/bin/env python3
"""Two of the data page's resources, measured before any integration:

1. DreaMS (GeMS-pretrained spectrum embeddings; hengck23/hengck23-dreams-enveda-casmi26's minimal model and state
   dict): library matching by the cosine of DreaMS embeddings, on scripts/studies/curation_library.py's query sets and
   shortlists (panel: 250 enveda-np-examples structures; e180x: 800 enveda-180 structures other libraries hold),
   against main's binned cosine and the curated one ("mm_b") on the same molecules, and both combined.
2. MIST-CF / SIRIUS (formula annotation): the ceiling a perfect formula ranker could add to main's ranking, from the
   panel's window dump (turhantas/casmi26-simdump): how often the final first guess has another formula than the
   answer's while the answer is in the window.

Known limit (20 Nov run): the budget cut embeds rows in train order, which leaves every molecule of a set it cuts
incomplete (e180x was read for no molecule); a rerun under a budget should embed molecule by molecule. fp16 autocast
gives NaN embeddings with this model, so it runs in fp32 (about 146 spectra a second on Kaggle's GPU).

Usage (a Kaggle GPU job): python3 scripts/studies/curation_dreams.py [BUDGET_SECONDS]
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import curation_library as cl  # noqa: E402

STARTED = time.time()
ROOT = Path(__file__).resolve().parents[2]
OUT = cl.OUT
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 3000.0  # seconds of embedding before e180x is cut short
BATCH = 128  # DreaMS's pairwise m/z features take batch x 101 x 101 x width: 1,024 spectra needed 19 GB


def log(message: str) -> None:
    print(f"[{time.time() - STARTED:7.1f} s] {message}", flush=True)


def formula_ceiling(report: dict) -> None:
    hits = sorted(glob.glob("/kaggle/input/**/ice_runner-1.pickle", recursive=True))
    if not hits:
        report["formula_ceiling"] = "no window dump mounted"
        return
    run = Path(hits[0]).parent
    molecules = pd.read_parquet(run / "molecules.parquet")
    window = pq.read_table(run / "candidates.parquet", filters=[("source", "=", "window")]).to_pandas()
    out = {}
    for split, group in window.groupby("split"):
        answers = dict(zip(molecules.loc[molecules["split"] == split, "molecule"].astype(str),
                           molecules.loc[molecules["split"] == split, "inchikey14"].astype(str)))
        counts = {"molecules": 0, "answer_in_window": 0, "first_other_formula": 0, "answer_first": 0,
                  "answer_formula_first_but_not_answer": 0, "rr_if_formula_first": 0.0, "rr_now": 0.0}
        for molecule, rows in group.groupby(group["molecule_id"].astype(str)):
            answer = answers.get(molecule)
            if answer is None:
                continue
            counts["molecules"] += 1
            rows = rows.sort_values("reranked" if "reranked" in rows else "place", kind="stable")
            keys, formulas = rows["key"].astype(str).tolist(), rows["formula"].tolist()
            if answer not in keys:
                continue
            counts["answer_in_window"] += 1
            own = formulas[keys.index(answer)]
            position = keys.index(answer) + 1
            counts["rr_now"] += 1.0 / position if position <= 25 else 0.0
            if keys[0] == answer:
                counts["answer_first"] += 1
            elif formulas[0] != own:
                counts["first_other_formula"] += 1
            else:
                counts["answer_formula_first_but_not_answer"] += 1
            # a perfect formula ranker: the answer's formula's members first, in their order
            same = [k for k, f in zip(keys, formulas) if f == own]
            better = same.index(answer) + 1
            counts["rr_if_formula_first"] += 1.0 / better if better <= 25 else 0.0
        n = max(counts["molecules"], 1)
        counts["mrr_now"] = counts["rr_now"] / n
        counts["mrr_if_formula_first"] = counts["rr_if_formula_first"] / n
        out[split] = counts
        log(f"formula ceiling {split}: {json.dumps(counts)}")
    report["formula_ceiling"] = out


def main_() -> int:
    import torch
    from casmi26 import pipeline as main
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    try:
        formula_ceiling(report)
    except Exception as error:
        report["formula_ceiling_error"] = repr(error)
        log(f"formula ceiling failed: {error!r}")
    (OUT / "curation_dreams.json").write_text(json.dumps(report, indent=1, default=str))

    model_dir = Path(sorted(glob.glob("/kaggle/input/**/dreams_minimal_model.py", recursive=True))[0]).parent
    spec = importlib.util.spec_from_file_location("dreams_minimal_model", model_dir / "dreams_minimal_model.py")
    dreams = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dreams)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = dreams.load_model(model_dir / "embedding_model_state_dict.pt", device=device)
    log(f"DreaMS loaded on {device}")

    meta = pq.read_table(cl.TRAIN, columns=["inchikey14", "ingest_lib", "adduct", "precursor_mz", "molecular_formula",
                                            "ionization_mode"]).to_pandas()
    meta["adduct"] = meta["adduct"].astype("category")
    meta["molecular_formula"] = meta["molecular_formula"].astype("category")
    matchers = [main._precursor_mz_matcher(meta), main._molecule_mass_matcher(main._molecule_masses(meta))]
    sets = cl.sets_of(meta)
    keys = meta["inchikey14"].astype(str).to_numpy()
    spent = 0.0
    results = {}
    rng = np.random.default_rng(13)
    half = None  # whether fp16 autocast agrees with fp32, decided on the first set's first rows
    for set_name in ("panel", "e180x"):
        molecules = []
        for key, query, own in sets[set_name]:
            spectra = meta.loc[query, ["adduct", "precursor_mz"]].astype({"adduct": str})
            shortlist = np.setdiff1d(main._shortlist(matchers, spectra), own)
            if len(shortlist):
                molecules.append((key, query, shortlist))
        rows = np.unique(np.concatenate([np.concatenate([q, s]) for _, q, s in molecules]))
        peaks = cl.Peaks(rows)
        started = time.time()
        log(f"{set_name}: {len(molecules)} molecules, {len(rows):,} rows to embed")
        vectors_base, vectors_mm = peaks.vectors("base"), peaks.vectors("mm")
        position = {row: index for index, row in enumerate(rows)}
        prepared, owners = [], []
        for index in range(len(rows)):
            a, b = peaks.indptr[index], peaks.indptr[index + 1]
            mz, it = peaks.mz[a:b], peaks.it[a:b]
            ok = (mz > 0) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
            if ok.any():
                prepared.append(dreams.preprocess_spectrum(mz[ok], it[ok], float(peaks.prec[index])))
                owners.append(index)
        owners = np.array(owners, dtype=np.int64)
        log(f"{set_name}: {len(owners):,} of {len(rows):,} spectra have peaks to embed")

        def embedded(batch, fp16):
            parts = []
            for start in range(0, len(batch), BATCH):
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=fp16 and device == "cuda"):
                    parts.append(dreams.embed_preprocessed(model, np.stack(batch[start:start + BATCH])).astype(np.float32))
            emb = np.concatenate(parts)
            return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)

        if half is None:
            probe = prepared[:1024]
            agreement = float(np.mean(np.sum(embedded(probe, True) * embedded(probe, False), axis=1)))
            half = agreement >= 0.999
            report["fp16_agreement"] = agreement
            log(f"fp16 against fp32 on {len(probe)} spectra: mean cosine {agreement:.5f}; fp16 {'on' if half else 'off'}")
        matrix = np.zeros((len(rows), 1024), dtype=np.float16)
        attempted = len(rows)
        for start in range(0, len(owners), BATCH):
            matrix[owners[start:start + BATCH]] = embedded(prepared[start:start + BATCH], half).astype(np.float16)
            if set_name == "e180x" and spent + (time.time() - started) > BUDGET:
                attempted = int(owners[min(start + BATCH, len(owners)) - 1]) + 1
                log(f"budget reached: rows up to {attempted:,} of {len(rows):,} embedded")
                break
        done = np.zeros(len(rows), dtype=bool)
        done[:attempted] = True  # attempted rows: embedded, or all zero when the spectrum has no peaks
        del prepared
        spent += time.time() - started
        log(f"{set_name}: embedding took {time.time() - started:.0f} s")
        per = {name: [] for name in ("base", "mm", "dreams", "dreams+mm", "dreams+base")}
        for key, query, shortlist in molecules:
            qpos = np.array([position[row] for row in query])
            lpos = np.array([position[row] for row in shortlist])
            if not done[lpos].all() or not done[qpos].all():
                continue  # cut by the budget: scored on complete molecules only
            codes, inverse = np.unique(keys[shortlist], return_inverse=True)
            answer_code = int(np.searchsorted(codes, key))
            if not (answer_code < len(codes) and codes[answer_code] == key):
                for name in per:
                    per[name].append((0.0, 0.0))
                continue
            base = np.asarray((vectors_base[lpos] @ vectors_base[qpos].T).max(axis=1).todense()).ravel()
            queries_mm = vectors_mm[qpos] if vectors_mm[qpos].nnz else vectors_base[qpos]
            mm = np.asarray((vectors_mm[lpos] @ queries_mm.T).max(axis=1).todense()).ravel()
            dream = (matrix[lpos].astype(np.float32) @ matrix[qpos].astype(np.float32).T).max(axis=1)
            for name, scores in (("base", base), ("mm", mm), ("dreams", dream), ("dreams+mm", (dream + mm) / 2),
                                 ("dreams+base", (dream + base) / 2)):
                best = np.full(len(codes), -1.0)
                np.maximum.at(best, inverse, scores)
                own_score = best[answer_code]
                others = np.delete(best, answer_code)
                rank = 1 + (others > own_score + 1e-7).sum() + 0.5 * (np.abs(others - own_score) <= 1e-7).sum()
                per[name].append((float(rank == 1), 1.0 / rank if rank <= 25 else 0.0))
        base_values = np.array(per["base"])
        summary = {}
        for name, values in per.items():
            values = np.array(values)
            delta = values[:, 1] - base_values[:, 1]
            means = delta[rng.integers(0, len(delta), size=(cl.BOOTSTRAP, len(delta)))].mean(axis=1)
            summary[name] = {"molecules": len(values), "first": float(values[:, 0].mean()),
                             "mrr": float(values[:, 1].mean()), "mrr_delta": float(delta.mean()),
                             "low": float(np.quantile(means, 0.025)), "high": float(np.quantile(means, 0.975)),
                             "up": int((delta > 1e-9).sum()), "down": int((delta < -1e-9).sum())}
            read = summary[name]
            log(f"{set_name} {name:12s} first {read['first']:.3f} mrr {read['mrr']:.3f} ({read['mrr_delta']:+.4f} "
                f"[{read['low']:+.4f}, {read['high']:+.4f}]) up {read['up']} down {read['down']} n {read['molecules']}")
        results[set_name] = summary
        report["results"] = results
        (OUT / "curation_dreams.json").write_text(json.dumps(report, indent=1, default=str))
    log(f"written {OUT / 'curation_dreams.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main_())
