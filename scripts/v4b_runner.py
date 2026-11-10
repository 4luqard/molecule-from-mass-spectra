#!/usr/bin/env python3
"""Ranks each query molecule's candidates with ahmedberatozer's v4b engine and writes its ranked list, for
main.ENGINE_V4B to fuse with main's own (docs/own-beams.md, "the next two levers").

The engine is the published model dataset ahmedberatozer/casmi26-v4b-models, run as its MANIFEST describes: the casmi
package's evidence engine (library search, analog propagation, FPNet, fragmentation and subformula channels, and
structures derived from strong analogs), fe_v4's five feature families over FPNet A, B and a DreaMS fine-tune, and its
four-booster LightGBM ranker; FPNet full1 is its engine's fingerprint model, the pool ahmedberatozer/casmi26-v2-pool. As
its authors use it, a pool structure's ranker score is then standardized over the list and its documentation
(ln(1 + substances) + ln(1 + PubMed), the popularity prior's pool arrays) added at --popularity; generated structures
keep their places.

Every network in it learned from all of train, so no verification set drawn from train judges it fairly: its lists
are read on the board alone.

Usage: python3 v4b_runner.py --spectra SPECTRA.parquet --train TRAIN.parquet --models V4B_DIR --pool POOL_DIR
                             --fpnet FPNET_FULL1.pt --prior PRIOR_DIR --out LISTS.parquet [--work DIR] [--device cuda]
                             [--budget SECONDS] [--depth 60] [--popularity 0.15] [--molecules N]
Writes LISTS.parquet (molecule_id, rank, smiles, key, score, generated, lib_max) and LISTS.json (a summary).
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

POOL_FILES = ("pool_meta.parquet", "pool_fp.npy", "pool_frag_off.npy", "pool_frag_mass.npy", "fp_bits.npy",
              "train_structs.parquet", "train_fp_sel.npy")
STARTED = time.time()


def log(message: str) -> None:
    print(f"[{time.time() - STARTED:8.1f} s] v4b: {message}", flush=True)


def spectra_of(group):
    """The engine's query spectra of one molecule's rows, as its authors build them"""
    import numpy as np
    spectra = []
    for row in group.itertuples():
        energy = row.collision_energy_ev
        energies = np.atleast_1d(np.asarray(energy, dtype=float)) if energy is not None else np.zeros(0)
        spectra.append(dict(mz=np.asarray(row.ms2_mzs, np.float64), it=np.asarray(row.ms2_normalized_intensities, np.float64),
                            mode=1 if row.ionization_mode == "positive" else -1, adduct=row.adduct,
                            prec=float(row.precursor_mz), ce=float(energies.mean()) if len(energies) else np.nan,
                            ce_n=int(len(energies)) if len(energies) else 1))
    return spectra


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--spectra", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True, help="casmi26-v4b-models' directory")
    parser.add_argument("--pool", type=Path, required=True, help="casmi26-v2-pool's directory")
    parser.add_argument("--fpnet", type=Path, required=True, help="fpnet_full1.pt")
    parser.add_argument("--prior", type=Path, help="the popularity prior's directory (pool_lsid.npy, pool_lpmid.npy)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("/tmp/v4b-work"))  # outside /kaggle/working, which a job
    # downloads whole
    parser.add_argument("--device", default=None)
    parser.add_argument("--budget", type=float, default=None, help="seconds after which no further molecule is read")
    parser.add_argument("--depth", type=int, default=60, help="structures kept per molecule")
    parser.add_argument("--popularity", type=float, default=0.15, help="weight of a pool structure's documentation")
    parser.add_argument("--molecules", type=int, default=None, help="read only the first N molecules")
    args = parser.parse_args()

    os.environ.setdefault("NUMBA_CACHE_DIR", str(args.work / "numba-cache"))  # the dataset's directory is read-only
    args.work.mkdir(parents=True, exist_ok=True)
    code = args.models / "code"
    sys.path[:0] = [str(code), str(code / "fe_v4")]

    import numpy as np
    import pandas as pd
    import torch
    import lightgbm as lgb

    for name in POOL_FILES:
        target = args.work / name
        if not target.exists():
            target.symlink_to((args.pool / name).resolve())
    from casmi.build import build_spec_cache
    if not (args.work / "spec_meta.parquet").exists():
        build_spec_cache(str(args.train), str(args.work))
    log("built the library's spectrum cache")

    from casmi import chem, fpnet
    from casmi.engine import FEATURES, Engine, EngineCfg
    from casmi.library import Library
    from casmi.pool import Pool
    import v1engine

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    manifest = json.loads((args.models / "MANIFEST.json").read_text())
    library, pool = Library(str(args.work)), Pool(str(args.work))
    train_fp = np.load(args.work / "train_fp_sel.npy")
    bank = fpnet.ModelBank([str(args.fpnet)], device=device)
    engine = Engine(library, pool, train_fp, EngineCfg(generate=True), bank)
    families = v1engine.V1FE(engine, [str(args.models / model["file"]) for model in manifest["fe_models"]],
                             manifest["families"], device=device)
    if "derivation" in manifest["families"]:
        mismatches = families.mods["derivation"].self_test()
        log(f"derivation prior self-test: {mismatches} mismatches")
        if mismatches:
            raise RuntimeError("RDKit differs from the build the derivation priors were made with")
    ranker = pickle.load(open(args.models / manifest["ranker"]["file"], "rb"))
    ranker_features = list(ranker["features"])
    boosters = [lgb.Booster(model_str=text) for text in ranker["boosters"]]
    documentation = None
    if args.popularity and args.prior is not None:
        documentation = (np.load(args.prior / "pool_lsid.npy").astype(np.float64)
                         + np.load(args.prior / "pool_lpmid.npy").astype(np.float64))
        if len(documentation) != len(pool.key):
            raise ValueError("the prior's pool arrays and the pool are not row for row")
    log(f"engine ready on the {device}: {len(ranker_features)} ranker features, {len(boosters)} boosters")

    spectra = pd.read_parquet(args.spectra)
    spectra["neutral"] = chem.neutral_mass(spectra["precursor_mz"].to_numpy(np.float64), spectra["adduct"].to_numpy())
    molecules = list(spectra.groupby("molecule_id", sort=False))[:args.molecules]
    rows, errors, read, out_of_time = [], 0, 0, 0
    for number, (molecule_id, group) in enumerate(molecules, 1):
        if args.budget is not None and time.time() - STARTED > args.budget:
            out_of_time = len(molecules) - number + 1
            log(f"out of time: {out_of_time} molecules left unread")
            break
        masses = group["neutral"].to_numpy()
        masses = masses[np.isfinite(masses)]
        if not len(masses):
            continue
        try:
            candidates, x, f, names, info = families.run(spectra_of(group), float(np.median(masses)))
            read += 1
            if not len(candidates.pid):
                continue
            position = {name: index for index, name in enumerate(list(FEATURES) + list(names))}
            missing = [name for name in ranker_features if name not in position]
            if missing:
                raise RuntimeError(f"ranker features not produced: {missing[:5]}")
            features = np.ascontiguousarray(np.concatenate([x, f], 1)[:, [position[name] for name in ranker_features]],
                                            dtype=np.float32)
            score = np.mean([booster.predict(features, num_threads=4) for booster in boosters], axis=0)
            kept, seen = [], set()
            for index in np.argsort(-score, kind="stable"):
                key = candidates.key[index]
                if key in seen:
                    continue
                seen.add(key)
                kept.append(index)
                if len(kept) >= args.depth:
                    break
            kept = np.asarray(kept)
            ordered, final = kept, score[kept]
            pid = np.asarray(candidates.pid)[kept]
            if documentation is not None and len(kept) > 1:  # the authors' pool popularity re-rank (v19, mu 0.15)
                z = (final - final.mean()) / (final.std() + 1e-9)
                generated = pid < 0
                fused = z + args.popularity * np.where(generated, 0.0, documentation[np.maximum(pid, 0)])
                order = np.empty(len(kept), np.int64)
                order[generated] = np.flatnonzero(generated)  # generated structures keep their places
                in_pool = np.flatnonzero(~generated)
                order[~generated] = in_pool[np.argsort(-fused[in_pool], kind="stable")]
                ordered, final = kept[order], fused[order]
            lib_max = float(info.get("lib_max", 0.0))
            for rank, (index, value) in enumerate(zip(ordered, final), 1):
                rows.append((str(molecule_id), rank, candidates.smiles[index], candidates.key[index], float(value),
                             bool(candidates.pid[index] < 0), lib_max))
        except Exception as error:  # a molecule the engine cannot read keeps main's list alone
            errors += 1
            log(f"{molecule_id}: {type(error).__name__}: {error}")
        if number % 25 == 0 or number == len(molecules):
            log(f"{number}/{len(molecules)} molecules")
    frame = pd.DataFrame(rows, columns=["molecule_id", "rank", "smiles", "key", "score", "generated", "lib_max"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.out, index=False)
    summary = {"molecules": len(molecules), "read": read, "listed": int(frame["molecule_id"].nunique()),
               "errors": errors, "out_of_time": out_of_time, "rows": len(frame),
               "generated_rows": int(frame["generated"].sum()), "seconds": round(time.time() - STARTED, 1),
               "device": device}
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    log(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
