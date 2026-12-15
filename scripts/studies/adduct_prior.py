#!/usr/bin/env python3
"""Which of the test's ten adducts a structure forms, learned on enveda-180 (the test's instrument and pipeline), as a
new isomer signal: among a formula's members the one whose predicted adduct profile best explains the adducts the
molecule was observed as. Spectra that formed a weak ion were dropped from the test (base peak under 1,000 counts),
so the adducts a molecule shows reflect its acid and base sites, which differ between isomers where FPNet's
fingerprints and the simulators' fragments may not.

Model: an MLP over the pool's FPNet fingerprint bits (pool_fp.npy, 10,232 bits) predicting each adduct's presence,
trained on enveda-180's structures (the panel's left out), checked on a held-out tenth (AUC per adduct). Read on the
panel's splits of a candidate dump (turhantas/casmi26-dps-dump): each window member's log-likelihood of the panel
molecule's observed adducts (train's enveda-np-examples rows of its answer), its MRR among the answer's formula's
members, and main's formula re-rank replayed with it added (formula-z, beside the pool documentation and support).

Usage (on Kaggle, GPU): python3 scripts/kaggle/job_on_kaggle.py --gpu --image --dataset turhantas/casmi26-dps-dump
        --kernel turhantas/casmi26-job-adduct scripts/studies/adduct_prior.py [EPOCHS]
Writes job/adduct_prior.json and job/adduct_model.pt.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from casmi26 import pipeline as main  # noqa: E402

OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output")
ADDUCTS = list(main.TEST_ADDUCTS)
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
PANEL_SPLITS = ["novel", "np", "lowdoc", "outside"]
WEIGHTS = (0.25, 0.5, 1.0)


def unpack(batch: torch.Tensor, nbits: int) -> torch.Tensor:
    shifts = torch.arange(7, -1, -1, device=batch.device, dtype=torch.uint8)
    bits = (batch.unsqueeze(-1) >> shifts) & 1
    return bits.reshape(batch.shape[0], -1)[:, :nbits].float()


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    positive, negative = scores[labels == 1], scores[labels == 0]
    if not len(positive) or not len(negative):
        return float("nan")
    ranks = pd.Series(np.concatenate([positive, negative])).rank().to_numpy()
    return float((ranks[:len(positive)].sum() - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative)))


def z(values: np.ndarray, ddof: int = 0) -> np.ndarray:
    known = np.isfinite(values)
    out = np.zeros(len(values))
    if known.sum() > 1:
        spread = float(np.std(values[known], ddof=ddof))
        if spread > 0:
            out[known] = (values[known] - values[known].mean()) / spread
    return out


def replay(window: pd.DataFrame, extra: dict) -> list:
    """main's formula re-rank at the dump's settings (scratchpad replay3.py): pool documentation and support 0.5"""
    window = window.sort_values("place", kind="stable")
    keys = window["key"].tolist()
    weight = z(window["fused"].to_numpy(float))
    fragments = window["fragment"].to_numpy(float)
    if np.isfinite(fragments).sum() > 1:
        known = np.isfinite(fragments)
        weight[known] += 0.5 * z(fragments[known])
    formulas = window["formula"].tolist()
    order = list(range(len(keys)))
    terms = {"pooldoc": 0.5, "support": 0.5, **extra}
    for formula in set(f for f in formulas if isinstance(f, str)):
        slots = [i for i, f in enumerate(formulas) if f == formula]
        rank = dict(zip(slots, weight[slots]))
        columns = [(window[s].to_numpy(float)[slots], 1.0) for s in ("sim0", "sim1")]
        columns += [(window[s].to_numpy(float)[slots], w) for s, w in terms.items() if w]
        columns = [(c, w) for c, w in columns if np.isfinite(c).sum() > 1]
        if len(slots) > 1 and columns:
            final = z(weight[slots], ddof=1) + sum(w * z(c, ddof=1) for c, w in columns)
            rank = dict(zip(slots, np.round(final / 1e-9)))
        for slot, index in zip(slots, sorted(slots, key=lambda i: -rank[i])):
            order[slot] = index
    return [keys[i] for i in order]


def main_() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    table = pq.read_table("data/raw/train.parquet", columns=["ingest_lib", "inchikey14", "adduct"])
    table = table.filter(pc.is_in(table["ingest_lib"], value_set=__import__("pyarrow").array(
        ["enveda-180", "enveda-np-examples"])))
    frame = table.to_pandas()
    frame = frame[frame["adduct"].isin(ADDUCTS)]
    observed = (frame.assign(value=1).pivot_table(index=["ingest_lib", "inchikey14"], columns="adduct", values="value",
                                                  aggfunc="max", fill_value=0).reindex(columns=ADDUCTS, fill_value=0))
    panel = observed.loc["enveda-np-examples"]
    train = observed.loc["enveda-180"]
    train = train[~train.index.isin(panel.index)]
    print(f"structures: enveda-180 {len(train):,} (panel's left out), panel {len(panel)}; adduct rates "
          f"{dict(zip(ADDUCTS, np.round(train.mean().to_numpy(), 3)))}", flush=True)

    meta = pd.read_parquet(main._dataset_dir(*main.FPNET_POOL) / "pool_meta.parquet", columns=["key"])
    row_of = pd.Series(np.arange(len(meta)), index=meta["key"].astype(str).to_numpy())
    row_of = row_of[~row_of.index.duplicated()]
    fingerprints = np.load(main._dataset_dir(*main.FPNET_POOL) / "pool_fp.npy", mmap_mode="r")
    nbits = fingerprints.shape[1] * 8  # FPNet's bits and the packing's padding, never set
    keys = train.index.intersection(row_of.index)
    rows = row_of.loc[keys].to_numpy()
    order = np.argsort(rows)
    keys, rows = keys[order], rows[order]
    x_all = np.asarray(fingerprints[rows])  # sorted rows: one pass over the memory map
    y_all = train.loc[keys].to_numpy(np.float32)
    print(f"{len(keys):,} enveda-180 structures with pool fingerprints ({nbits} bits); {time.time() - started:.0f} s",
          flush=True)
    rng = np.random.default_rng(7)
    held = rng.random(len(keys)) < 0.1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.nn.Sequential(torch.nn.Linear(nbits, 512), torch.nn.ReLU(), torch.nn.Dropout(0.2),
                                torch.nn.Linear(512, 256), torch.nn.ReLU(), torch.nn.Linear(256, len(ADDUCTS))).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_of = torch.nn.BCEWithLogitsLoss()
    x_train, y_train = torch.from_numpy(x_all[~held]), torch.from_numpy(y_all[~held])
    x_held, y_held = torch.from_numpy(x_all[held]), y_all[held]

    def predict(packed: np.ndarray) -> np.ndarray:
        model.eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(packed), 4096):
                batch = torch.from_numpy(np.ascontiguousarray(packed[start:start + 4096])).to(device)
                out.append(torch.sigmoid(model(unpack(batch, nbits))).cpu().numpy())
        model.train()
        return np.concatenate(out) if out else np.zeros((0, len(ADDUCTS)), np.float32)

    for epoch in range(EPOCHS):
        permutation = torch.randperm(len(x_train))
        total = 0.0
        for start in range(0, len(permutation), 1024):
            index = permutation[start:start + 1024]
            batch = x_train[index].to(device)
            loss = loss_of(model(unpack(batch, nbits)), y_train[index].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss) * len(index)
        held_scores = predict(x_held.numpy())
        aucs = {adduct: round(auc(held_scores[:, i], y_held[:, i]), 3) for i, adduct in enumerate(ADDUCTS)
                if y_held[:, i].sum() >= 20}
        print(f"epoch {epoch + 1}: loss {total / len(permutation):.4f}, held-out AUC {aucs}; "
              f"{time.time() - started:.0f} s", flush=True)
    torch.save(model.state_dict(), OUT / "adduct_model.pt")

    dump = main._dataset_dir("turhantas", "casmi26-dps-dump")
    molecules = pd.read_parquet(dump / "molecules.parquet")
    report = {"held_out_auc": aucs, "splits": {}}
    for split in PANEL_SPLITS:
        window = pq.read_table(dump / "candidates.parquet", filters=[("split", "=", split), ("source", "=", "window")],
                               columns=["molecule_id", "key", "fused", "formula", "fragment", "place", "reranked",
                                        "sim0", "sim1", "pooldoc", "support"]).to_pandas()
        window["molecule_id"] = window["molecule_id"].astype(str)
        answers = dict(zip(molecules.loc[molecules["split"] == split, "molecule"].astype(str),
                           molecules.loc[molecules["split"] == split, "inchikey14"].astype(str)))
        members = window["key"].astype(str).unique()
        known = [key for key in members if key in row_of.index]
        member_rows = row_of.loc[known].to_numpy()
        sort = np.argsort(member_rows)
        probabilities = pd.DataFrame(predict(np.asarray(fingerprints[member_rows[sort]])), index=np.array(known)[sort],
                                     columns=ADDUCTS).clip(1e-4, 1 - 1e-4)
        likelihood = {}
        for molecule, answer in answers.items():
            if answer not in panel.index:
                continue
            seen = panel.loc[answer].to_numpy(np.float64)
            likelihood[molecule] = seen
        window["adduct_ll"] = np.nan
        for molecule, group in window.groupby("molecule_id"):
            seen = likelihood.get(molecule)
            if seen is None:
                continue
            present = [key for key in group["key"] if key in probabilities.index]
            p = probabilities.loc[present].to_numpy(np.float64)
            ll = (seen * np.log(p) + (1 - seen) * np.log(1 - p)).sum(axis=1)
            window.loc[group.index[group["key"].isin(present)], "adduct_ll"] = pd.Series(ll, index=present).reindex(
                group.loc[group["key"].isin(present), "key"]).to_numpy()
        isomer_rr, scores = [], {weight: [] for weight in (0.0, *WEIGHTS)}
        for molecule, group in window.groupby("molecule_id"):
            answer = answers.get(molecule)
            if answer is None:
                continue
            if (group["key"] == answer).any():
                formula = group.loc[group["key"] == answer, "formula"].iloc[0]
                isomers = group[group["formula"] == formula]
                if len(isomers) > 1:
                    values = np.where(np.isfinite(isomers["adduct_ll"].to_numpy(float)), isomers["adduct_ll"], -np.inf)
                    mine = values[(isomers["key"] == answer).to_numpy()][0]
                    isomer_rr.append(1 / (1 + (values > mine).sum() + ((values == mine).sum() - 1) / 2))
            for weight in scores:
                ranked = replay(group, {"adduct_ll": weight})[:25]
                scores[weight].append(1 / (ranked.index(answer) + 1) if answer in ranked else 0.0)
        base = np.array(scores[0.0])
        report["splits"][split] = {"molecules": len(base), "isomer_mrr_adduct": float(np.mean(isomer_rr)),
                                   "replay_mrr": float(base.mean()),
                                   **{f"delta_{weight}": float(np.mean(np.array(scores[weight]) - base))
                                      for weight in WEIGHTS},
                                   **{f"updown_{weight}": [int((np.array(scores[weight]) > base + 1e-9).sum()),
                                                           int((np.array(scores[weight]) < base - 1e-9).sum())]
                                      for weight in WEIGHTS}}
        print(split, json.dumps(report["splits"][split]), flush=True)
    (OUT / "adduct_prior.json").write_text(json.dumps(report, indent=1))
    print(f"done in {time.time() - started:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main_())
