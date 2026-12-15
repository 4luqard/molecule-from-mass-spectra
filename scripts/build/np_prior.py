#!/usr/bin/env python3
"""Learns a linear natural-product prior over FPNet's fingerprint bits, for ranking PubChem structures the pool lacks.

In mass windows centred on natural products of the pool, positives are the window's PubChem tier structures flagged
as natural products (COCONUT, LOTUS or NPAtlas members) and negatives its structures the pool lacks and that no
natural-product database flags: the structures an unmatched molecule's outside-only tier list ranks
(main.UNMATCHED_TIER_OUTSIDE). Both sides' fingerprints are the tier's own, so that no difference between how the
pool's and the tier's fingerprints were made can be learned. The 250 panel molecules (enveda-np-examples), the
harness's answers, are left out. A logistic regression over the 10,226 bits is fitted on most windows and judged on
the rest (held out by window); the weights land in OUTPUT/np_prior.npy (the bits' weights, then the bias) with
OUTPUT/np_prior.json reporting the fit.

Runs on Kaggle, from the repository's root, with main's datasets mounted (scripts/kaggle/job_on_kaggle.py).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from casmi26 import pipeline as main  # noqa: E402

SEED = 13
WINDOWS = 1600  # mass windows sampled, at the masses of natural products of the pool
PER_WINDOW = 160  # most structures of each side kept from a window
HELD = 0.1  # share of windows the fit is judged on
EPOCHS = 6
BATCH = 4096
L2 = 1e-6
HIDDEN = int(sys.argv[1]) if len(sys.argv) > 1 else 0  # units of a hidden layer (the script's argument); 0 fits
# the linear prior main reads
OUTPUT = Path("/kaggle/working/job")


def main_() -> int:
    started = time.time()
    rng = np.random.default_rng(SEED)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    masses, keys, _, _, fingerprints = main._pool()
    directory = main._pubchem_dir()
    natural_pool = np.load(directory / "pool_np.npy") > 0
    split = pd.read_parquet(main._dataset_dir(*main.FPNET_MODELS) / "split.parquet", columns=["inchikey14", "fold"])
    panel = set(split.loc[split["fold"] == "np", "inchikey14"].astype(str))
    pool_keys = main._pool_keys()
    panel_bytes = np.array([key.encode() for key in panel], dtype="S14")
    tier = main._pubchem_parts(directory)[0]
    keys = keys.astype(str)
    eligible = np.flatnonzero(natural_pool & ~np.isin(keys, list(panel)))
    print(f"{len(eligible):,} natural products of {len(keys):,} pool structures, the panel's left out", flush=True)
    centres = np.sort(rng.choice(eligible, WINDOWS, replace=False))
    windows = []
    for number, centre in enumerate(centres):
        mass = float(masses[centre])
        low, high = mass * (1 - main.PUBCHEM_PPM * 1e-6), mass * (1 + main.PUBCHEM_PPM * 1e-6)
        rows = np.arange(np.searchsorted(masses, low, side="left"), np.searchsorted(masses, high, side="right"))
        rows = rows[natural_pool[rows] & ~np.isin(keys[rows], list(panel))]
        rows = np.sort(rng.choice(rows, min(PER_WINDOW, len(rows)), replace=False))
        start = int(np.searchsorted(tier["mass"], low, side="left"))
        stop = int(np.searchsorted(tier["mass"], high, side="right"))
        if stop > start and len(rows):
            windows.append((number, rows, start, stop))

    def read(window):
        """A window's tier fingerprints, validity, InChIKey14s and natural-product flags, read in a thread"""
        _, _, start, stop = window
        return (*main._tier_fingerprints(start, stop), np.asarray(tier["ik14"][start:stop]),
                np.asarray(tier["np"][start:stop]) > 0)

    from concurrent.futures import ThreadPoolExecutor
    positives, negatives, windows_of = [], [], []
    main._tier_fingerprints(0, 0)  # the index, read once before the threads
    with ThreadPoolExecutor(8) as threads:
        for (number, rows, start, stop), (packed, valid, window_keys, natural) in zip(windows,
                                                                                     threads.map(read, windows)):
            in_pool = pool_keys[np.minimum(np.searchsorted(pool_keys, window_keys), len(pool_keys) - 1)] == window_keys
            outside = np.flatnonzero(valid & ~in_pool & ~natural)
            flagged = np.flatnonzero(valid & natural & ~np.isin(window_keys, panel_bytes))
            if not len(outside) or not len(flagged):
                continue
            outside = rng.choice(outside, min(PER_WINDOW, len(outside)), replace=False)
            flagged = rng.choice(flagged, min(PER_WINDOW, len(flagged)), replace=False)
            positives.append(packed[flagged])
            negatives.append(packed[outside])
            windows_of.append(number)
            if number % 200 == 0:
                print(f"[{time.time() - started:6.0f} s] window {number:,}: {len(flagged)} natural, {len(outside)} "
                      f"outside of {stop - start:,} tier rows", flush=True)
    width = min(positives[0].shape[1], negatives[0].shape[1])
    bits = main.SPEC2MOL_BITS
    packed_x = np.concatenate([block[:, :width] for pair in zip(positives, negatives) for block in pair])
    labels = np.concatenate([np.full(len(block), float(side == 0), np.float32)
                             for pair in zip(positives, negatives) for side, block in enumerate(pair)])
    window = np.concatenate([np.full(len(block), number) for number, pair in zip(windows_of, zip(positives, negatives))
                             for block in pair])
    held_windows = rng.choice(np.unique(window), int(HELD * len(np.unique(window))), replace=False)
    held = np.isin(window, held_windows)
    print(f"{int(labels.sum()):,} natural and {int((1 - labels).sum()):,} outside structures from "
          f"{len(np.unique(window)):,} windows; {int(held.sum()):,} held out", flush=True)

    import torch
    torch.manual_seed(SEED)
    weights = torch.zeros(bits, requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    parameters = [weights, bias]
    if HIDDEN:
        layer = torch.nn.Sequential(torch.nn.Linear(bits, HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, 1))
        parameters = list(layer.parameters())
    optimizer = torch.optim.Adam(parameters, lr=0.01 if not HIDDEN else 0.001)

    def logit(x):
        return layer(x).squeeze(1) if HIDDEN else x @ weights + bias
    fit_rows = np.flatnonzero(~held)

    def dense(rows):
        return torch.from_numpy(np.unpackbits(packed_x[rows], axis=1)[:, :bits].astype(np.float32))

    for epoch in range(EPOCHS):
        order = rng.permutation(fit_rows)
        total = 0.0
        for first in range(0, len(order), BATCH):
            rows = order[first:first + BATCH]
            x, y = dense(rows), torch.from_numpy(labels[rows])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit(x), y) \
                + L2 * sum((parameter ** 2).sum() for parameter in parameters)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(rows)
        print(f"[{time.time() - started:6.0f} s] epoch {epoch + 1}: loss {total / len(order):.4f}", flush=True)

    def scores(rows):
        with torch.no_grad():
            return np.concatenate([logit(dense(rows[first:first + BATCH])).numpy()
                                   for first in range(0, len(rows), BATCH)])

    def auc(score, label):
        order = np.argsort(score)
        ranks = np.empty(len(score))
        ranks[order] = np.arange(1, len(score) + 1)
        positive = label > 0.5
        return float((ranks[positive].sum() - positive.sum() * (positive.sum() + 1) / 2)
                     / (positive.sum() * (~positive).sum()))

    held_rows = np.flatnonzero(held)
    report = {"windows": int(len(np.unique(window))), "natural": int(labels.sum()), "outside": int((1 - labels).sum()),
              "fit_auc": auc(scores(fit_rows[:200000]), labels[fit_rows[:200000]]),
              "held_auc": auc(scores(held_rows), labels[held_rows])}
    within = []  # per held window: the share of its outside structures a natural one outscores
    held_scores = scores(held_rows)
    for number in np.unique(window[held_rows]):
        mine = window[held_rows] == number
        positive, negative = held_scores[mine & (labels[held_rows] > 0.5)], held_scores[mine & (labels[held_rows] < 0.5)]
        if len(positive) and len(negative):
            within.append(float((positive[:, None] > negative[None, :]).mean()))
    report["held_within_window_auc"] = float(np.mean(within))
    report["seconds"] = round(time.time() - started)
    if HIDDEN:
        torch.save(layer.state_dict(), OUTPUT / "np_prior_mlp.pt")
    else:
        learned = np.concatenate([weights.detach().numpy(), bias.detach().numpy()]).astype(np.float32)
        np.save(OUTPUT / "np_prior.npy", learned)
    (OUTPUT / "np_prior.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main_())
