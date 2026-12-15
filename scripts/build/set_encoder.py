"""Set encoder proof of concept (docs/set-encoder.md, registered 3 Dec 10:30 UTC): does learning how a molecule's
spectra combine beat averaging per-spectrum predictions, everything else equal?

M1 average (late fusion), M2 set encoder (attention over the molecule's spectra), M0 single (trained spectrum by
spectrum, averaged at test): one spectrum encoder, the same data, steps, seed and batches. Readout: the answer's MRR
among its formula's pool structures by cosine of predicted fingerprint probabilities; paired bootstrap over molecules.

Usage (Kaggle, GPU): python3 scripts/kaggle/job_on_kaggle.py --gpu --kernel turhantas/casmi26-job-setenc
    --only scripts/build/set_encoder.py --only 'casmi26/verification_sets/*.txt' scripts/build/set_encoder.py [--smoke]
Writes job/set_encoder.json.

Modes: the default is the proof of concept above (folds 0-3 against fold 4); --final trains the set encoder and its
averaging control on every training molecule outside the evaluation sets (setenc_set.pt, setenc_average.pt,
setenc_config.json); --rank fine-tunes one of them with the ranking objective on scripts/build/rank_lists.py's lists
(rank_<kind>.pt, a dict of the encoder's and the candidate head's state dicts). The published weights are
turhantas/casmi26-set-encoder-models on Kaggle.
"""
import glob
import json
import math
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SMOKE = "--smoke" in sys.argv
OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/setenc")
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
SEED = 7
def _arg(name, default, cast=str):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


TRAIN_MOLECULES, TEST_MOLECULES = (2_000, 300) if SMOKE else (_arg("--train-molecules", 80_000, int), 10_000)
EPOCHS = 1 if SMOKE else _arg("--epochs", 6, int)
KINDS = _arg("--kinds", "average,set,matched,single").split(",")  # the CPU route trains one a session
TAG = _arg("--tag", "")
BUDGET_HOURS = _arg("--budget-hours", 0.0, float)  # training stops (weights kept) once the session has run this long
PEAKS, TRAIN_VIEWS, TEST_VIEWS = 48, 8, 16
BITS = 2048
DECOYS = 255
BATCH = 64
WIDTH, HEADS, LAYERS, SET_LAYERS = 192, 6, 3, 2
REPORT: dict = {"smoke": SMOKE, "settings": {"train_molecules": TRAIN_MOLECULES, "test_molecules": TEST_MOLECULES,
                                              "epochs": EPOCHS, "peaks": PEAKS, "train_views": TRAIN_VIEWS,
                                              "test_views": TEST_VIEWS, "bits": BITS, "decoys": DECOYS,
                                              "width": WIDTH, "layers": LAYERS, "set_layers": SET_LAYERS}}
JUDGE_FILES = ("dev.txt", "devce.txt", "fresh.txt", "freshrec.txt", "match.txt", "seen.txt", "seenlow.txt", "rowtrain.txt")
INSTRUMENTS = ("timstof", "orbitrap", "qtof", "trap", "other")


def stamp(message: str) -> None:
    print(f"[{time.time() - T0:8.1f} s] {message}", flush=True)


def save() -> None:
    (OUT / f"set_encoder{('_' + TAG) if TAG else ''}.json").write_text(json.dumps(REPORT, indent=1, default=str))


def find(name: str, prefer: str = "") -> Path:
    hits = sorted(Path("/kaggle/input").glob(f"**/{name}"), key=lambda p: (prefer not in str(p), len(str(p))))
    if not hits:
        raise SystemExit(f"{name} is not mounted")
    return hits[0]


def ensure_rdkit():
    try:
        import rdkit  # noqa: F401
    except ImportError:
        wheels = sorted(glob.glob("/kaggle/input/**/rdkit*.whl", recursive=True))
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *(wheels[:1] or ["rdkit"])], check=False)


def hashed(keys, salt: str) -> list:
    return sorted(keys, key=lambda k: zlib.crc32(f"{salt}:{k}".encode()))


# ------------------------------------------------------------------------------------------------ molecules
def molecules():
    structures = pd.read_parquet(find("structures.parquet", "identity"),
                                 columns=["inchikey14", "alias", "smiles", "formula", "identity_group", "fold_identity"])
    structures = structures[~structures["alias"]].drop_duplicates("inchikey14")
    group_of = dict(zip(structures["inchikey14"], structures["identity_group"]))
    split = pd.read_parquet(find("split.parquet", "fold-safe"), columns=["inchikey14", "fold"])
    panel = set(split.loc[split["fold"] == "np", "inchikey14"].astype(str))
    judged = set(panel)
    for name in JUDGE_FILES:
        path = Path("casmi26/verification_sets") / name
        if path.is_file():
            judged |= {line.split()[0] for line in path.read_text().splitlines() if line.strip()}
    judge_groups = {group_of[k] for k in judged if k in group_of}
    clean = structures[~structures["identity_group"].isin(judge_groups)]
    train = hashed(clean.loc[clean["fold_identity"].isin([0, 1, 2, 3]), "inchikey14"], "train")[:TRAIN_MOLECULES]
    test = hashed(clean.loc[clean["fold_identity"] == 4, "inchikey14"], "test")[:TEST_MOLECULES]
    REPORT["molecules"] = {"structures": len(structures), "judged_keys": len(judged), "judge_groups": len(judge_groups),
                           "train_candidates": int(clean["fold_identity"].isin([0, 1, 2, 3]).sum()),
                           "train": len(train), "test": len(test), "panel": len(panel)}
    info = structures.set_index("inchikey14")[["smiles", "formula"]]
    return train, test, sorted(panel), info


# ------------------------------------------------------------------------------------------------ spectra
def instrument_class(text) -> int:
    t = str(text).lower()
    if "tims" in t:
        return 0
    if "orbitrap" in t or "qft" in t or "itft" in t or "q exactive" in t or "hybrid ft" in t or "fusion" in t:
        return 1
    if "tof" in t:
        return 2
    if "trap" in t or "qit" in t or t.endswith("-it"):
        return 3
    return 4


def load_spectra(keys: set):
    """The selected molecules' spectra as compact arrays: top PEAKS peaks (m/z, sqrt relative intensity), precursor,
    adduct, polarity, mean collision energy (NaN if none), merged flag, instrument class, library"""
    parquet = pq.ParquetFile(find("train.parquet", "molecule"))
    columns = ["inchikey14", "ingest_lib", "adduct", "ionization_mode", "instrument_type", "precursor_mz",
               "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
    rows = {c: [] for c in ("key", "lib", "adduct", "positive", "precursor", "energy", "merged", "instrument")}
    mzs, ints = [], []
    for group in range(parquet.num_row_groups):
        key_column = parquet.read_row_group(group, columns=["inchikey14"]).column(0).to_numpy(zero_copy_only=False)
        wanted = np.flatnonzero(np.isin(key_column, list(keys)))
        if not len(wanted):
            continue
        table = parquet.read_row_group(group, columns=columns).take(wanted).to_pandas()
        for r in table.itertuples(index=False):
            mz = np.asarray(r.ms2_mzs, np.float32)
            it = np.asarray(r.ms2_normalized_intensities, np.float32)
            if not len(mz) or not np.isfinite(r.precursor_mz):
                continue
            order = np.argsort(-it)[:PEAKS]
            m, i = np.zeros(PEAKS, np.float32), np.zeros(PEAKS, np.float32)
            m[:len(order)], i[:len(order)] = mz[order], np.sqrt(np.clip(it[order] / max(it.max(), 1e-9), 0, 1))
            energy = r.collision_energy_ev
            values = [float(v) for v in energy] if energy is not None and len(energy) else []
            rows["key"].append(r.inchikey14)
            rows["lib"].append(r.ingest_lib)
            rows["adduct"].append(r.adduct)
            rows["positive"].append(1 if str(r.ionization_mode).startswith("pos") else 0)
            rows["precursor"].append(float(r.precursor_mz))
            rows["energy"].append(float(np.mean(values)) if values else np.nan)
            rows["merged"].append(1 if len(values) > 1 else 0)
            rows["instrument"].append(instrument_class(r.instrument_type))
            mzs.append(m)
            ints.append(i)
        stamp(f"row group {group}: {len(rows['key']):,} spectra kept")
    frame = pd.DataFrame(rows)
    return frame, np.stack(mzs), np.stack(ints)


def load_spectra_fast(keys: set, groups=None):
    """load_spectra without the per-row Python: each row group's selected rows, their 48 strongest peaks by a sort on
    (row, -intensity) over the flat peak arrays, collision-energy means by list lengths (the full run's loader held
    the GPU 73 minutes)"""
    import pyarrow as pa
    import pyarrow.compute as pc
    parquet = pq.ParquetFile(find("train.parquet", "molecule"))
    columns = ["inchikey14", "ingest_lib", "adduct", "ionization_mode", "instrument_type", "precursor_mz",
               "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
    wanted = pa.array(sorted(keys))
    frames, all_m, all_i, classes = [], [], [], {}
    for group in (groups if groups is not None else range(parquet.num_row_groups)):
        table = parquet.read_row_group(group, columns=columns)
        table = table.filter(pc.is_in(table.column("inchikey14"), value_set=wanted))
        n = table.num_rows
        if not n:
            continue
        mzs = table.column("ms2_mzs").combine_chunks()
        ints = table.column("ms2_normalized_intensities").combine_chunks()
        lengths = pc.list_value_length(mzs).fill_null(0).to_numpy().astype(np.int64)
        values_m = mzs.flatten().to_numpy(zero_copy_only=False).astype(np.float32)
        values_i = ints.flatten().to_numpy(zero_copy_only=False).astype(np.float32)
        starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        row_of = np.repeat(np.arange(n), lengths)
        order = np.lexsort((-values_i, row_of))
        rank = np.arange(len(order)) - starts[row_of[order]]
        top = rank < PEAKS
        keep, slot = order[top], rank[top]
        m = np.zeros((n, PEAKS), np.float32)
        i = np.zeros((n, PEAKS), np.float32)
        m[row_of[keep], slot] = values_m[keep]
        i[row_of[keep], slot] = values_i[keep]
        i = np.sqrt(np.clip(i / np.maximum(i[:, :1], 1e-9), 0, 1)) * (m > 0)
        energies = table.column("collision_energy_ev").combine_chunks()
        counts = pc.list_value_length(energies).fill_null(0).to_numpy().astype(np.int64)
        values_e = energies.flatten().to_numpy(zero_copy_only=False).astype(np.float64)
        sums = np.bincount(np.repeat(np.arange(n), counts), weights=values_e, minlength=n) if len(values_e) else np.zeros(n)
        precursor = table.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64)
        instruments = table.column("instrument_type").to_pylist()
        for value in set(instruments):
            classes.setdefault(value, instrument_class(value))
        frame = pd.DataFrame({
            "key": table.column("inchikey14").to_pylist(), "lib": table.column("ingest_lib").to_pylist(),
            "adduct": table.column("adduct").to_pylist(),
            "positive": [1 if str(v).startswith("pos") else 0 for v in table.column("ionization_mode").to_pylist()],
            "precursor": precursor, "energy": np.where(counts > 0, sums / np.maximum(counts, 1), np.nan),
            "merged": (counts > 1).astype(int), "instrument": [classes[v] for v in instruments]})
        valid = (lengths > 0) & np.isfinite(precursor)
        frames.append(frame[valid])
        all_m.append(m[valid])
        all_i.append(i[valid])
        stamp(f"row group {group}: {sum(len(f) for f in frames):,} spectra kept")
    return pd.concat(frames, ignore_index=True), np.concatenate(all_m), np.concatenate(all_i)


def fingerprints(smiles: list) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=BITS)
    out = np.zeros((len(smiles), BITS), np.uint8)
    for n, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is not None:
            out[n] = generator.GetFingerprintAsNumPy(mol)
    return out


# ------------------------------------------------------------------------------------------------ the models
def build_models(n_adducts: int):
    import torch
    import torch.nn as nn

    class Fourier(nn.Module):
        def __init__(self, n, lo, hi):
            super().__init__()
            self.register_buffer("freq", 2 * math.pi / torch.logspace(math.log10(lo), math.log10(hi), n))

        def forward(self, x):
            angle = x.unsqueeze(-1) * self.freq
            return torch.cat([angle.sin(), angle.cos()], -1)

    def transformer(layers):
        layer = nn.TransformerEncoderLayer(WIDTH, HEADS, 2 * WIDTH, 0.1, batch_first=True, norm_first=True)
        return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    class SpectrumEncoder(nn.Module):
        """A spectrum's peaks (m/z, the m/z lost from the precursor, intensity) and its condition token through
        LAYERS transformer layers; the condition token's output is the spectrum's embedding"""
        def __init__(self):
            super().__init__()
            self.mz, self.loss = Fourier(32, 1e-2, 1e4), Fourier(32, 1e-2, 1e4)
            self.pre, self.ce = Fourier(16, 1e-1, 1e4), Fourier(8, 1.0, 300.0)
            self.peak = nn.Sequential(nn.Linear(130, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
            self.cond = nn.Sequential(nn.Linear(50, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
            self.adduct = nn.Embedding(n_adducts + 1, WIDTH)
            self.instrument = nn.Embedding(len(INSTRUMENTS), WIDTH)
            self.polarity = nn.Embedding(2, WIDTH)
            self.body = transformer(LAYERS)
            self.norm = nn.LayerNorm(WIDTH)

        def forward(self, mz, it, pre, ce, ce_missing, merged, positive, instrument, adduct):
            pad = mz <= 0
            peaks = self.peak(torch.cat([self.mz(mz), self.loss(pre.unsqueeze(-1) - mz), it.unsqueeze(-1),
                                         torch.log(it.clamp_min(1e-4)).unsqueeze(-1)], -1))
            cond = self.cond(torch.cat([self.pre(pre), self.ce(ce), ce_missing.unsqueeze(-1), merged.unsqueeze(-1)], -1))
            cond = cond + self.adduct(adduct) + self.instrument(instrument) + self.polarity(positive)
            tokens = torch.cat([cond.unsqueeze(1), peaks], 1)
            out = self.body(tokens, src_key_padding_mask=torch.cat([torch.zeros_like(pad[:, :1]), pad], 1))
            return self.norm(out[:, 0])

    class Model(nn.Module):
        def __init__(self, kind):
            super().__init__()
            self.kind = kind
            self.encoder = SpectrumEncoder()
            self.head = nn.Sequential(nn.Linear(WIDTH, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, BITS))
            if kind in ("set", "matched"):
                self.mol = nn.Parameter(torch.zeros(1, 1, WIDTH))
                self.set_body = transformer(SET_LAYERS)
                self.set_norm = nn.LayerNorm(WIDTH)

        def forward(self, b):
            n, v, p = b["mz"].shape
            flat = {k: b[k].reshape(n * v, *b[k].shape[2:]) for k in SPECTRUM_KEYS}
            z = self.encoder(**flat).reshape(n, v, WIDTH)
            if self.kind == "set":
                tokens = torch.cat([self.mol.expand(n, 1, WIDTH), z], 1)
                pad = torch.cat([torch.zeros_like(b["view_pad"][:, :1]), b["view_pad"]], 1)
                return self.head(self.set_norm(self.set_body(tokens, src_key_padding_mask=pad)[:, 0])), None
            if self.kind == "matched":  # the same layers, each spectrum alone: no attention across spectra
                alone = torch.cat([self.mol.expand(n * v, 1, WIDTH), z.reshape(n * v, 1, WIDTH)], 1)
                z = self.set_norm(self.set_body(alone)[:, 0]).reshape(n, v, WIDTH)
            per_view = self.head(z)
            keep = (~b["view_pad"]).unsqueeze(-1).float()
            return (per_view * keep).sum(1) / keep.sum(1).clamp_min(1.0), per_view

    return Model


SPECTRUM_KEYS = ("mz", "it", "pre", "ce", "ce_missing", "merged", "positive", "instrument", "adduct")


class Batcher:
    """Molecules to padded tensors: up to `views` spectra each (a seeded random subset while training, a fixed
    hash order at test), PEAKS peaks per spectrum"""
    def __init__(self, frame, mzs, ints, adduct_ids, fps, device):
        self.frame, self.mzs, self.ints, self.fps, self.device = frame, mzs, ints, fps, device
        self.adduct = frame["adduct"].map(adduct_ids).fillna(0).astype(np.int64).to_numpy()
        self.pre = frame["precursor"].to_numpy(np.float32)
        energy = frame["energy"].to_numpy(np.float32)
        self.ce_missing = (~np.isfinite(energy)).astype(np.float32)
        self.ce = np.nan_to_num(energy, nan=0.0).astype(np.float32)
        self.merged = frame["merged"].to_numpy(np.float32)
        self.positive = frame["positive"].to_numpy(np.int64)
        self.instrument = frame["instrument"].to_numpy(np.int64)

    def batch(self, molecules: list, views_of: list, views: int):
        import torch
        n = len(molecules)
        idx = np.full((n, views), -1, np.int64)
        for r, chosen in enumerate(views_of):
            idx[r, :len(chosen)] = chosen[:views]
        pad = idx < 0
        safe = np.where(pad, 0, idx)

        def take(array, dtype):
            out = array[safe].astype(dtype)
            out[pad] = 0
            return torch.from_numpy(out).to(self.device, non_blocking=True)
        b = {"mz": take(self.mzs, np.float32), "it": take(self.ints, np.float32), "pre": take(self.pre, np.float32),
             "ce": take(self.ce, np.float32), "ce_missing": take(self.ce_missing, np.float32),
             "merged": take(self.merged, np.float32), "positive": take(self.positive, np.int64),
             "instrument": take(self.instrument, np.int64), "adduct": take(self.adduct, np.int64)}
        b["mz"][torch.from_numpy(pad).to(self.device)] = 0.0
        b["view_pad"] = torch.from_numpy(pad).to(self.device)
        b["target"] = torch.from_numpy(self.fps[np.asarray(molecules)].astype(np.float32)).to(self.device)
        return b


def train_model(kind: str, Model, batcher: Batcher, train_ids: list, spectra_of: dict, device,
                checkpoint: Path | None = None) -> object:
    import torch
    torch.manual_seed(SEED)
    model = Model({"average": "average", "set": "set", "single": "average", "matched": "matched"}[kind]).to(device)
    steps = EPOCHS * math.ceil(len(train_ids) / BATCH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    warm = min(500, steps // 10 + 1)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")
    rng = np.random.default_rng(SEED)  # the same order and view subsets for every model
    model.train()
    step, started, losses, stopped, epochs_done = 0, time.time(), [], False, 0
    for epoch in range(EPOCHS):
        order = rng.permutation(len(train_ids))
        for start in range(0, len(order), BATCH):
            if BUDGET_HOURS and time.time() - T0 > BUDGET_HOURS * 3600:
                stopped = True
                break
            chosen = [train_ids[i] for i in order[start:start + BATCH]]
            views_of = [rng.permutation(spectra_of[m])[:TRAIN_VIEWS] for m in chosen]
            b = batcher.batch(chosen, views_of, TRAIN_VIEWS)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                mean, per_view = model(b)
                if kind == "single":
                    target = b["target"].unsqueeze(1).expand_as(per_view)
                    keep = (~b["view_pad"]).unsqueeze(-1).float()
                    loss = (loss_fn(per_view.float(), target) * keep).sum() / (keep.sum() * BITS)
                else:
                    loss = loss_fn(mean.float(), b["target"]).mean()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            losses.append(float(loss))
            step += 1
        if stopped:
            stamp(f"{kind}: stopped by the {BUDGET_HOURS} h budget at step {step} of {steps}, in epoch {epoch + 1}")
            break
        epochs_done = epoch + 1
        stamp(f"{kind}: epoch {epoch + 1}/{EPOCHS}, loss {np.mean(losses[-200:]):.4f}, {time.time() - started:.0f} s")
        if checkpoint is not None:  # each finished epoch's weights kept, should the session end early
            torch.save(model.state_dict(), checkpoint)
    REPORT.setdefault("training", {})[kind] = {"steps": step, "planned_steps": steps, "epochs_done": epochs_done,
                                               "stopped_by_budget": stopped,
                                               "seconds": round(time.time() - started, 1),
                                               "final_loss": round(float(np.mean(losses[-200:])), 5)}
    return model


def predict(model, batcher: Batcher, molecules: list, views_of: list, device) -> np.ndarray:
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(molecules), BATCH):
            b = batcher.batch(molecules[start:start + BATCH], views_of[start:start + BATCH], TEST_VIEWS)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                mean, _ = model(b)
            out.append(torch.sigmoid(mean.float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, BITS), np.float32)


# ------------------------------------------------------------------------------------------------ the readout
def bootstrap(values: np.ndarray, rng, n: int = 2000) -> list:
    if not len(values):
        return [None, None]
    means = [float(np.mean(values[rng.integers(0, len(values), len(values))])) for _ in range(n)]
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def reciprocal_ranks(probs: np.ndarray, keys: list, decoys: dict, fp_of) -> np.ndarray:
    out = np.zeros(len(keys))
    for n, (p, key) in enumerate(zip(probs, keys)):
        candidates = np.vstack([fp_of(key)] + [fp_of(d) for d in decoys.get(key, [])]).astype(np.float32)
        scores = candidates @ p / (np.linalg.norm(candidates, axis=1) * np.linalg.norm(p) + 1e-9)
        out[n] = 1.0 / (1 + int((scores[1:] > scores[0]).sum()))
    return out


def tanimoto(probs: np.ndarray, truth: np.ndarray) -> np.ndarray:
    predicted = probs > 0.5
    both = (predicted & (truth > 0)).sum(1)
    either = (predicted | (truth > 0)).sum(1)
    return np.where(either > 0, both / np.maximum(either, 1), 0.0)


def main() -> int:
    ensure_rdkit()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    REPORT["device"] = device
    rng = np.random.default_rng(SEED)
    train_keys, test_keys, panel_keys, info = molecules()
    stamp(f"molecules: {json.dumps(REPORT['molecules'])}")
    frame, mzs, ints = load_spectra(set(train_keys) | set(test_keys) | set(panel_keys))
    keys = sorted(set(frame["key"]))
    mol = {k: n for n, k in enumerate(keys)}
    frame["mol"] = frame["key"].map(mol)
    spectra_of = {int(m): np.asarray(rows, np.int64) for m, rows in frame.groupby("mol").indices.items()}
    smiles = [info["smiles"].get(k) if k in info.index else None for k in keys]
    fps = fingerprints(smiles)
    REPORT["spectra"] = {"loaded": int(len(frame)), "molecules_with_spectra": len(keys),
                         "by_library": frame["lib"].value_counts().to_dict(),
                         "fingerprints_empty": int((fps.sum(1) == 0).sum())}
    stamp(f"spectra: {json.dumps(REPORT['spectra'])}")
    train_ids = [mol[k] for k in train_keys if k in mol and fps[mol[k]].any()]
    train_rows = np.concatenate([spectra_of[m] for m in train_ids])
    adducts = frame["adduct"].iloc[train_rows].value_counts().head(30).index.tolist()
    adduct_ids = {a: n + 1 for n, a in enumerate(adducts)}
    batcher = Batcher(frame, mzs, ints, adduct_ids, fps, device)
    Model = build_models(len(adducts))

    # the runs read: fold 4 on all its spectra; its timsTOF molecules on their timsTOF spectra; the panel on its own
    def fixed(rows):
        return sorted(rows, key=lambda r: zlib.crc32(str(int(r)).encode()))[:TEST_VIEWS]
    libraries = frame["lib"].to_numpy()
    runs = {}
    test_ids = [mol[k] for k in test_keys if k in mol and fps[mol[k]].any()]
    runs["fold4_all_spectra"] = (test_ids, [fixed(spectra_of[m]) for m in test_ids])
    tims = [m for m in test_ids if (libraries[spectra_of[m]] == "enveda-180").any()]
    runs["fold4_timstof_spectra"] = (tims, [fixed(spectra_of[m][libraries[spectra_of[m]] == "enveda-180"]) for m in tims])
    panel_ids = [mol[k] for k in panel_keys if k in mol and fps[mol[k]].any()
                 and (libraries[spectra_of[mol[k]]] == "enveda-np-examples").any()]
    runs["panel_np_examples_spectra"] = (panel_ids, [fixed(spectra_of[m][libraries[spectra_of[m]] == "enveda-np-examples"])
                                                     for m in panel_ids])
    # decoys: the answer's formula's structures in the candidate pool, by hash
    pool = pd.read_parquet(find("pool_meta.parquet", "v2-pool"), columns=["key", "smiles", "formula"]).drop_duplicates("key")
    by_formula = pool.groupby("formula")["key"].apply(list).to_dict()
    needed = {keys[m] for ids, _ in runs.values() for m in ids}
    decoys = {k: [d for d in sorted(by_formula.get(info["formula"].get(k), []),
                                    key=lambda d: zlib.crc32(f"decoy:{k}:{d}".encode())) if d != k][:DECOYS]
              for k in needed}
    decoy_keys = sorted({d for ds in decoys.values() for d in ds})
    smiles_of = dict(zip(pool["key"], pool["smiles"]))
    decoy_fps = fingerprints([smiles_of.get(d) for d in decoy_keys])
    decoy_row = {d: n for n, d in enumerate(decoy_keys)}

    def fp_of(key):
        return fps[mol[key]] if key in mol else decoy_fps[decoy_row[key]]
    REPORT["candidates"] = {"molecules": len(decoys), "decoys_median": float(np.median([len(v) for v in decoys.values()])),
                            "decoy_structures": len(decoy_keys)}
    stamp(f"candidates: {json.dumps(REPORT['candidates'])}")
    save()

    per_molecule = {name: pd.DataFrame({"key": [keys[m] for m in ids], "views": [len(v) for v in views],
                                        "conditions": [len({(frame['adduct'].iat[r], frame['positive'].iat[r]) for r in v})
                                                       for v in views]})
                    for name, (ids, views) in runs.items()}
    kinds = []
    for kind in KINDS:
        try:
            model = train_model(kind, Model, batcher, train_ids, spectra_of, device)
        except Exception as error:  # one model failing must not cost the others' readout
            REPORT.setdefault("failed", {})[kind] = repr(error)
            stamp(f"{kind}: FAILED {error!r}")
            continue
        kinds.append(kind)
        for name, (ids, views) in runs.items():
            probs = predict(model, batcher, ids, views, device)
            truth = fps[np.asarray(ids)] if ids else np.zeros((0, BITS))
            per_molecule[name][f"rr_{kind}"] = reciprocal_ranks(probs, [keys[m] for m in ids], decoys, fp_of)
            per_molecule[name][f"tanimoto_{kind}"] = tanimoto(probs, truth)
            stamp(f"{kind} on {name}: MRR {per_molecule[name][f'rr_{kind}'].mean():.4f}, "
                  f"Tanimoto {per_molecule[name][f'tanimoto_{kind}'].mean():.4f} ({len(ids)} molecules)")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        save()

    results = {}
    for name, table in per_molecule.items():
        table.to_parquet(OUT / f"per_molecule_{name}{('_' + TAG) if TAG else ''}.parquet", index=False)
        subsets = {"all": np.ones(len(table), bool), "one_spectrum": (table["views"] == 1).to_numpy(),
                   "two_or_more_spectra": (table["views"] >= 2).to_numpy(),
                   "two_or_more_conditions": (table["conditions"] >= 2).to_numpy()}
        results[name] = {}
        for subset, mask in subsets.items():
            part = table[mask]
            if not len(part):
                continue
            entry = {"molecules": int(len(part)),
                     "mrr": {k: round(float(part[f"rr_{k}"].mean()), 4) for k in kinds},
                     "top1": {k: round(float((part[f"rr_{k}"] == 1).mean()), 4) for k in kinds},
                     "tanimoto": {k: round(float(part[f"tanimoto_{k}"].mean()), 4) for k in kinds}}
            for a, b in (("set", "average"), ("set", "matched"), ("set", "single"), ("matched", "average"),
                         ("average", "single")):
                if a not in kinds or b not in kinds:
                    continue
                d = (part[f"rr_{a}"] - part[f"rr_{b}"]).to_numpy()
                entry[f"{a}_minus_{b}"] = {"mrr": round(float(d.mean()), 4), "ci": bootstrap(d, rng),
                                           "up": int((d > 1e-9).sum()), "down": int((d < -1e-9).sum())}
            results[name][subset] = entry
    REPORT["results"] = results
    primary = results.get("fold4_all_spectra", {}).get("two_or_more_spectra", {}).get("set_minus_average")
    REPORT["verdict"] = {"primary": primary, "verified": bool(primary and primary["mrr"] >= 0.01 and primary["ci"][0] is not None
                                                              and primary["ci"][0] > 0)}
    stamp(f"verdict: {json.dumps(REPORT['verdict'])}")
    REPORT["seconds"] = round(time.time() - T0, 1)
    save()
    return 0


def main_final() -> int:
    """The full-scale models for the pipeline test (docs/set-encoder.md, 4 Dec): every structure outside the judges'
    identity groups, all five folds, every spectrum; weights and the input vocabulary saved for inference"""
    ensure_rdkit()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    REPORT["device"], REPORT["mode"] = device, "final"
    structures = pd.read_parquet(find("structures.parquet", "identity"),
                                 columns=["inchikey14", "alias", "smiles", "identity_group"])
    structures = structures[~structures["alias"]].drop_duplicates("inchikey14")
    group_of = dict(zip(structures["inchikey14"], structures["identity_group"]))
    split = pd.read_parquet(find("split.parquet", "fold-safe"), columns=["inchikey14", "fold"])
    judged = set(split.loc[split["fold"] == "np", "inchikey14"].astype(str))
    for name in JUDGE_FILES:
        path = Path("casmi26/verification_sets") / name
        if path.is_file():
            judged |= {line.split()[0] for line in path.read_text().splitlines() if line.strip()}
    judge_groups = {group_of[k] for k in judged if k in group_of}
    clean = structures[~structures["identity_group"].isin(judge_groups)]
    train_keys = hashed(clean["inchikey14"], "train")[:2_000 if SMOKE else None]
    REPORT["molecules"] = {"structures": len(structures), "judge_groups": len(judge_groups), "train": len(train_keys)}
    stamp(f"molecules: {json.dumps(REPORT['molecules'])}")
    frame, mzs, ints = load_spectra_fast(set(train_keys))
    keys = sorted(set(frame["key"]))
    mol = {k: n for n, k in enumerate(keys)}
    frame["mol"] = frame["key"].map(mol)
    spectra_of = {int(m): np.asarray(rows, np.int64) for m, rows in frame.groupby("mol").indices.items()}
    smiles = structures.set_index("inchikey14")["smiles"]
    fps = fingerprints([smiles.get(k) for k in keys])
    train_ids = [m for m in range(len(keys)) if fps[m].any()]
    adducts = frame["adduct"].value_counts().head(30).index.tolist()
    adduct_ids = {a: n + 1 for n, a in enumerate(adducts)}
    REPORT["spectra"] = {"loaded": int(len(frame)), "molecules": len(keys), "trained_on": len(train_ids),
                         "by_library": frame["lib"].value_counts().to_dict()}
    stamp(f"spectra: {json.dumps(REPORT['spectra'])}")
    config = {"adducts": adducts, "instruments": INSTRUMENTS, "peaks": PEAKS, "bits": BITS, "width": WIDTH,
              "heads": HEADS, "layers": LAYERS, "set_layers": SET_LAYERS, "test_views": TEST_VIEWS,
              "train_molecules": len(train_ids), "epochs": EPOCHS, "judge_groups_left_out": len(judge_groups)}
    (OUT / "setenc_config.json").write_text(json.dumps(config, indent=1))
    batcher = Batcher(frame, mzs, ints, adduct_ids, fps, device)
    Model = build_models(len(adducts))
    for kind in KINDS:
        model = train_model(kind, Model, batcher, train_ids, spectra_of, device, checkpoint=OUT / f"setenc_{kind}.pt")
        torch.save(model.state_dict(), OUT / f"setenc_{kind}.pt")
        stamp(f"saved setenc_{kind}.pt")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        save()
    REPORT["seconds"] = round(time.time() - T0, 1)
    save()
    return 0


# ------------------------------------------------------------------------------------------------ the ranking objective
# docs/set-encoder.md, "a ranking objective on the dumps" (5 Dec): the warm-started encoders learn to rank each training
# molecule's answer above its own pipeline window's same-formula isomers (the gen dumps' lists, scripts/build/rank_lists.py)
RANK_NEGATIVES = 32  # negatives sampled a list a step
RANK_DIM = 256
CAND_BITS = 2 * BITS  # a candidate: Morgan r2 bits, then hashed atom-pair bits
HOLD_SHARE = 20  # one identity group in 20 held out for the gate
FROM_RANK = "--from-rank" in sys.argv  # continue the ranking objective's own model (rank_<kind>.pt), not the warm start
NP_REPEAT = _arg("--np-repeat", 0, int)  # an epoch: every gen1 natural product this many times, as many others drawn
LR_SCALE = _arg("--lr-scale", 1.0, float)
CLASS_LOSS = "--class-loss" in sys.argv  # the listwise loss over isomer classes (level G: scaffold, groups, sugar kinds)
COMPARE_RANK = "--compare-rank" in sys.argv  # load rank_<kind>.pt frozen, as the held-out read's comparison
SUFFIX = "_np" if NP_REPEAT else "_cls" if CLASS_LOSS else ""


def class_codes(smiles: list) -> np.ndarray:
    """Each SMILES's level-G isomer class (window_keys.keys_of, the judges' own keys), as codes; one's own if none"""
    from multiprocessing import Pool
    import window_keys as wk
    with Pool(4) as pool:
        rows = pool.map(wk.keys_of, smiles, chunksize=500)
    keys = [g if g is not None else f"own:{text}" for text, _, g in rows]
    return pd.factorize(pd.Series(keys))[0].astype(np.int64)


def _candidate_worker(chunk: list) -> tuple:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=BITS)  # as fingerprints() makes the target
    pairs = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=BITS)
    out = np.zeros((len(chunk), CAND_BITS // 8), np.uint8)
    ok = np.zeros(len(chunk), bool)
    for n, text in enumerate(chunk):
        mol = Chem.MolFromSmiles(text) if isinstance(text, str) else None
        if mol is None:
            continue
        bits = np.concatenate([morgan.GetFingerprintAsNumPy(mol), pairs.GetFingerprintAsNumPy(mol)]).astype(np.uint8)
        out[n] = np.packbits(np.minimum(bits, 1))
        ok[n] = True
    return out, ok


def candidate_features(smiles: list, workers: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Packed candidate bits (512 bytes a SMILES: Morgan r2 2048, hashed atom pairs 2048) and which SMILES parsed"""
    chunks = [smiles[i:i + 5000] for i in range(0, len(smiles), 5000)]
    if len(chunks) > 1 and workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            parts = pool.map(_candidate_worker, chunks, chunksize=1)
    else:
        parts = [_candidate_worker(c) for c in chunks]
    if not parts:
        return np.zeros((0, CAND_BITS // 8), np.uint8), np.zeros(0, bool)
    return np.concatenate([q[0] for q in parts]), np.concatenate([q[1] for q in parts])


def embed(model, b):
    """The molecule embedding and fingerprint logits, as Model.forward reads them: M2's set output, M1's mean of its
    views' embeddings (its logits the mean of its views' logits)"""
    import torch
    n, v, _ = b["mz"].shape
    flat = {k: b[k].reshape(n * v, *b[k].shape[2:]) for k in SPECTRUM_KEYS}
    z = model.encoder(**flat).reshape(n, v, WIDTH)
    keep = (~b["view_pad"]).unsqueeze(-1).float()
    if model.kind == "set":
        tokens = torch.cat([model.mol.expand(n, 1, WIDTH), z], 1)
        pad = torch.cat([torch.zeros_like(b["view_pad"][:, :1]), b["view_pad"]], 1)
        emb = model.set_norm(model.set_body(tokens, src_key_padding_mask=pad)[:, 0])
        return emb, model.head(emb)
    emb = (z * keep).sum(1) / keep.sum(1).clamp_min(1.0)
    return emb, (model.head(z) * keep).sum(1) / keep.sum(1).clamp_min(1.0)


def build_rank_head():
    import torch
    import torch.nn as nn

    class RankHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.molecule = nn.Linear(WIDTH, RANK_DIM)
            self.candidate = nn.Sequential(nn.Linear(CAND_BITS, 512), nn.GELU(), nn.Linear(512, RANK_DIM))
            self.cosine_scale = nn.Parameter(torch.tensor(10.0))

        def cosine(self, logits, r2):
            probs = torch.sigmoid(logits.float())
            return (r2 @ probs.unsqueeze(-1)).squeeze(-1) / (r2.norm(dim=-1) * probs.norm(dim=-1, keepdim=True) + 1e-6)

        def forward(self, emb, logits, features, mask):
            """Each candidate's score: the learned match of molecule and candidate plus the scaled cosine of the
            predicted fingerprint with the candidate's Morgan r2 bits; padding -inf"""
            learned = (self.molecule(emb.float()).unsqueeze(1) * self.candidate(features)).sum(-1) / math.sqrt(RANK_DIM)
            score = learned + self.cosine_scale * self.cosine(logits, features[..., :BITS])
            return score.masked_fill(~mask, float("-inf"))
    return RankHead


def separability(answers: np.ndarray, negatives: list, packed: np.ndarray, rng, n: int = 5000) -> dict:
    """How far the lists' negatives sit from their answers: by r2 bits, atom-pair bits and both, the nearest negative's
    Tanimoto and the share of negatives with the answer's very vector (median, mean over lists)"""
    chosen = rng.choice(len(answers), min(n, len(answers)), replace=False)
    out = {}
    for name, part in (("morgan_r2", slice(0, BITS)), ("atom_pairs", slice(BITS, CAND_BITS)), ("both", slice(0, CAND_BITS))):
        nearest, identical = [], []
        for i in chosen:
            if not len(negatives[i]):
                continue
            a = np.unpackbits(packed[answers[i]])[part].astype(bool)
            negs = np.unpackbits(packed[negatives[i]], axis=-1)[:, part].astype(bool)
            inter = (negs & a).sum(1)
            union = (negs | a).sum(1)
            tanimoto = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
            nearest.append(tanimoto.max())
            identical.append(float((tanimoto >= 1.0).mean()))
        out[name] = {"nearest_tanimoto_median": round(float(np.median(nearest)), 4),
                     "nearest_tanimoto_mean": round(float(np.mean(nearest)), 4),
                     "identical_share_mean": round(float(np.mean(identical)), 4),
                     "lists_with_an_identical": round(float(np.mean(np.array(identical) > 0)), 4)}
    return out


def rank_of_first(scores: np.ndarray) -> float:
    """The answer's (index 0) 1-based rank among finite scores, ties shared"""
    v = scores[0]
    finite = scores[np.isfinite(scores)]
    return 1.0 + float(np.sum(finite > v)) + 0.5 * float(np.sum(finite == v) - 1)


def main_rank() -> int:
    ensure_rdkit()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if len(KINDS) != 1 or KINDS[0] not in ("set", "average"):
        raise SystemExit("--rank trains one model a session: --kinds set or --kinds average")
    kind = KINDS[0]
    REPORT["device"], REPORT["mode"], REPORT["kind"] = device, "rank", kind
    rng = np.random.default_rng(SEED)
    config = json.loads(find("setenc_config.json").read_text())
    adduct_ids = {a: n + 1 for n, a in enumerate(config["adducts"])}

    # the lists: each answer's same-formula window members, the held-out identity groups apart
    import pyarrow.parquet as pq_
    lists = pq_.read_table(find("rank_lists.parquet"), columns=["gen", "run", "split", "molecule_id", "answer", "group",
                                                                 "key", "smiles", "fused", "is_answer"]).to_pandas()
    if SMOKE:
        keep = set(hashed(lists["answer"].unique(), "smoke")[:2000])
        lists = lists[lists["answer"].isin(keep)]
    held_groups = {g for g in lists["group"].unique() if zlib.crc32(f"hold:{int(g)}".encode()) % HOLD_SHARE == 0}
    lists["held"] = lists["group"].isin(held_groups)
    sid, smiles = pd.factorize(lists["smiles"])  # codes, not a fixed-width text array of 17 million SMILES
    lists["sid"] = sid.astype(np.int64)
    stamp(f"lists: {len(lists):,} rows, {lists['answer'].nunique():,} answers, {len(smiles):,} SMILES")
    packed, parsed = candidate_features(list(smiles))
    lists = lists[parsed[lists["sid"].to_numpy()]]
    stamp(f"candidate bits: {int(parsed.sum()):,} of {len(smiles):,} SMILES parsed")
    class_of = class_codes(list(smiles)) if CLASS_LOSS else None
    if CLASS_LOSS:
        stamp(f"isomer classes (level G): {len(np.unique(class_of)):,} for {len(smiles):,} SMILES")
    answer_rows = lists[lists["is_answer"]].drop_duplicates("answer").set_index("answer")
    negative_rows = lists[~lists["is_answer"]].drop_duplicates(["answer", "key"])
    negatives_of = negative_rows.groupby("answer")["sid"].apply(lambda x: x.to_numpy()).to_dict()

    # spectra
    frame, mzs, ints = load_spectra_fast(set(answer_rows.index))
    keys = sorted(set(frame["key"]))
    mol = {k: n for n, k in enumerate(keys)}
    frame["mol"] = frame["key"].map(mol)
    spectra_of = {int(m): np.asarray(rows, np.int64) for m, rows in frame.groupby("mol").indices.items()}
    answer_sid = answer_rows["sid"].reindex(keys).to_numpy(np.int64)
    negatives = [negatives_of.get(k, np.zeros(0, np.int64)) for k in keys]
    held = answer_rows["held"].reindex(keys).to_numpy(bool)
    gen_of = answer_rows["gen"].reindex(keys).astype(str).to_numpy()
    targets = np.unpackbits(packed[answer_sid][:, :BITS // 8], axis=-1)  # the answers' Morgan r2 bits, the BCE target
    train_ids = [m for m in range(len(keys)) if not held[m] and len(negatives[m])]
    REPORT["lists"] = {"rows": int(len(lists)), "molecules_with_spectra": len(keys), "train": len(train_ids),
                       "held_out": int(held.sum()), "negatives_median": float(np.median([len(x) for x in negatives])),
                       "by_generation": pd.Series(gen_of[~held]).value_counts().to_dict(),
                       "spectra": int(len(frame))}
    stamp(f"lists: {json.dumps(REPORT['lists'])}")
    REPORT["separability"] = separability(answer_sid[train_ids], [negatives[m] for m in train_ids], packed, rng)
    stamp(f"separability: {json.dumps(REPORT['separability'])}")
    rank_config = {"kind": kind, "from_rank": FROM_RANK, "np_repeat": NP_REPEAT, "lr_scale": LR_SCALE,
                   "class_loss": "level G (scaffold, group counts, sugar kinds)" if CLASS_LOSS else None,
                   "adducts": config["adducts"], "candidate_bits": "morgan r2 2048 + hashed atom pairs 2048",
                   "rank_dim": RANK_DIM, "negatives": RANK_NEGATIVES, "views": f"a random 1 to {TRAIN_VIEWS}",
                   "epochs": EPOCHS, "warm_start": f"setenc_{kind}.pt", "hold_share": HOLD_SHARE,
                   "peaks": PEAKS, "bits": BITS, "width": WIDTH, "heads": HEADS, "layers": LAYERS, "set_layers": SET_LAYERS}
    (OUT / f"rank_{kind}{SUFFIX}_config.json").write_text(json.dumps(rank_config, indent=1))

    # models: the warm start (kept frozen for the gate) and the one trained here
    Model, RankHead = build_models(len(config["adducts"])), build_rank_head()
    warm_state = torch.load(find(f"setenc_{kind}.pt"), map_location="cpu")
    base, warm = Model(kind), Model(kind)
    base.load_state_dict(warm_state)
    warm.load_state_dict(warm_state)
    base, warm, head = base.to(device), warm.to(device).eval(), RankHead().to(device)
    prior = None
    if FROM_RANK or COMPARE_RANK:  # a frozen copy of the ranking model is the held-out read's comparison
        state = torch.load(find(f"rank_{kind}.pt"), map_location="cpu")
        if FROM_RANK:  # and the model trained here continues it
            base.load_state_dict(state["base"])
            head.load_state_dict(state["head"])
        prior_base, prior_head = Model(kind), RankHead()
        prior_base.load_state_dict(state["base"])
        prior_head.load_state_dict(state["head"])
        prior = (prior_base.to(device).eval(), prior_head.to(device).eval())
    batcher = Batcher(frame, mzs, ints, adduct_ids, targets, device)
    gen1_ids = np.array([m for m in train_ids if gen_of[m] == "gen1"], np.int64)
    other_ids = np.array([m for m in train_ids if gen_of[m] != "gen1"], np.int64)

    def epoch_order() -> np.ndarray:
        if NP_REPEAT:  # half the epoch natural products
            pool = np.concatenate([np.repeat(gen1_ids, NP_REPEAT),
                                   rng.choice(other_ids, min(len(other_ids), NP_REPEAT * len(gen1_ids)), replace=False)])
            return pool[rng.permutation(len(pool))]
        return np.asarray(train_ids, np.int64)[rng.permutation(len(train_ids))]

    def candidates(chosen):
        idx = np.zeros((len(chosen), 1 + RANK_NEGATIVES), np.int64)
        mask = np.zeros(idx.shape, bool)
        positive = np.zeros(idx.shape, bool)  # the answer and, with the class loss, its class mates
        for r, m in enumerate(chosen):
            negs = negatives[m]
            if len(negs) > RANK_NEGATIVES:
                negs = rng.choice(negs, RANK_NEGATIVES, replace=False)
            idx[r, 0], idx[r, 1:1 + len(negs)] = answer_sid[m], negs
            mask[r, :1 + len(negs)] = True
            positive[r, 0] = True
            if CLASS_LOSS and len(negs):
                positive[r, 1:1 + len(negs)] = class_of[negs] == class_of[answer_sid[m]]
        feats = np.unpackbits(packed[idx], axis=-1).astype(np.float32)
        return (torch.from_numpy(feats).to(device), torch.from_numpy(mask).to(device),
                torch.from_numpy(positive).to(device))

    torch.manual_seed(SEED)
    per_epoch = 2 * NP_REPEAT * len(gen1_ids) if NP_REPEAT else len(train_ids)
    steps = EPOCHS * math.ceil(per_epoch / BATCH)
    optimizer = torch.optim.AdamW([{"params": base.parameters(), "lr": 1e-4 * LR_SCALE},
                                   {"params": head.parameters(), "lr": 1e-3 * LR_SCALE}], weight_decay=0.01)
    warmup = min(100 if FROM_RANK else 300, steps // 10 + 1)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    bce = torch.nn.BCEWithLogitsLoss()
    base.train()
    head.train()
    step, started, losses, stopped, epochs_done = 0, time.time(), [], False, 0
    for epoch in range(EPOCHS):
        order = epoch_order()
        for start in range(0, len(order), BATCH):
            if BUDGET_HOURS and time.time() - T0 > BUDGET_HOURS * 3600:
                stopped = True
                break
            chosen = [int(m) for m in order[start:start + BATCH]]
            views_of = [rng.permutation(spectra_of[m])[:int(rng.integers(1, TRAIN_VIEWS + 1))] for m in chosen]
            b = batcher.batch(chosen, views_of, TRAIN_VIEWS)
            feats, mask, positive = candidates(chosen)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                emb, logits = embed(base, b)
                score = head(emb, logits, feats, mask).float()
                if CLASS_LOSS:  # -log of the answer's class's summed probability
                    rank_loss = (torch.logsumexp(score, 1)
                                 - torch.logsumexp(score.masked_fill(~positive, float("-inf")), 1)).mean()
                else:
                    rank_loss = torch.nn.functional.cross_entropy(score, torch.zeros(len(chosen), dtype=torch.long,
                                                                                     device=device))
                loss = rank_loss + bce(logits.float(), b["target"])
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([*base.parameters(), *head.parameters()], 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            losses.append((rank_loss.item(), loss.item() - rank_loss.item()))
            step += 1
            if step % 500 == 0:
                recent = np.mean(losses[-500:], axis=0)
                stamp(f"{kind} rank: step {step}/{steps}, rank loss {recent[0]:.4f}, bce {recent[1]:.4f}, "
                      f"cosine scale {float(head.cosine_scale):.2f}")
        if stopped:
            stamp(f"{kind} rank: stopped by the {BUDGET_HOURS} h budget at step {step} of {steps}, in epoch {epoch + 1}")
            break
        epochs_done = epoch + 1
        torch.save({"base": base.state_dict(), "head": head.state_dict()}, OUT / f"rank_{kind}{SUFFIX}.pt")
        stamp(f"{kind} rank: epoch {epoch + 1}/{EPOCHS} done, {time.time() - started:.0f} s; checkpoint saved")
    recent = np.mean(losses[-500:], axis=0) if losses else [float("nan"), float("nan")]
    REPORT["training"] = {"steps": step, "planned_steps": steps, "epochs_done": epochs_done, "stopped_by_budget": stopped,
                          "seconds": round(time.time() - started, 1), "rank_loss": round(float(recent[0]), 4),
                          "bce": round(float(recent[1]), 5), "cosine_scale": round(float(head.cosine_scale), 3)}
    torch.save({"base": base.state_dict(), "head": head.state_dict()}, OUT / f"rank_{kind}{SUFFIX}.pt")
    save()

    # the gate: held-out molecules' window lists, each read as the pipeline wrote it (split by split)
    base.eval()
    head.eval()
    held_ids = [m for m in range(len(keys)) if held[m]]
    views_of = [sorted(spectra_of[m], key=lambda r: zlib.crc32(str(int(r)).encode()))[:TRAIN_VIEWS] for m in held_ids]
    state = {}
    with torch.no_grad():
        for start in range(0, len(held_ids), BATCH):
            b = batcher.batch(held_ids[start:start + BATCH], views_of[start:start + BATCH], TRAIN_VIEWS)
            e1, l1 = embed(base, b)
            _, l0 = embed(warm, b)
            ep, lp = embed(prior[0], b) if prior else (e1, l1)
            for i, m in enumerate(held_ids[start:start + BATCH]):
                state[m] = (head.molecule(e1[i:i + 1].float())[0].cpu().numpy(), torch.sigmoid(l1[i].float()).cpu().numpy(),
                            torch.sigmoid(l0[i].float()).cpu().numpy(),
                            (prior[1] if prior else head).molecule(ep[i:i + 1].float())[0].cpu().numpy(),
                            torch.sigmoid(lp[i].float()).cpu().numpy())
        scale = float(head.cosine_scale)
        prior_scale = float(prior[1].cosine_scale) if prior else scale
        prior_cache = {}
        entries = lists[lists["held"]].groupby(["gen", "run", "split", "molecule_id"])
        cand_cache = {}
        rows = []
        for (gen, _, split, _), entry in entries:
            answer = entry["answer"].iloc[0]
            m = mol.get(answer)
            if m is None or m not in state or not entry["is_answer"].any():
                continue
            entry = pd.concat([entry[entry["is_answer"]].head(1), entry[~entry["is_answer"]].drop_duplicates("key")])
            if len(entry) < 2:
                continue
            sids = entry["sid"].to_numpy()
            new = [s for s in sids if s not in cand_cache]
            if new:
                bits = torch.from_numpy(np.unpackbits(packed[np.array(new)], axis=-1).astype(np.float32)).to(device)
                for s, vec, vec_p in zip(new, head.candidate(bits).cpu().numpy(),
                                         (prior[1] if prior else head).candidate(bits).cpu().numpy()):
                    cand_cache[s], prior_cache[s] = vec, vec_p
            r2 = np.unpackbits(packed[sids], axis=-1)[:, :BITS].astype(np.float32)
            norms = np.linalg.norm(r2, axis=1) + 1e-6
            molecule, p1, p0, molecule_p, pp = state[m]
            cos1 = r2 @ p1 / (norms * (np.linalg.norm(p1) + 1e-6))
            cos0 = r2 @ p0 / (norms * (np.linalg.norm(p0) + 1e-6))
            cosp = r2 @ pp / (norms * (np.linalg.norm(pp) + 1e-6))
            learned = np.stack([cand_cache[s] for s in sids]) @ molecule / math.sqrt(RANK_DIM)
            learned_p = np.stack([prior_cache[s] for s in sids]) @ molecule_p / math.sqrt(RANK_DIM)
            scores = {"warm_cosine": cos0, "rank_score": learned + scale * cos1, "rank_cosine_only": cos1,
                      "rank_learned_only": learned, "prior_rank_score": learned_p + prior_scale * cosp,
                      "fused": entry["fused"].to_numpy(np.float64)}
            row = {"gen": gen, "split": split, "answer": answer, "members": len(sids),
                   **{f"rr_{k}": 1.0 / rank_of_first(v) for k, v in scores.items()}}
            if class_of is not None:  # the answer's class among the classes, each scored by its best member
                classes = class_of[sids]
                order_classes, first_class = np.unique(classes, return_inverse=True)
                row["classes"] = len(order_classes)
                for k, v in scores.items():
                    best = np.full(len(order_classes), -np.inf)
                    np.maximum.at(best, first_class, np.where(np.isfinite(v), v, -np.inf))
                    best = np.concatenate([[best[first_class[0]]], np.delete(best, first_class[0])])
                    row[f"crr_{k}"] = 1.0 / rank_of_first(best)
            rows.append(row)
    gate = pd.DataFrame(rows)
    gate.to_parquet(OUT / f"rank_{kind}{SUFFIX}_gate.parquet", index=False)
    per_molecule = gate.groupby("answer").mean(numeric_only=True)
    gen_by = gate.groupby("answer")["gen"].first()
    diff = (per_molecule["rr_rank_score"] - per_molecule["rr_warm_cosine"]).to_numpy()
    random_mrr = float(np.mean([sum(1 / k for k in range(1, int(n) + 1)) / n for n in gate["members"]]))
    REPORT["gate"] = {"entries": int(len(gate)), "molecules": int(len(per_molecule)), "random_mrr": round(random_mrr, 4),
                      "mrr": {c[3:]: round(float(per_molecule[c].mean()), 4) for c in per_molecule if c.startswith("rr_")},
                      "rank_minus_warm": round(float(diff.mean()), 4) if len(diff) else None,
                      "ci": bootstrap(diff, rng) if len(diff) else [None, None],
                      "by_generation": {g: {"molecules": int((gen_by == g).sum()),
                                            "rank_minus_warm": round(float(diff[(gen_by == g).to_numpy()].mean()), 4)}
                                        for g in sorted(gen_by.unique())}}
    REPORT["gate"]["pass"] = bool(REPORT["gate"]["ci"][0] is not None and REPORT["gate"]["ci"][0] > 0)
    if class_of is not None:
        REPORT["gate"]["class_mrr"] = {c[4:]: round(float(per_molecule[c].mean()), 4) for c in per_molecule
                                       if c.startswith("crr_")}
        REPORT["gate"]["class_random_mrr"] = round(float(np.mean(
            [sum(1 / k for k in range(1, int(n) + 1)) / n for n in gate["classes"]])), 4)
        if prior:
            against_c = (per_molecule["crr_rank_score"] - per_molecule["crr_prior_rank_score"]).to_numpy()
            REPORT["gate"]["class_rank_minus_prior"] = round(float(against_c.mean()), 4)
            REPORT["gate"]["class_rank_minus_prior_ci"] = bootstrap(against_c, rng)
            REPORT["gate"]["class_rank_minus_prior_by_generation"] = {
                g: round(float(against_c[(gen_by == g).to_numpy()].mean()), 4) for g in sorted(gen_by.unique())}
    if prior:  # the model trained here against the comparison, on the same windows
        against = (per_molecule["rr_rank_score"] - per_molecule["rr_prior_rank_score"]).to_numpy()
        REPORT["gate"]["rank_minus_prior"] = round(float(against.mean()), 4)
        REPORT["gate"]["rank_minus_prior_ci"] = bootstrap(against, rng)
        REPORT["gate"]["rank_minus_prior_by_generation"] = {
            g: round(float(against[(gen_by == g).to_numpy()].mean()), 4) for g in sorted(gen_by.unique())}
    stamp(f"gate: {json.dumps(REPORT['gate'])}")
    REPORT["seconds"] = round(time.time() - T0, 1)
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main_rank() if "--rank" in sys.argv else main_final() if "--final" in sys.argv else main())
