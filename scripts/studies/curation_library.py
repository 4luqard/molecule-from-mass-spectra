#!/usr/bin/env python3
"""The competition data page's curation methods on library matching, and what its external resources would add.

Library matching as main does it (_shortlist: a molecule's spectra shortlist train spectra of their adduct within
10 ppm of their precursor or of any adduct by formula mass; each shortlisted spectrum scores its best cosine to any of
the molecule's spectra, main's _vectors: square-rooted intensities in 0.01 Da bins; a structure scores its best
spectrum), read on timsTOF queries whose structure train holds in other libraries:
  panel  the 250 enveda-np-examples structures, queried by their own spectra, those rows out of the library
  e180x  800 enveda-180 structures (seeded) that other libraries also hold, queried by up to 8 of their enveda-180
         spectra, their enveda-180 rows out of the library
Variants change the query (q), the library (l) or both (b): an intensity floor (0.1, 1, 2, 5% of the base peak), peaks
above the precursor + 2 Da dropped (the test's own cut, which the libraries other than Enveda's did not get), a minimum
peak count (5, 6), the top 128 / 64 peaks, the top 6 per 50 Da window, 13C companions dropped, log or linear in place
of square-rooted intensities, all of these at once (mm, matchms-like), and matchms's CosineGreedy in place of binning
(peaks paired within 0.01 Da, greedily by product). Reads: the answer's rank among the shortlisted structures (first,
MRR@25), the answer's best similarity and how often a decoy beats it at 0.9 or more, each against the base, paired.

The resources: external libraries (FragHub novel references, GNPS community CC0, takumuhata's) counted against train,
the pool and each other.

Usage (a Kaggle job): python3 scripts/studies/curation_library.py
"""
import glob
import json
import sys
import time
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import sparse

STARTED = time.time()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else ROOT / "build" / "job-output" / "curation"
TRAIN = ROOT / "data" / "raw" / "train.parquet"
E180X = 800
QUERY_SPECTRA = 8
ISOTOPE = 1.003355
BOOTSTRAP = 2000

SPECS = {  # a side's curation: precursor cut (Da above, None none), floor, deiso, (per, width) window, top, transform,
    "base": dict(),  # minimum peaks
    "floor0.1": dict(floor=0.001), "floor1": dict(floor=0.01), "floor2": dict(floor=0.02), "floor5": dict(floor=0.05),
    "prec": dict(prec=2.0), "min5": dict(min_peaks=5), "min6": dict(min_peaks=6),
    "top128": dict(top=128), "top64": dict(top=64), "top6w50": dict(window=(6, 50.0)), "deiso": dict(deiso=True),
    "log": dict(transform="log"), "lin": dict(transform="lin"),
    "mm": dict(prec=2.0, floor=0.01, deiso=True, window=(6, 50.0), min_peaks=5),
}
VARIANTS = {"base": ("base", "base", "bin")}  # name -> (query spec, library spec, similarity)
for name in ("floor0.1", "floor1", "floor2", "floor5", "top128", "top64", "top6w50", "deiso", "log", "lin", "mm"):
    VARIANTS[f"{name}_b"] = (name, name, "bin")
for name in ("floor1", "floor2", "min5"):
    VARIANTS[f"{name}_q"] = (name, "base", "bin")
for name in ("floor1", "floor2", "prec", "min5", "min6"):
    VARIANTS[f"{name}_l"] = ("base", name, "bin")
VARIANTS["greedy"] = ("base", "base", "greedy")
VARIANTS["greedy_mm"] = ("mm", "mm", "greedy")


def log(message: str) -> None:
    print(f"[{time.time() - STARTED:7.1f} s] {message}", flush=True)


# ---- peaks of chosen train rows, as flat arrays ----

def read_rows(rows: np.ndarray):
    """Peaks (m/z as stored and as float64, intensities) and precursors of the ascending train `rows`, flat"""
    file = pq.ParquetFile(TRAIN)
    stored, levels, lengths, precursors = [], [], [], []
    start = 0
    for group in range(file.num_row_groups):
        stop = start + file.metadata.row_group(group).num_rows
        wanted = rows[np.searchsorted(rows, start):np.searchsorted(rows, stop)] - start
        if len(wanted):
            table = file.read_row_group(group, columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"])
            table = table.take(pa.array(wanted))
            mzs = table.column("ms2_mzs").combine_chunks()
            its = table.column("ms2_normalized_intensities").combine_chunks()
            stored.append(mzs.flatten().to_numpy(zero_copy_only=False))
            levels.append(its.flatten().to_numpy(zero_copy_only=False).astype(np.float64))
            lengths.append(pc.fill_null(pc.list_value_length(mzs), 0).to_numpy())
            precursors.append(table.column("precursor_mz").to_numpy().astype(np.float64))
        start = stop
    lengths = np.concatenate(lengths)
    indptr = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    native = np.concatenate(stored)
    return indptr, native, native.astype(np.float64), np.concatenate(levels), np.concatenate(precursors)


@numba.njit(cache=True)
def sort_rows(indptr, native, mz, it):
    for r in range(len(indptr) - 1):
        a, b = indptr[r], indptr[r + 1]
        ordered = True
        for k in range(a + 1, b):
            if mz[k] < mz[k - 1]:
                ordered = False
                break
        if not ordered:
            order = np.argsort(mz[a:b], kind="mergesort")
            native[a:b] = native[a:b][order]
            mz[a:b] = mz[a:b][order]
            it[a:b] = it[a:b][order]


@numba.njit(cache=True)
def curate(indptr, mz, it, prec, prec_cut, floor, deiso, per, width, top, keep):
    """keep: each peak kept under the curation (prec_cut < 0, floor 0, per 0, top 0 mean none of those)"""
    n_rows = len(indptr) - 1
    for r in range(n_rows):
        a, b = indptr[r], indptr[r + 1]
        for k in range(a, b):
            keep[k] = np.isfinite(mz[k]) and np.isfinite(it[k]) and mz[k] > 0 and it[k] > 0
            if prec_cut >= 0 and mz[k] > prec[r] + prec_cut:
                keep[k] = False
        if floor > 0:
            base = 0.0
            for k in range(a, b):
                if keep[k] and it[k] > base:
                    base = it[k]
            for k in range(a, b):
                if keep[k] and it[k] < floor * base:
                    keep[k] = False
        if deiso:
            drop = np.zeros(b - a, dtype=np.bool_)
            for k in range(a, b):
                if not keep[k]:
                    continue
                limit = max(0.003, mz[k] * 5e-6)
                j = k - 1
                while j >= a and mz[j] >= mz[k] - ISOTOPE - limit:
                    if keep[j] and mz[j] <= mz[k] - ISOTOPE + limit and it[j] > it[k]:
                        drop[k - a] = True
                        break
                    j -= 1
            for k in range(a, b):
                if drop[k - a]:
                    keep[k] = False
        if per > 0:
            k = a
            while k < b:
                window = np.floor(mz[k] / width)
                end = k
                while end < b and np.floor(mz[end] / width) == window:
                    end += 1
                count = 0
                for j in range(k, end):
                    if keep[j]:
                        count += 1
                if count > per:
                    values = np.empty(count)
                    c = 0
                    for j in range(k, end):
                        if keep[j]:
                            values[c] = it[j]
                            c += 1
                    order = np.argsort(-values, kind="mergesort")
                    rank = np.empty(count, dtype=np.int64)
                    for position in range(count):
                        rank[order[position]] = position
                    c = 0
                    for j in range(k, end):
                        if keep[j]:
                            if rank[c] >= per:
                                keep[j] = False
                            c += 1
                k = end
        if top > 0:
            count = 0
            for k in range(a, b):
                if keep[k]:
                    count += 1
            if count > top:
                values = np.empty(count)
                c = 0
                for k in range(a, b):
                    if keep[k]:
                        values[c] = it[k]
                        c += 1
                order = np.argsort(-values, kind="mergesort")
                rank = np.empty(count, dtype=np.int64)
                for position in range(count):
                    rank[order[position]] = position
                c = 0
                for k in range(a, b):
                    if keep[k]:
                        if rank[c] >= top:
                            keep[k] = False
                        c += 1


class Peaks:
    """The union rows' peaks, and each spec's curated form (binned vectors, compacted peaks), computed once"""

    def __init__(self, rows: np.ndarray):
        self.rows = rows
        self.indptr, self.native, self.mz, self.it, self.prec = read_rows(rows)
        sort_rows(self.indptr, self.native, self.mz, self.it)
        self.rows_of = np.repeat(np.arange(len(self.indptr) - 1, dtype=np.int32), np.diff(self.indptr))
        self.cache = {}

    def kept(self, spec_name: str):
        if ("keep", spec_name) not in self.cache:
            spec = SPECS[spec_name]
            keep = np.zeros(len(self.mz), dtype=np.bool_)
            per, width = spec.get("window", (0, 50.0))
            curate(self.indptr, self.mz, self.it, self.prec, float(spec.get("prec", -1.0)), float(spec.get("floor", 0.0)),
                   bool(spec.get("deiso", False)), int(per), float(width), int(spec.get("top", 0)), keep)
            rows_of = self.rows_of
            counts = np.bincount(rows_of[keep], minlength=len(self.indptr) - 1)
            valid = counts >= int(spec.get("min_peaks", 0))
            self.cache[("keep", spec_name)] = (keep, counts, valid)
        return self.cache[("keep", spec_name)]

    def evict(self) -> None:
        """Frees every spec's curated forms but the base's"""
        self.cache = {key: value for key, value in self.cache.items() if key[1] == "base"}

    def weights(self, spec_name: str, keep: np.ndarray) -> np.ndarray:
        transform = SPECS[spec_name].get("transform", "sqrt")
        if transform == "sqrt":
            return np.sqrt(self.it[keep].astype(np.float32), dtype=np.float32)
        if transform == "lin":
            return self.it[keep].astype(np.float32)
        rows_of = self.rows_of[keep]
        level = self.it[keep]
        base = np.zeros(len(self.indptr) - 1)
        np.maximum.at(base, rows_of, level)
        return (np.log10(1.0 + 1000.0 * level / np.maximum(base[rows_of], 1e-12)) / 3.0).astype(np.float32)

    def vectors(self, spec_name: str) -> sparse.csr_matrix:
        """main's _vectors of each row under the spec; a row the spec rejects (too few peaks) is all zero"""
        if ("vec", spec_name) not in self.cache:
            from casmi26 import pipeline as main
            keep, counts, valid = self.kept(spec_name)
            rows_of = self.rows_of
            keep = keep & valid[rows_of]
            bins = np.minimum(self.native[keep] / main.BIN_WIDTH, main.N_BINS - 1).astype(np.int32)
            indptr = np.concatenate([[0], np.cumsum(np.bincount(rows_of[keep], minlength=len(self.indptr) - 1))])
            matrix = sparse.csr_matrix((self.weights(spec_name, keep), bins, indptr),
                                       shape=(len(self.indptr) - 1, main.N_BINS))
            matrix.sum_duplicates()
            norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
            matrix.data /= np.repeat(np.where(norms > 0, norms, 1.0), np.diff(matrix.indptr)).astype(np.float32)
            self.cache[("vec", spec_name)] = matrix
        return self.cache[("vec", spec_name)]

    def compact(self, spec_name: str):
        """Each row's kept peaks (m/z, square-rooted intensity), flat, for the greedy cosine"""
        if ("compact", spec_name) not in self.cache:
            keep, counts, valid = self.kept(spec_name)
            rows_of = self.rows_of
            keep = keep & valid[rows_of]
            indptr = np.concatenate([[0], np.cumsum(np.bincount(rows_of[keep], minlength=len(self.indptr) - 1))])
            self.cache[("compact", spec_name)] = (indptr.astype(np.int64), self.mz[keep], np.sqrt(self.it[keep]))
        return self.cache[("compact", spec_name)]


@numba.njit(cache=True)
def greedy_best(q_rows, l_rows, qi, qm, qw, li, lm, lw, tolerance, out):
    """out[j]: the best CosineGreedy over the query rows q_rows of library row l_rows[j]"""
    for j in range(len(l_rows)):
        lr = l_rows[j]
        la, lb = li[lr], li[lr + 1]
        lnorm = 0.0
        for k in range(la, lb):
            lnorm += lw[k] * lw[k]
        best = 0.0
        if lnorm > 0:
            for qrow in q_rows:
                qa, qb = qi[qrow], qi[qrow + 1]
                qnorm = 0.0
                for k in range(qa, qb):
                    qnorm += qw[k] * qw[k]
                if qnorm <= 0:
                    continue
                count = 0
                start = la
                for k in range(qa, qb):
                    while start < lb and lm[start] < qm[k] - tolerance:
                        start += 1
                    m = start
                    while m < lb and lm[m] <= qm[k] + tolerance:
                        count += 1
                        m += 1
                if count == 0:
                    continue
                pairs_q = np.empty(count, np.int64)
                pairs_l = np.empty(count, np.int64)
                products = np.empty(count)
                c = 0
                start = la
                for k in range(qa, qb):
                    while start < lb and lm[start] < qm[k] - tolerance:
                        start += 1
                    m = start
                    while m < lb and lm[m] <= qm[k] + tolerance:
                        pairs_q[c] = k
                        pairs_l[c] = m
                        products[c] = qw[k] * lw[m]
                        c += 1
                        m += 1
                order = np.argsort(-products, kind="mergesort")
                used_q = np.zeros(qb - qa, np.bool_)
                used_l = np.zeros(lb - la, np.bool_)
                total = 0.0
                for position in order:
                    a, b = pairs_q[position] - qa, pairs_l[position] - la
                    if not used_q[a] and not used_l[b]:
                        used_q[a] = True
                        used_l[b] = True
                        total += products[position]
                score = total / np.sqrt(qnorm * lnorm)
                if score > best:
                    best = score
        out[j] = best


# ---- the sets ----

def sets_of(meta: pd.DataFrame) -> dict:
    """Each set's molecules: answer, query rows (train rows), the rows kept out of its library"""
    rng = np.random.default_rng(13)
    lib = meta["ingest_lib"].astype(str).to_numpy()
    keys = meta["inchikey14"].astype(str).to_numpy()
    out = {"panel": [], "e180x": []}
    panel = np.flatnonzero(lib == "enveda-np-examples")
    for key, rows in pd.Series(panel).groupby(keys[panel]):
        rows = np.sort(rows.to_numpy())
        out["panel"].append((key, rows, rows))
    enveda = lib == "enveda-180"
    others = set(keys[~enveda & (lib != "enveda-np-examples")])
    in_panel = set(keys[panel])
    eligible = sorted(set(keys[enveda]) & others - in_panel)
    chosen = set(rng.choice(eligible, size=min(E180X, len(eligible)), replace=False))
    rows_enveda = np.flatnonzero(enveda)
    for key, rows in pd.Series(rows_enveda).groupby(keys[rows_enveda]):
        if key in chosen:
            rows = np.sort(rows.to_numpy())
            out["e180x"].append((key, rows[:QUERY_SPECTRA], rows))
    log(f"sets: panel {len(out['panel'])}, e180x {len(out['e180x'])} (of {len(eligible):,} eligible)")
    return out


def resources(report: dict) -> None:
    """External libraries against train, the pool and each other"""
    def find(name):
        hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
        return Path(hits[0]) if hits else None
    train_keys = set(pq.read_table(TRAIN, columns=["inchikey14"]).column(0).to_pylist())
    pool = pq.read_table(ROOT / "data" / "external" / "casmi26-v2-pool" / "pool_meta.parquet", columns=["key", "src"]).to_pandas()
    pool_keys = set(pool["key"].astype(str).str[:14])
    out = {"train_structures": len(train_keys), "pool_structures": len(pool_keys)}
    sets = {}
    path = find("ext_meta.parquet")
    if path is not None:
        frame = pd.read_parquet(path)
        sets["takumuhata"] = frame.assign(inchikey14=frame["inchikey14"].astype(str))
    path = next((Path(hit) for hit in sorted(glob.glob("/kaggle/input/**/meta.parquet", recursive=True))
                 if "fraghub" in hit), None)
    if path is not None:
        frame = pd.read_parquet(path)
        sets["fraghub_novel"] = frame.rename(columns={"ionmode": "ionization_mode", "npeaks": "num_peaks"})
    path = find("gnps_cc0_trainschema.parquet")
    if path is not None:
        schema = pq.read_schema(path)
        columns = [c for c in ("inchikey14", "precursor_mz", "adduct", "ionization_mode", "ingest_lib", "num_peaks",
                               "instrument_type", "molecular_formula", "precursor_error_ppm") if c in schema.names]
        out["gnps_cc0_columns"] = schema.names
        sets["gnps_cc0"] = pq.read_table(path, columns=columns).to_pandas()
    keys_of = {name: set(frame["inchikey14"].astype(str)) for name, frame in sets.items()}
    for name, frame in sets.items():
        keys = keys_of[name]
        new = keys - train_keys
        entry = {"spectra": len(frame), "structures": len(keys), "not_in_train": len(new),
                 "not_in_train_in_pool": len(new & pool_keys)}
        for other, other_keys in keys_of.items():
            if other != name:
                entry[f"new_also_in_{other}"] = len(new & other_keys)
        if "num_peaks" in frame:
            entry["share_under_6_peaks"] = float((frame["num_peaks"] < 6).mean())
        if "precursor_mz" in frame:
            entry["share_precursor_over_1200"] = float((frame["precursor_mz"] > 1200).mean())
        if "ionization_mode" in frame:
            entry["modes"] = frame["ionization_mode"].astype(str).value_counts().to_dict()
        for column in ("source", "ingest_lib", "instrument_type"):
            if column in frame:
                novel = frame[~frame["inchikey14"].astype(str).isin(train_keys)]
                entry[f"new_by_{column}"] = novel[column].astype(str).value_counts().head(25).to_dict()
                entry[f"new_structures_by_{column}"] = novel.groupby(column)["inchikey14"].nunique() \
                    .sort_values(ascending=False).head(25).to_dict()
        out[name] = entry
        log(f"resource {name}: {entry['spectra']:,} spectra, {entry['structures']:,} structures, "
            f"{entry['not_in_train']:,} not in train ({entry['not_in_train_in_pool']:,} of those in the pool)")
    report["resources"] = out


def main_() -> int:
    from casmi26 import pipeline as main
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"variants": {name: list(value) for name, value in VARIANTS.items()}, "specs": SPECS}
    try:
        resources(report)
    except Exception as error:  # the counts must not stop the screen
        report["resources_error"] = repr(error)
        log(f"resources failed: {error!r}")
    (OUT / "curation_library.json").write_text(json.dumps(report, indent=1, default=str))

    meta = pq.read_table(TRAIN, columns=["inchikey14", "ingest_lib", "adduct", "precursor_mz", "molecular_formula",
                                         "ionization_mode"]).to_pandas()
    meta["adduct"] = meta["adduct"].astype("category")
    meta["molecular_formula"] = meta["molecular_formula"].astype("category")
    log(f"train meta {len(meta):,} rows")
    matchers = [main._precursor_mz_matcher(meta), main._molecule_mass_matcher(main._molecule_masses(meta))]
    sets = sets_of(meta)
    keys = meta["inchikey14"].astype(str).to_numpy()
    shortlists, union = {}, []
    for set_name, molecules in sets.items():
        for key, query, own in molecules:
            spectra = meta.loc[query, ["adduct", "precursor_mz"]].astype({"adduct": str})
            shortlist = main._shortlist(matchers, spectra)
            shortlist = np.setdiff1d(shortlist, own)
            shortlists[(set_name, key)] = shortlist
            union.append(shortlist)
            union.append(query)
    union = np.unique(np.concatenate(union))
    sizes = np.array([len(s) for s in shortlists.values()])
    report["shortlists"] = {"rows_union": int(len(union)), "mean": float(sizes.mean()), "median": float(np.median(sizes)),
                            "p95": float(np.quantile(sizes, 0.95)), "max": int(sizes.max())}
    log(f"shortlists: union {len(union):,} rows; per molecule mean {sizes.mean():.0f}, median {np.median(sizes):.0f}, "
        f"max {sizes.max():,}")
    peaks = Peaks(union)
    log(f"read {len(union):,} rows, {len(peaks.mz):,} peaks")

    # the check: base vectors equal main's _vectors on a sample of rows
    sample = np.sort(np.random.default_rng(1).choice(len(union), size=min(300, len(union)), replace=False))
    table = main._query_peaks(TRAIN, union[sample], ["ms2_mzs", "ms2_normalized_intensities"])
    theirs = main._vectors(pa.Table.from_pandas(table, preserve_index=False))
    ours = peaks.vectors("base")[sample]
    gap = abs(theirs - ours).max() if theirs.nnz else 0.0
    report["check_vectors_max_gap"] = float(gap)
    log(f"check: base vectors against main._vectors on {len(sample)} rows, largest gap {gap:.2e}")

    position = {row: index for index, row in enumerate(union)}
    rng = np.random.default_rng(13)
    results = {}
    prepared = {}  # set -> each molecule's (key, query positions, shortlist positions, structure codes, inverse, answer)
    for set_name, molecules in sets.items():
        prepared[set_name] = []
        for key, query, own in molecules:
            shortlist = shortlists[(set_name, key)]
            if not len(shortlist):
                prepared[set_name].append(None)
                continue
            qpos = np.array([position[row] for row in query])
            lpos = np.array([position[row] for row in shortlist])
            codes, inverse = np.unique(keys[shortlist], return_inverse=True)
            answer_code = int(np.searchsorted(codes, key))
            reach = answer_code < len(codes) and codes[answer_code] == key
            prepared[set_name].append((key, qpos, lpos, codes, inverse, answer_code, reach))
    per_variant = {set_name: {name: [] for name in VARIANTS} for set_name in sets}
    for name, (query_spec, library_spec, similarity) in VARIANTS.items():
        for set_name in sets:
            for item in prepared[set_name]:
                if item is None:
                    per_variant[set_name][name].append((0.0, 0.0, np.nan, np.nan, False))
                    continue
                key, qpos, lpos, codes, inverse, answer_code, reach = item
                if similarity == "bin":
                    queries = peaks.vectors(query_spec)[qpos]
                    if queries.nnz == 0:  # every query spectrum rejected: the molecule keeps its base queries
                        queries = peaks.vectors("base")[qpos]
                    scores = np.asarray((peaks.vectors(library_spec)[lpos] @ queries.T).max(axis=1).todense()).ravel()
                else:
                    qi, qm, qw = peaks.compact(query_spec)
                    li, lm, lw = peaks.compact(library_spec)
                    if all(qi[p + 1] == qi[p] for p in qpos):
                        qi, qm, qw = peaks.compact("base")
                    scores = np.zeros(len(lpos))
                    greedy_best(qpos, lpos, qi, qm, qw, li, lm, lw, 0.01, scores)
                best = np.full(len(codes), -1.0)
                np.maximum.at(best, inverse, scores)
                if reach and best[answer_code] > 0:
                    own_score = best[answer_code]
                    others = np.delete(best, answer_code)
                    rank = 1 + (others > own_score + 1e-7).sum() + 0.5 * (np.abs(others - own_score) <= 1e-7).sum()
                    decoy = float(others.max()) if len(others) else 0.0
                    per_variant[set_name][name].append((float(rank == 1), 1.0 / rank if rank <= 25 else 0.0, float(own_score),
                                              decoy, True))
                else:
                    decoy = float(best.max()) if len(best) else 0.0
                    per_variant[set_name][name].append((0.0, 0.0, np.nan, decoy, False))
        peaks.evict()
        log(f"variant {name} read")
    for set_name in sets:
        base = np.array(per_variant[set_name]["base"], dtype=float)
        summary = {}
        for name, values in per_variant[set_name].items():
            values = np.array(values, dtype=float)
            delta_first, delta_rr = values[:, 0] - base[:, 0], values[:, 1] - base[:, 1]
            def ci(deltas):
                means = deltas[rng.integers(0, len(deltas), size=(BOOTSTRAP, len(deltas)))].mean(axis=1)
                return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]
            own_scores, decoys, reached = values[:, 2], values[:, 3], values[:, 4] > 0
            summary[name] = {
                "molecules": len(values), "reach": float(reached.mean()), "first": float(values[:, 0].mean()),
                "mrr": float(values[:, 1].mean()), "first_delta": float(delta_first.mean()), "first_ci": ci(delta_first),
                "mrr_delta": float(delta_rr.mean()), "mrr_ci": ci(delta_rr),
                "up": int((delta_rr > 1e-9).sum()), "down": int((delta_rr < -1e-9).sum()),
                "answer_median": float(np.nanmedian(own_scores)) if reached.any() else None,
                "answer_at_0.9": float(np.mean(np.nan_to_num(own_scores) >= 0.9)),
                "decoy_over_answer_at_0.9": float(np.mean((decoys >= 0.9) & (decoys > np.nan_to_num(own_scores, nan=-1)))),
            }
            read = summary[name]
            log(f"{set_name} {name:12s} first {read['first']:.3f} ({read['first_delta']:+.3f} "
                f"[{read['first_ci'][0]:+.3f}, {read['first_ci'][1]:+.3f}]) mrr {read['mrr']:.3f} "
                f"({read['mrr_delta']:+.4f} [{read['mrr_ci'][0]:+.4f}, {read['mrr_ci'][1]:+.4f}]) up {read['up']} "
                f"down {read['down']} reach {read['reach']:.3f} answer median {read['answer_median']} "
                f"at0.9 {read['answer_at_0.9']:.3f} decoy>ans@0.9 {read['decoy_over_answer_at_0.9']:.3f}")
        results[set_name] = summary
        report["results"] = results
        (OUT / "curation_library.json").write_text(json.dumps(report, indent=1, default=str))
    log(f"written {OUT / 'curation_library.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main_())
