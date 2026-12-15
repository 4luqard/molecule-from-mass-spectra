#!/usr/bin/env python3
"""Fit and evaluate candidate ranking using only source-separated train spectra.

Run from the project directory. Feature preparation is the expensive first
step; subsequent fits reuse versioned NPZ files. The final holdout never
selects a model or a retrieval budget. No test data is opened by this script.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_variable, "4")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numba
import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem
from rich.progress import track

from casmi26 import pipeline
from casmi26.reranker import CandidateRanker, ChemistryCache, FEATURE_NAMES, candidate_features, heuristic_scores

SCHEMA_VERSION = 1
PENALTIES = [(analog, siblings) for analog in (0.0, 0.05, 0.1, 0.2) for siblings in (0.0, 0.025, 0.05, 0.1)]


@dataclass
class FoldData:
    """Candidate rows and query offsets, including queries with an empty pool."""

    features: np.ndarray
    labels: np.ndarray
    indptr: np.ndarray
    query_ids: np.ndarray
    query_keys: np.ndarray
    candidate_keys: np.ndarray
    direct_present: np.ndarray
    legacy_ranks: np.ndarray
    fallback_ranks: np.ndarray
    heuristic_grid: np.ndarray

    @property
    def row_queries(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.query_ids)), np.diff(self.indptr))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **vars(self), feature_names=np.asarray(FEATURE_NAMES),
                            penalties=np.asarray(PENALTIES), schema=SCHEMA_VERSION)
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as cached:
            if (int(cached["schema"]) != SCHEMA_VERSION or list(cached["feature_names"]) != list(FEATURE_NAMES)
                    or not np.array_equal(cached["penalties"], PENALTIES)):
                raise ValueError(f"Incompatible feature cache: {path}")
            return cls(**{name: cached[name] for name in cls.__dataclass_fields__})


def _ranks(data: FoldData, scores: np.ndarray, secondary_scores: np.ndarray | None = None) -> np.ndarray:
    """First correct rank per query, with the same canonical-key tie break as inference."""
    ranks = data.fallback_ranks.copy()
    for query, (start, stop) in enumerate(zip(data.indptr[:-1], data.indptr[1:])):
        keys = (data.candidate_keys[start:stop], -scores[start:stop])
        if secondary_scores is not None:
            keys = (data.candidate_keys[start:stop], -secondary_scores[start:stop], -scores[start:stop])
        order = np.lexsort(keys)
        correct = np.flatnonzero(data.labels[start:stop][order])
        if len(correct):
            ranks[query] = correct[0] + 1
    return ranks


def _direct_ranks(data: FoldData) -> np.ndarray:
    """Rank only candidates with their own retrieved library spectrum."""
    ranks = np.zeros(len(data.query_ids), dtype=np.int32)
    for query, (start, stop) in enumerate(zip(data.indptr[:-1], data.indptr[1:])):
        direct = np.flatnonzero(data.features[start:stop, FEATURE_NAMES.index("direct_available")]) + start
        order = np.lexsort((data.candidate_keys[direct], -data.features[direct, FEATURE_NAMES.index("direct_score")]))
        correct = np.flatnonzero(data.labels[direct[order]])
        if len(correct):
            ranks[query] = correct[0] + 1
    return ranks


def _metrics(data: FoldData, ranks: np.ndarray, direct_only: bool = False) -> dict:
    """MRR and recall, partitioned by exact metric identity in the eligible library."""
    eligible = data.labels.astype(bool)
    if direct_only:
        eligible &= data.features[:, FEATURE_NAMES.index("direct_available")].astype(bool)
    pool_recall = np.array([bool(eligible[start:stop].any()) for start, stop in zip(data.indptr[:-1], data.indptr[1:])])

    def describe(mask):
        count = int(mask.sum())
        if not count:
            return {"queries": 0, "mrr_at_25": None, "top1": None, "recall_at_25": None, "pool_recall": None}
        selected = ranks[mask]
        hits = (selected > 0) & (selected <= pipeline.TOP_K)
        return {
            "queries": count,
            "mrr_at_25": float(np.sum(1 / selected[hits]) / count),
            "top1": float(np.mean(selected == 1)),
            "recall_at_25": float(np.mean(hits)),
            "pool_recall": float(pool_recall[mask].mean()),
        }

    return {
        "all": describe(np.ones(len(ranks), dtype=bool)),
        "answer_in_library": describe(data.direct_present),
        "answer_requires_expansion": describe(~data.direct_present),
    }


def _combined_metrics(datasets: list[FoldData], ranks: list[np.ndarray], direct_only: bool = False) -> dict:
    """Weight every query equally when folds have different sizes."""
    parts = [_metrics(data, rank, direct_only) for data, rank in zip(datasets, ranks)]
    result = {}
    for section in parts[0]:
        count = sum(part[section]["queries"] for part in parts)
        result[section] = {"queries": count}
        for measure in ("mrr_at_25", "top1", "recall_at_25", "pool_recall"):
            total = sum((part[section][measure] or 0) * part[section]["queries"] for part in parts)
            result[section][measure] = total / count if count else None
    return result


def _eligible_queries(data: FoldData, excluded_keys: set[str]) -> np.ndarray:
    """Exclude every occurrence of a validation or holdout identity from fitting."""
    return ~np.isin(data.query_keys, list(excluded_keys))


def _training_arrays(datasets: list[FoldData], excluded_keys: set[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features, labels, groups = [], [], []
    for dataset in datasets:
        row_queries = dataset.row_queries
        keep = _eligible_queries(dataset, excluded_keys)[row_queries]
        features.append(dataset.features[keep])
        labels.append(dataset.labels[keep])
        groups.append(dataset.query_ids[row_queries[keep]])
    return np.concatenate(features), np.concatenate(labels), np.concatenate(groups)


def _best_penalties(datasets: list[FoldData], excluded_keys: set[str] = frozenset()) -> tuple[float, float]:
    """Tune only on eligible fitting queries; deterministic ties prefer smaller penalties."""
    best, best_mrr = PENALTIES[0], -1.0
    for analog, siblings in PENALTIES:
        reciprocal, count = 0.0, 0
        for data in datasets:
            ranks = _ranks(data, data.heuristic_grid[PENALTIES.index((analog, siblings))])
            keep = _eligible_queries(data, excluded_keys)
            selected = ranks[keep]
            hits = (selected > 0) & (selected <= pipeline.TOP_K)
            reciprocal += np.sum(1 / selected[hits])
            count += int(keep.sum())
        score = reciprocal / count if count else 0.0
        if score > best_mrr:
            best, best_mrr = (analog, siblings), score
    return best


def _evaluate_cv(datasets: list[FoldData], holdout_keys: set[str]) -> tuple[dict, tuple[float, float]]:
    """Out-of-fold fitting and heuristic tuning, with canonical identities grouped."""
    predicted, tiebreaks, heuristics, fitting = [], [], [], []
    learned_available = True
    for index, validation in enumerate(datasets):
        training = [data for other, data in enumerate(datasets) if other != index]
        excluded = holdout_keys | set(validation.query_keys)
        analog, siblings = _best_penalties(training, excluded)
        heuristics.append(_ranks(validation, validation.heuristic_grid[PENALTIES.index((analog, siblings))]))
        x, y, groups = _training_arrays(training, excluded)
        fitting.append({
            "fold": index + 1, "fitting_queries": int(len(np.unique(groups))),
            "fitting_rows": len(y), "positive_rows": int(y.sum()),
            "analog_penalty": analog, "sibling_penalty": siblings,
        })
        if not len(y) or len(np.unique(y)) < 2:
            learned_available = False
            predicted.append(np.zeros(len(validation.query_ids), dtype=np.int32))
            tiebreaks.append(np.zeros(len(validation.query_ids), dtype=np.int32))
            continue
        model = CandidateRanker().fit(x, y, groups)
        probabilities = model.predict(validation.features)
        predicted.append(_ranks(validation, probabilities))
        tiebreaks.append(_ranks(validation, validation.heuristic_grid[0], probabilities))
    methods = {
        "legacy": _combined_metrics(datasets, [data.legacy_ranks for data in datasets]),
        "heuristic": _combined_metrics(datasets, heuristics),
    }
    if learned_available:
        methods["model"] = _combined_metrics(datasets, predicted)
        methods["model_tiebreak"] = _combined_metrics(datasets, tiebreaks)
    best = max(methods, key=lambda method: methods[method]["all"]["mrr_at_25"])
    methods["direct_only"] = _combined_metrics(datasets, [_direct_ranks(data) for data in datasets], direct_only=True)
    return {"methods": methods, "selected_method": best, "fold_fitting": fitting}, _best_penalties(datasets, holdout_keys)


def _fingerprint(data_dir: Path, sources: np.ndarray, held_out: np.ndarray, scored: np.ndarray, config: dict) -> str:
    """Tie feature caches to data, copy groups, code, chemistry and exact library selection."""
    digest = hashlib.sha256()
    digest.update(pipeline._store_key(data_dir).encode())
    digest.update(rdkit.__version__.encode())
    for name in ("pipeline.py", "reranker.py", "spectral_features.py", "scripts/build/train_ranker.py"):
        path = ROOT / name
        if path.exists():
            digest.update(path.read_bytes())
    for array in (sources, held_out, scored):
        digest.update(np.asarray(array, dtype=np.int64).tobytes())
    digest.update(json.dumps(config, sort_keys=True).encode())
    return digest.hexdigest()


def _composition(formula: str) -> tuple:
    counts = {}
    for element, count in pipeline.ELEMENT.findall(formula):
        if element != "H":
            counts[element] = counts.get(element, 0) + int(count or 1)
    return tuple(sorted(counts.items()))


def _identity_sources(train: pd.DataFrame, sources: np.ndarray, query_smiles: list[str], chemistry: ChemistryCache) -> dict:
    """Exact library membership, canonicalizing only compatible heavy-atom compositions."""
    wanted = set()
    for smiles in query_smiles:
        molecule = Chem.MolFromSmiles(smiles)
        counts = {}
        for atom in molecule.GetAtoms():
            element = atom.GetSymbol()
            if element != "H":
                counts[element] = counts.get(element, 0) + 1
        wanted.add(tuple(sorted(counts.items())))
    _, first = np.unique(sources, return_index=True)
    representatives = train.iloc[first]
    formulas = representatives["molecular_formula"]
    eligible_formulas = [formula for formula in formulas.cat.categories if _composition(formula) in wanted]
    rows = first[formulas.isin(eligible_formulas).to_numpy()]
    identities = {}
    for row in track(rows, description="Indexing answer identities", console=pipeline.console,
                     auto_refresh=pipeline.console.is_terminal):
        key = pipeline._canonical_identity(str(train["normalized_smiles"].iat[row]), chemistry)
        if key:
            identities.setdefault(key, set()).add(int(sources[row]))
    return identities


def _pack_fold(pools: dict, answers: dict, legacy: dict, direct_present: dict, chemistry: ChemistryCache,
               fallbacks: dict | None = None, modified: bool = False) -> FoldData:
    features, labels, keys, query_ids, query_keys, legacy_ranks, present = [], [], [], [], [], [], []
    grid, fallback_ranks = [], []
    indptr = [0]
    for source, smiles in answers.items():
        key = pipeline._canonical_identity(smiles, chemistry)
        candidates = pools[source]
        features.append(candidate_features(candidates))
        grid.append(np.asarray([heuristic_scores(candidates, analog, siblings, modified)
                                for analog, siblings in PENALTIES], dtype=np.float32))
        candidate_keys = [candidate.key for candidate in candidates]
        keys.extend(candidate_keys)
        labels.extend(candidate_key == key for candidate_key in candidate_keys)
        query_ids.append(int(source))
        query_keys.append(key)
        indptr.append(len(keys))
        present.append(direct_present[source])
        rank = next((rank for rank, guess in enumerate(legacy[source][:pipeline.TOP_K], 1)
                     if pipeline._canonical_identity(guess, chemistry) == key), 0)
        legacy_ranks.append(rank)
        fallback_ranks.append(next((rank for rank, guess in enumerate((fallbacks or {}).get(source, []), 1)
                                    if pipeline._canonical_identity(guess, chemistry) == key), 0))
    return FoldData(
        features=np.concatenate(features).astype(np.float32) if features else np.empty((0, len(FEATURE_NAMES)), dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int8), indptr=np.asarray(indptr, dtype=np.int64),
        query_ids=np.asarray(query_ids, dtype=np.int64), query_keys=np.asarray(query_keys, dtype="U14"),
        candidate_keys=np.asarray(keys, dtype="U14"), direct_present=np.asarray(present, dtype=bool),
        legacy_ranks=np.asarray(legacy_ranks, dtype=np.int32),
        fallback_ranks=np.asarray(fallback_ranks, dtype=np.int32),
        heuristic_grid=np.concatenate(grid, axis=1) if grid else np.empty((len(PENALTIES), 0), dtype=np.float32),
    )


def _prepare_fold(train, sources, held_out, scored, row_vectors, chemistry, identity_sources, config) -> FoldData:
    library = train[~np.isin(sources, held_out)]
    rows = np.flatnonzero(np.isin(sources, scored))
    spectra = train.iloc[rows].assign(molecule_id=sources[rows])
    queries = row_vectors(rows)
    pools = pipeline._candidate_pools(train, library, spectra, queries, row_vectors, chemistry_cache=chemistry, **config)
    legacy = pipeline._legacy_guesses(train, library, spectra, queries, row_vectors)
    answers = spectra.groupby("molecule_id", sort=False, observed=True)["normalized_smiles"].first().to_dict()
    excluded = set(map(int, held_out))
    present = {source: bool(identity_sources.get(pipeline._canonical_identity(smiles, chemistry), set()) - excluded)
               for source, smiles in answers.items()}
    fallbacks = pipeline._fallback_guesses(library, [source for source, pool in pools.items() if not pool], chemistry)
    return _pack_fold(pools, answers, legacy, present, chemistry, fallbacks, config["modified"])


def _train_directory(given: Path | None) -> Path:
    if given is not None:
        if not (given / "train.parquet").is_file():
            raise FileNotFoundError(given / "train.parquet")
        return given.resolve()
    candidates = [path.parent for path in pipeline.KAGGLE_INPUT.rglob("train.parquet")]
    candidates += [base / "data" / "raw" for base in (Path.cwd(), *Path.cwd().parents)]
    return next(candidate.resolve() for candidate in candidates if (candidate / "train.parquet").is_file())


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("data/cache/reranker"))
    parser.add_argument("--queries-per-fold", type=int, default=pipeline.VALIDATION_MOLECULES)
    parser.add_argument("--holdout-queries", type=int, default=pipeline.VALIDATION_MOLECULES)
    parser.add_argument("--parent-limit", type=int, default=50)
    parser.add_argument("--parent-limits", nargs="+", type=int, help="Compare retrieval budgets, e.g. 25 50 100, using CV only")
    parser.add_argument("--modified", action="store_true", help="Add bounded modified-cosine evidence")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if min(args.queries_per_fold, args.holdout_queries, args.parent_limit, *(args.parent_limits or [1])) < 1:
        raise SystemExit("Query counts and parent limits must be positive")
    if args.holdout_queries > pipeline.VALIDATION_MOLECULES:
        raise SystemExit(f"--holdout-queries may not exceed the existing {pipeline.VALIDATION_MOLECULES}-source holdout")
    numba.set_num_threads(min(4, numba.config.NUMBA_NUM_THREADS))
    start = time.perf_counter()
    data_dir, directory = _train_directory(args.data_dir), args.output_dir
    directory.mkdir(parents=True, exist_ok=True)
    chemistry = ChemistryCache(directory / "chemistry.sqlite")
    pipeline.console.log(f"Reading training metadata from {data_dir}; maximum four CPU threads")
    train = pd.read_parquet(data_dir / "train.parquet", columns=pipeline.TRAIN_COLUMNS,
                            read_dictionary=pipeline.CATEGORICAL_COLUMNS)
    row_vectors = pipeline._train_vectors(data_dir)
    sources = pipeline._cached_train_sources(data_dir, train)
    metadata_seconds = time.perf_counter() - start
    libraries = pd.read_parquet(data_dir / "train.parquet", columns=["ingest_lib"],
                                read_dictionary=["ingest_lib"])["ingest_lib"].to_numpy()
    test_like = pipeline._test_like(sources, libraries)  # held out as validation holds them out
    holdout, folds = pipeline._splits(sources, np.random.default_rng(pipeline.SEED), apart=test_like)
    _, first = np.unique(sources, return_index=True)
    answer_by_source = dict(zip(sources[first], train["normalized_smiles"].iloc[first].astype(str)))
    holdout_keys = {pipeline._canonical_identity(answer_by_source[source], chemistry) for source in holdout}
    scored_folds = []
    for fold in folds:
        selected = []
        for source in fold:
            if pipeline._canonical_identity(answer_by_source[source], chemistry) not in holdout_keys:
                selected.append(source)
            if len(selected) == args.queries_per_fold:
                break
        if not selected:
            raise RuntimeError("A CV fold has no queries after excluding holdout identities")
        scored_folds.append(np.asarray(selected, dtype=np.int64))
    all_queries = np.concatenate([holdout[:args.holdout_queries], *scored_folds])
    # A query used to evaluate one ranker fold must not enter the spectral
    # references used to construct another fold's fitting examples.
    forbidden_query_sources = np.unique(np.concatenate([holdout, test_like, *scored_folds]))
    fold_exclusions = [np.union1d(forbidden_query_sources, fold) for fold in folds]
    identities_started = time.perf_counter()
    identity_sources = _identity_sources(train, sources, [answer_by_source[source] for source in all_queries], chemistry)
    identities_seconds = time.perf_counter() - identities_started
    preparation = []

    def prepared(held_out, scored, config):
        started = time.perf_counter()
        fingerprint = _fingerprint(data_dir, sources, held_out, scored, config)
        path = directory / "features" / f"{fingerprint}.npz"
        cached = path.is_file()
        if cached:
            pipeline.console.log(f"Reusing feature cache {fingerprint[:12]}")
            result = FoldData.load(path)
        else:
            result = _prepare_fold(train, sources, held_out, scored, row_vectors, chemistry, identity_sources, config)
            result.save(path)
        preparation.append({"fingerprint": fingerprint, "cached": cached, "queries": len(scored),
                            "candidate_rows": len(result.labels), "seconds": time.perf_counter() - started, **config})
        return result

    experiments = []
    for parent_limit in dict.fromkeys(args.parent_limits or [args.parent_limit]):
        config = {"parent_limit": parent_limit, "direct_limit": pipeline.TOP_K, "modified": args.modified}
        datasets = [prepared(excluded, scored, config) for excluded, scored in zip(fold_exclusions, scored_folds)]
        fitting_started = time.perf_counter()
        result, penalties = _evaluate_cv(datasets, holdout_keys)
        result.update({"config": config, "analog_penalty": penalties[0], "sibling_penalty": penalties[1],
                       "fitting_seconds": time.perf_counter() - fitting_started})
        experiments.append(result)
        for method, measures in result["methods"].items():
            pipeline.console.log(f"Parents={parent_limit}, {method}: CV MRR@25={measures['all']['mrr_at_25']:.5f}")
        del datasets
    selected = max(experiments, key=lambda result: result["methods"][result["selected_method"]]["all"]["mrr_at_25"])
    config, method = selected["config"], selected["selected_method"]
    datasets = [prepared(excluded, scored, config) for excluded, scored in zip(fold_exclusions, scored_folds)]
    model = None
    if method in ("model", "model_tiebreak"):
        x, y, groups = _training_arrays(datasets, holdout_keys)
        model = CandidateRanker().fit(x, y, groups)
        model.metadata.update({"data_key": pipeline._store_key(data_dir), "code_key": pipeline._ranking_code_key(),
                               "fit_query_ids": np.unique(groups).tolist(),
                               "excluded_holdout_keys": sorted(holdout_keys), "retrieval": config,
                               "selected_cv_mrr": selected["methods"][method]["all"]["mrr_at_25"]})
        model.save(directory / "model.json")
    del datasets
    holdout_data = prepared(holdout, holdout[:args.holdout_queries], config)
    if method in ("model", "model_tiebreak"):
        probabilities = model.predict(holdout_data.features)
        final_ranks = (_ranks(holdout_data, holdout_data.heuristic_grid[0], probabilities)
                       if method == "model_tiebreak" else _ranks(holdout_data, probabilities))
    elif method == "heuristic":
        final_ranks = _ranks(holdout_data, holdout_data.heuristic_grid[
            PENALTIES.index((selected["analog_penalty"], selected["sibling_penalty"]))])
    else:
        final_ranks = holdout_data.legacy_ranks
    policy = {
        "schema_version": SCHEMA_VERSION, "method": method, **config,
        "analog_penalty": selected["analog_penalty"], "sibling_penalty": selected["sibling_penalty"],
        "model_path": "model.json", "data_key": pipeline._store_key(data_dir),
        "code_key": pipeline._ranking_code_key(),
        "queries_per_fold": args.queries_per_fold, "holdout_queries": args.holdout_queries,
        "seed": pipeline.SEED, "rdkit_version": rdkit.__version__,
        "selected_cv_mrr": selected["methods"][method]["all"]["mrr_at_25"],
    }
    if model is not None:
        policy["model_sha256"] = hashlib.sha256((directory / "model.json").read_bytes()).hexdigest()
    report = {
        "policy": policy, "experiments": experiments,
        "holdout_selected": _metrics(holdout_data, final_ranks),
        "holdout_legacy": _metrics(holdout_data, holdout_data.legacy_ranks),
        "elapsed_seconds": time.perf_counter() - start,
        "metadata_seconds": metadata_seconds, "identity_index_seconds": identities_seconds,
        "feature_preparation": preparation,
        "peak_memory_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "holdout_selection": "Final evaluation only; all holdout canonical query identities excluded from CV fitting and selection.",
        "cv_reference_sources_excluded": len(forbidden_query_sources),
        "cv_reference_note": "Every scored CV query source and its copies are excluded from all CV reference libraries, in addition to the original whole-fold exclusions.",
        "pool_recall_note": "Common expanded pool for rerankers and legacy reference; direct_only reports its restricted pool. Legacy uses its original smaller pool.",
        "direct_only_note": "Diagnostic only: direct-first ranking would miss answers requiring expansion.",
    }
    for name, document in (("report.json", report), ("policy.json", policy)):
        temporary = directory / f"{name}.tmp"
        temporary.write_text(json.dumps(document, indent=2) + "\n")
        temporary.replace(directory / name)
    chemistry.close()
    pipeline.console.log(f"Selected {method}; holdout MRR@25={report['holdout_selected']['all']['mrr_at_25']:.5f}")
    pipeline.console.log(f"Wrote {directory / 'report.json'} and {directory / 'policy.json'} in {report['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
