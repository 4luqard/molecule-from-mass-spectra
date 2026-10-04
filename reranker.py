"""Candidate-level ranking and cached chemistry shared by local and Kaggle runs.

Spectral retrieval supplies evidence, not an ordering of analog siblings. This
module keeps that evidence until all generated structures have been merged by
the competition's identity, then scores the candidates together.
"""

import json
import math
import sqlite3
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import rdkit
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize


SCHEMA_VERSION = 1
MODIFICATIONS = (
    "methyl", "hydroxy", "amino", "methoxy", "acetyl", "carboxy", "formyl", "ethyl", "prenyl",
    "chloro", "bromo", "fluoro", "sulfo", "phospho", "hexosyl", "sulfanyl", "nitro", "cyano",
)
FEATURE_NAMES = (
    "direct_score", "direct_available", "best_parent_score", "second_parent_score", "log_parent_count",
    "best_analog_score", "analog_available", "log_sibling_count", "modification_sign", "site_atomic_num",
    "site_aromatic", "site_degree", "site_hetero_neighbors", "abs_mass_error_ppm", "adduct_match",
    "mean_query_score", "modified_score", "modified_available",
    *(f"modification_{name}" for name in MODIFICATIONS),
)
FEAT = FEATURE_NAMES
_canonicalizer = rdMolStandardize.TautomerEnumerator()


@dataclass(frozen=True, slots=True)
class Evidence:
    """A direct match or one parent/transformation/site supporting a candidate."""

    parent_key: str
    score: float
    direct: bool = False
    modification: str = "none"
    sign: int = 0
    sibling_count: int = 1
    site_atomic_num: int = 0
    site_aromatic: bool = False
    site_degree: int = 0
    site_hetero_neighbors: int = 0
    mass_error_ppm: float = 0.0
    adduct_match: bool = False
    mean_score: float = 0.0
    modified_score: float = 0.0
    modified_available: bool = False


@dataclass(slots=True)
class Candidate:
    """One metric-canonical structure and every path that generated it."""

    smiles: str
    key: str
    evidence: list[Evidence] = field(default_factory=list)


@lru_cache(maxsize=65_536)
def canonical_key(smiles: str) -> str | None:
    """Return precisely the metric's tautomer-canonical InChIKey14 identity.

    RDKit 2026.03.3 must be installed by the pipeline, as for metric.py. The
    bounded memory memo is supplemented by ChemistryCache across runs.
    """
    if not isinstance(smiles, str):
        return None
    try:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        key = Chem.MolToInchiKey(_canonicalizer.Canonicalize(molecule))
        return key[:14] or None
    except (ValueError, RuntimeError, TypeError):
        return None


class ChemistryCache:
    """Small JSON records on disk, isolated by schema and RDKit release.

    Passing None uses a bounded in-memory cache. Disk writes are committed in
    batches and on close; the context manager guarantees the final flush.
    """

    def __init__(self, path: Path | None = None):
        self._memory: OrderedDict[tuple[str, str], object] = OrderedDict()
        self._pending = 0
        self._connection = None
        if path is not None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._connection = sqlite3.connect(path)
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA cache_size=-2048")
            self._connection.execute(
                "CREATE TABLE IF NOT EXISTS chemistry ("
                "schema_version INTEGER, rdkit_version TEXT, namespace TEXT, key TEXT, value TEXT, "
                "PRIMARY KEY (schema_version, rdkit_version, namespace, key)) WITHOUT ROWID"
            )
            self._connection.commit()

    def get(self, namespace: str, key: str):
        """Read a JSON value, or None when this chemistry version has no entry."""
        if self._connection is None:
            address = (namespace, key)
            value = self._memory.get(address)
            if address in self._memory:
                self._memory.move_to_end(address)
            return value
        row = self._connection.execute(
            "SELECT value FROM chemistry WHERE schema_version=? AND rdkit_version=? AND namespace=? AND key=?",
            (SCHEMA_VERSION, rdkit.__version__, namespace, key),
        ).fetchone()
        return json.loads(row[0]) if row is not None else None

    def put(self, namespace: str, key: str, value) -> None:
        """Store canonical identities or analog payloads without unbounded RAM."""
        if self._connection is None:
            address = (namespace, key)
            self._memory[address] = value
            self._memory.move_to_end(address)
            if len(self._memory) > 16_384:
                self._memory.popitem(last=False)
            return
        self._connection.execute(
            "INSERT OR REPLACE INTO chemistry VALUES (?, ?, ?, ?, ?)",
            (SCHEMA_VERSION, rdkit.__version__, namespace, key, json.dumps(value, separators=(",", ":"))),
        )
        self._pending += 1
        if self._pending >= 256:
            self.flush()

    def flush(self) -> None:
        if self._connection is not None:
            self._connection.commit()
            self._pending = 0

    def close(self) -> None:
        if self._connection is not None:
            self.flush()
            self._connection.close()
            self._connection = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _evidence_order(evidence: Evidence):
    """Choose metadata without depending on library or atom enumeration order."""
    return (
        -evidence.score, evidence.parent_key, evidence.modification, evidence.sign,
        evidence.sibling_count, evidence.site_atomic_num, evidence.site_aromatic,
        evidence.site_degree, evidence.site_hetero_neighbors, abs(evidence.mass_error_ppm),
        -int(evidence.adduct_match), -evidence.mean_score, -evidence.modified_score,
    )


def candidate_features(candidates: list[Candidate]) -> np.ndarray:
    """Aggregate support once per parent and retain the best analog's site.

    Missing direct or modified spectral evidence has an explicit flag. Repeated
    spectra or paths from one parent never inflate the distinct-parent count.
    The site features are chemical priors, not candidate fragmentation scores.
    """
    features = np.zeros((len(candidates), len(FEATURE_NAMES)), dtype=np.float32)
    for index, candidate in enumerate(candidates):
        if not candidate.evidence:
            continue
        parents = {}
        for evidence in candidate.evidence:
            parents[evidence.parent_key] = max(parents.get(evidence.parent_key, -math.inf), evidence.score)
        parent_scores = sorted(parents.values(), reverse=True)
        direct = [evidence for evidence in candidate.evidence if evidence.direct]
        analogs = [evidence for evidence in candidate.evidence if not evidence.direct]
        best = min(candidate.evidence, key=_evidence_order)
        analog = min(analogs, key=_evidence_order) if analogs else None
        modified = [evidence.modified_score for evidence in candidate.evidence if evidence.modified_available]
        features[index, :18] = (
            max((evidence.score for evidence in direct), default=0.0), bool(direct), parent_scores[0],
            parent_scores[1] if len(parent_scores) > 1 else 0.0, math.log1p(len(parents)),
            analog.score if analog else 0.0, bool(analog), math.log(max(1, analog.sibling_count)) if analog else 0.0,
            analog.sign if analog else 0, analog.site_atomic_num if analog else 0,
            analog.site_aromatic if analog else False, analog.site_degree if analog else 0,
            analog.site_hetero_neighbors if analog else 0, abs(best.mass_error_ppm),
            any(evidence.adduct_match for evidence in candidate.evidence),
            max(evidence.mean_score for evidence in candidate.evidence), max(modified, default=0.0), bool(modified),
        )
        if analog and analog.modification in MODIFICATIONS:
            features[index, 18 + MODIFICATIONS.index(analog.modification)] = 1.0
    return features


def heuristic_scores(
    candidates: list[Candidate], analog_penalty: float = 0.1, sibling_penalty: float = 0.05,
    modified: bool = False,
) -> np.ndarray:
    """Best supporting score, with tuned penalties for analog uncertainty.

    These are ranking scores, not probabilities. Modified cosine can replace
    ordinary cosine when available; it cannot order siblings from one parent.
    """
    scores = np.full(len(candidates), -np.inf, dtype=np.float32)
    for index, candidate in enumerate(candidates):
        for evidence in candidate.evidence:
            score = evidence.modified_score if modified and evidence.modified_available else evidence.score
            if not evidence.direct:
                score -= analog_penalty + sibling_penalty * math.log(max(1, evidence.sibling_count))
            scores[index] = max(scores[index], score)
    return scores


def rank_candidates(
    candidates: list[Candidate], model=None, limit: int = 25, analog_penalty: float = 0.1,
    sibling_penalty: float = 0.05, modified: bool = False, model_tiebreak: bool = False,
) -> list[Candidate]:
    """Rank the complete merged pool before applying the submission limit.

    In model_tiebreak mode, unpenalized spectral evidence remains the primary
    score. The classifier orders only candidates with equal primary scores,
    including siblings inheriting the same parent spectrum.
    """
    if model_tiebreak and model is None:
        raise ValueError("Model tie breaking requires a fitted candidate ranker")
    if not candidates or limit <= 0:
        return []
    if model_tiebreak:
        scores = heuristic_scores(candidates, 0.0, 0.0, modified)
        learned = model.predict(candidate_features(candidates))
        order = sorted(range(len(candidates)), key=lambda index: (
            -float(scores[index]), -float(learned[index]), candidates[index].key, candidates[index].smiles,
        ))
        return [candidates[index] for index in order[:limit]]
    scores = model.predict(candidate_features(candidates)) if model is not None else heuristic_scores(
        candidates, analog_penalty, sibling_penalty, modified,
    )
    order = sorted(range(len(candidates)), key=lambda index: (-float(scores[index]), candidates[index].key, candidates[index].smiles))
    return [candidates[index] for index in order[:limit]]


def _query_weights(groups: np.ndarray) -> np.ndarray:
    """Give each query equal total weight, normalized to a mean row weight of one."""
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return (len(groups) / (len(counts) * counts[inverse])).astype(np.float32)


def _query_indices(groups: np.ndarray) -> list[np.ndarray]:
    _, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(inverse[order])) + 1)


def _mrr(labels: np.ndarray, predictions: np.ndarray, queries: list[np.ndarray]) -> float:
    total = 0.0
    for indices in queries:
        ranked = indices[np.argsort(-predictions[indices], kind="stable")[:25]]
        hits = np.flatnonzero(labels[ranked] > 0)
        if len(hits):
            total += 1.0 / (hits[0] + 1)
    return total / len(queries) if queries else 0.0


class CandidateRanker:
    """Small deterministic CPU classifier selected by validation MRR@25.

    Caller supplies disjoint query partitions and orders rows within queries by
    canonical key, which makes validation ties agree with rank_candidates.
    LightGBM imports lazily so heuristic-only runs need no model dependency.
    """

    def __init__(
        self, n_estimators: int = 200, max_depth: int = 4, num_threads: int = 4,
        seed: int = 13, learning_rate: float = 0.05, min_data_in_leaf: int = 20,
    ):
        self.config = dict(
            n_estimators=n_estimators, max_depth=max_depth, num_threads=num_threads,
            seed=seed, learning_rate=learning_rate, min_data_in_leaf=min_data_in_leaf,
        )
        self.model = None
        self.metadata = {}

    def fit(self, X, y, groups, validation=None):
        """Fit binary correctness labels, with optional (X, y, groups) validation."""
        import lightgbm as lgb

        X, y, groups = np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32), np.asarray(groups)
        if X.ndim != 2 or X.shape != (len(y), len(FEATURE_NAMES)) or len(groups) != len(y):
            raise ValueError("Features, labels and query groups must have matching rows and the current feature schema")
        if set(np.unique(y)) != {0.0, 1.0}:
            raise ValueError("Training requires both correct and incorrect candidates")
        parameters = {
            "objective": "binary", "metric": "None", "verbosity": -1, "deterministic": True,
            "force_col_wise": True, "num_leaves": 2 ** self.config["max_depth"],
            **{key: value for key, value in self.config.items() if key != "n_estimators"},
        }
        train = lgb.Dataset(X, label=y, weight=_query_weights(groups), feature_name=list(FEATURE_NAMES))
        valid_sets, callback, metric = None, [], None
        if validation is not None:
            valid_X, valid_y, valid_groups = validation
            valid_X, valid_y, valid_groups = (
                np.asarray(valid_X, dtype=np.float32), np.asarray(valid_y, dtype=np.float32), np.asarray(valid_groups),
            )
            if valid_X.shape != (len(valid_y), len(FEATURE_NAMES)) or len(valid_groups) != len(valid_y) or not len(valid_y):
                raise ValueError("Validation needs nonempty features, labels and query groups with matching rows")
            if np.intersect1d(groups, valid_groups).size:
                raise ValueError("Fitting and validation query groups must be disjoint")
            valid_sets = [lgb.Dataset(
                valid_X, label=valid_y, weight=_query_weights(valid_groups), reference=train, feature_name=list(FEATURE_NAMES),
            )]
            queries = _query_indices(valid_groups)

            def metric(predictions, _):
                return "mrr_at_25", _mrr(valid_y, predictions, queries), True

            callback = [lgb.early_stopping(20, first_metric_only=True, verbose=False)]
        self.model = lgb.train(
            parameters, train, num_boost_round=self.config["n_estimators"], valid_sets=valid_sets,
            valid_names=["validation"] if valid_sets else None, feval=metric, callbacks=callback,
        )
        return self

    def predict(self, X) -> np.ndarray:
        """Correctness probabilities, one for each candidate feature row."""
        if self.model is None:
            raise ValueError("Fit or load a candidate ranker before prediction")
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != len(FEATURE_NAMES):
            raise ValueError("Prediction features do not match the current feature schema")
        if not len(X):
            return np.empty(0, dtype=np.float32)
        return np.asarray(self.model.predict(X, num_threads=self.config["num_threads"]), dtype=np.float32)

    def save(self, path: Path) -> None:
        """Write a portable JSON manifest and native LightGBM model string."""
        if self.model is None:
            raise ValueError("Fit or load a candidate ranker before saving")
        payload = {
            "schema_version": SCHEMA_VERSION, "rdkit_version": rdkit.__version__, "features": FEATURE_NAMES,
            "config": self.config, "metadata": self.metadata, "model": self.model.model_to_string(),
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path):
        """Reject stale feature or chemistry versions instead of silently reusing them."""
        import lightgbm as lgb

        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload["schema_version"] != SCHEMA_VERSION or tuple(payload["features"]) != FEATURE_NAMES:
            raise ValueError("Candidate ranker has an incompatible feature schema; fit it again")
        if payload["rdkit_version"] != rdkit.__version__:
            raise ValueError("Candidate ranker uses another RDKit version; fit it again with the metric's pinned release")
        ranker = cls(**payload["config"])
        ranker.model = lgb.Booster(model_str=payload["model"])
        ranker.metadata = payload.get("metadata", {})
        return ranker
