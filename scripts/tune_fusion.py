#!/usr/bin/env python3
"""Replays main's final guesses from a validation run's candidate dump under other settings, offline, in seconds.

A run validated with CANDIDATE_DUMP=True saves candidates.parquet beside its records: each scored molecule's library
matches (cosine, rank), best-documented PubChem structures (documentation and its parts) and pool structures (FPNet's
f.z, documentation, natural-product flag). `replay` rebuilds each molecule's guesses as main does - the PubChem list,
the pool list ranked by FPNet, their reciprocal-rank fusion and the placement after confident library matches - from
those features under any SETTINGS, and scores them by the answer's InChIKey14. The replay is checked against the run's
own reciprocal ranks (`agreement`), and a setting is judged by scripts/compare_mixture.py's predicted leaderboard
change; a setting chosen here is then validated on Kaggle like any other candidate.

Usage: python3 scripts/tune_fusion.py RUN_DIR [NAME=VALUE ...]
"""
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_mixture import SCOPES, WEIGHTS  # noqa: E402

TOP_K = 25


@dataclass(frozen=True)
class Settings:
    """main's constants the replay reads, at their values in main"""
    PUBCHEM_NP_BONUS: float = 5.0
    PUBCHEM_SEEN_PENALTY: float = 3.0
    PUBCHEM_BELOW: float = 0.7
    FPNET_WEIGHT: float = 1.0
    FPNET_OFFSET: float = 3.0
    FPNET_POP: float = 0.15
    FPNET_STANDARDIZED: int = 0
    FPNET_SEEN_PENALTY: float = 0.0
    FPNET_NATURAL: float = 0.0  # pool documentation a natural product gains (not in main yet)
    DOCUMENTED_WEIGHT: float = 1.0  # weight of the PubChem list's reciprocal rank in the fusion (1 in main)


def load(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The run's candidate dump and per-molecule records"""
    candidates = pd.read_parquet(run_dir / "candidates.parquet")
    records = pd.read_parquet(run_dir / "molecules.parquet")
    candidates["molecule_id"] = candidates["molecule_id"].astype(records["molecule"].dtype)
    return candidates, records


def _top(keys: np.ndarray, scores: np.ndarray, count: int = TOP_K) -> list[str]:
    """The `count` best-scoring distinct keys, ties in their order"""
    chosen = []
    for index in np.argsort(-scores, kind="stable"):
        if keys[index] not in chosen:
            chosen.append(keys[index])
            if len(chosen) == count:
                break
    return chosen


def guesses(groups: dict[str, pd.DataFrame], settings: Settings) -> list[str]:
    """One molecule's guessed InChIKey14s, best first, from its candidates by source, as main builds them"""
    pubchem, pool, library = (groups.get(source) for source in ("pubchem", "pool", "library"))
    documented = []
    if pubchem is not None and len(pubchem):
        documentation = (pubchem["cited"].to_numpy() + settings.PUBCHEM_NP_BONUS * pubchem["natural"].to_numpy()
                         - settings.PUBCHEM_SEEN_PENALTY * pubchem["seen"].to_numpy())
        documented = _top(pubchem["key"].to_numpy(), documentation)
    fingerprinted = []
    if pool is not None and len(pool):
        scores = pool["fz"].to_numpy(np.float64)
        if settings.FPNET_STANDARDIZED and len(scores) > 1:
            best = np.sort(scores)[-settings.FPNET_STANDARDIZED:]
            scores = (scores - best.mean()) / max(best.std(), 1e-6)
        scores = scores + settings.FPNET_POP * (pool["documentation"].to_numpy()
                                                + settings.FPNET_NATURAL * pool["natural"].to_numpy())
        scores = scores - settings.FPNET_SEEN_PENALTY * pool["seen"].to_numpy()
        fingerprinted = _top(pool["key"].to_numpy(), scores)
    fused = {}
    for weight, ranked in ((settings.DOCUMENTED_WEIGHT, documented), (settings.FPNET_WEIGHT, fingerprinted)):
        for rank, key in enumerate(ranked, 1):
            fused[key] = fused.get(key, 0.0) + weight / (settings.FPNET_OFFSET + rank)
    fused = sorted(fused, key=lambda key: -fused[key])[:TOP_K]
    lead, rest = [], []
    if library is not None:
        for key, cosine, held in library.sort_values("rank")[["key", "cosine", "held"]].itertuples(index=False):
            (lead if held and cosine >= settings.PUBCHEM_BELOW else rest).append(key)
    placed = []
    for key in lead + fused + rest:
        if key not in placed:
            placed.append(key)
    return placed[:TOP_K]


def replay(candidates: pd.DataFrame, records: pd.DataFrame, settings: Settings) -> pd.Series:
    """Each record's reciprocal rank under `settings`, by the record's (split, molecule)"""
    ranks = {}
    answers = records.set_index(["split", "molecule"])["inchikey14"]
    for (split, molecule), molecule_candidates in candidates.groupby(["split", "molecule_id"], sort=False):
        guessed = guesses(dict(tuple(molecule_candidates.groupby("source"))), settings)
        answer = answers.get((split, molecule))
        ranks[(split, molecule)] = 1.0 / (guessed.index(answer) + 1) if answer in guessed else 0.0
    return pd.Series(ranks).reindex(answers.index, fill_value=0.0)


def mixture(ranks: pd.Series) -> float:
    """compare_mixture's weighted sum of each scope's MRR@25"""
    splits = ranks.index.get_level_values(0)
    return sum(weight * ranks[np.isin(splits, SCOPES[scope])].mean() for scope, weight in WEIGHTS.items())


def agreement(ranks: pd.Series, records: pd.DataFrame) -> float:
    """The share of molecules whose replayed reciprocal rank is the run's own"""
    own = records.set_index(["split", "molecule"])["reciprocal_rank"]
    return float(np.isclose(ranks.reindex(own.index).to_numpy(), own.to_numpy()).mean())


def main(argv: list[str]) -> int:
    run_dir, overrides = Path(argv[0]), dict(argument.split("=", 1) for argument in argv[1:])
    candidates, records = load(run_dir)
    base = Settings()
    tuned = replace(base, **{name: type(getattr(base, name))(value) for name, value in overrides.items()})
    for label, settings in (("base", base), ("tuned", tuned)):
        ranks = replay(candidates, records, settings)
        by_split = ranks.groupby(level=0).mean()
        print(f"{label}: mixture {mixture(ranks):.4f}  " + "  ".join(f"{split} {score:.4f}" for split, score
                                                                       in by_split.items())
              + f"  agreement with the run {agreement(ranks, records):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
