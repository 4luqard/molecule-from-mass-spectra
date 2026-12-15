#!/usr/bin/env python3
"""Replays main's final guesses from a validation run's candidate dump under other settings, offline, in seconds.

A run validated with CANDIDATE_DUMP=True saves candidates.parquet beside its records: each scored molecule's library
matches (cosine, rank), best-documented PubChem structures (documentation and its parts) and pool structures (FPNet's
f.z, documentation, natural-product flag, whether the library holds it unmatched). `replay` rebuilds each molecule's
guesses as main does - the PubChem list, the pool list ranked by FPNet, their reciprocal-rank fusion and the placement
after confident library matches - from those features under any Settings, and scores them by the answer's
InChIKey14s (its stored and its scorer key, as the identity folds list them). The replay is checked against the run's
own reciprocal ranks (`agreement`), and a setting is judged by compare_mixture's weights; a setting chosen here is then
validated on Kaggle like any other candidate.

Usage: python3 scripts/validation/tune_fusion.py RUN_DIR [NAME=VALUE ...]
"""
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_mixture import SCOPES, WEIGHTS  # noqa: E402

TOP_K = 25
REPO_ROOT = Path(__file__).resolve().parents[2]
STRUCTURES = REPO_ROOT / "data" / "external" / "casmi26-identity-disjoint-validation-folds" / "structures.parquet"


@dataclass(frozen=True)
class Settings:
    """main's constants the replay reads, at their values in main"""
    PUBCHEM_NP_BONUS: float = 5.0
    PUBCHEM_SEEN_PENALTY: float = 3.0
    PUBCHEM_BELOW: float = 0.7
    FPNET_WEIGHT: float = 2.0
    FPNET_OFFSET: float = 3.0
    FPNET_POP: float = 0.15
    FPNET_STANDARDIZED: int = 0
    FPNET_SEEN_PENALTY: float = 0.0
    FPNET_NATURAL: float = 0.0  # pool documentation a natural product gains (not in main yet)
    DOCUMENTED_WEIGHT: float = 1.0  # weight of the PubChem list's reciprocal rank in the fusion (1 in main)
    PUBCHEM_FPNET_WEIGHT: float = 0.0
    CONSENSUS_BELOW: float = 0.7  # cosine from which a held library match leads, if the fused list agrees
    CONSENSUS_TOP: int = 0  # fused rank within which it must already be to lead; 0 leads none (main today)
    PUBCHEM_FPNET_POP: float = 0.15


@dataclass
class Molecule:
    """One scored molecule's candidates by source, as arrays, and its answer's keys"""
    split: str
    molecule: int
    answers: set
    pubchem: dict | None
    pool: dict | None
    library: dict | None
    pubchem_fp: dict | None = None  # the PubChem tier's structures with their f.z, from a PUBCHEM_FPNET dump


def load(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The run's candidate dump and per-molecule records"""
    candidates = pd.read_parquet(run_dir / "candidates.parquet")
    records = pd.read_parquet(run_dir / "molecules.parquet")
    candidates["molecule_id"] = candidates["molecule_id"].astype(records["molecule"].dtype)
    return candidates, records


def aliases() -> dict[str, set]:
    """Each train InChIKey14's identity: its stored key and its scorer (tautomer-canonical) key"""
    structures = pd.read_parquet(STRUCTURES, columns=["inchikey14", "scorer_key"])
    found = {}
    for stored, scorer in zip(structures["inchikey14"], structures["scorer_key"]):
        found.setdefault(stored, {stored}).add(scorer)
        found.setdefault(scorer, {scorer}).add(stored)
    return found


def prepare(candidates: pd.DataFrame, records: pd.DataFrame) -> list[Molecule]:
    """Every record's Molecule, candidates in arrays (None for a source the dump lacks for it)"""
    keys = aliases()
    columns = {"pubchem": ["key", "cited", "natural", "seen"], "pool": ["key", "fz", "documentation", "natural", "seen"],
               "library": ["key", "cosine", "held", "rank"], "pubchem_fp": ["key", "fz", "cited", "natural", "seen"]}
    grouped = {}
    for source, frame in candidates.groupby("source"):
        if source == "library":
            frame = frame.sort_values(["split", "molecule_id", "rank"])
        grouped[source] = {molecule: rows for molecule, rows in frame.groupby(["split", "molecule_id"], sort=False)}
    molecules = []
    for split, molecule, answer in records[["split", "molecule", "inchikey14"]].itertuples(index=False):
        arrays = {}
        for source, names in columns.items():
            rows = grouped.get(source, {}).get((split, molecule))
            arrays[source] = None if rows is None else {
                name: rows[name].to_numpy() if name == "key" else rows[name].to_numpy(float) for name in names}
        molecules.append(Molecule(split, molecule, keys.get(answer, {answer}), arrays["pubchem"], arrays["pool"],
                                  arrays["library"], arrays["pubchem_fp"]))
    return molecules


def _top(keys: np.ndarray, scores: np.ndarray, count: int = TOP_K) -> list[str]:
    """The `count` best-scoring distinct keys, ties in their order"""
    ordered = keys[np.argsort(-scores, kind="stable")]
    _, first = np.unique(ordered, return_index=True)
    return list(ordered[np.sort(first)][:count])


def guesses(molecule: Molecule, settings: Settings) -> list[str]:
    """The molecule's guessed InChIKey14s, best first, as main builds them"""
    documented, fingerprinted = [], []
    if molecule.pubchem is not None:
        p = molecule.pubchem
        documented = _top(p["key"], p["cited"] + settings.PUBCHEM_NP_BONUS * p["natural"]
                          - settings.PUBCHEM_SEEN_PENALTY * p["seen"])
    if molecule.pool is not None:
        p = molecule.pool
        scores = p["fz"].copy()
        if settings.FPNET_STANDARDIZED and len(scores) > 1:
            best = np.sort(scores)[-settings.FPNET_STANDARDIZED:]
            scores = (scores - best.mean()) / max(best.std(), 1e-6)
        scores += settings.FPNET_POP * (p["documentation"] + settings.FPNET_NATURAL * p["natural"])
        scores -= settings.FPNET_SEEN_PENALTY * p["seen"]
        fingerprinted = _top(p["key"], scores)
    tiered = []
    if molecule.pubchem_fp is not None and settings.PUBCHEM_FPNET_WEIGHT:
        p = molecule.pubchem_fp
        best = np.sort(p["fz"])[-60:]
        tiered = _top(p["key"], (p["fz"] - best.mean()) / max(best.std(), 1e-6) + settings.PUBCHEM_FPNET_POP * (
            p["cited"] + settings.PUBCHEM_NP_BONUS * p["natural"] - settings.PUBCHEM_SEEN_PENALTY * p["seen"]))
    fused = {}
    for weight, ranked in ((settings.DOCUMENTED_WEIGHT, documented), (settings.FPNET_WEIGHT, fingerprinted),
                           (settings.PUBCHEM_FPNET_WEIGHT, tiered)):
        for rank, key in enumerate(ranked, 1):
            fused[key] = fused.get(key, 0.0) + weight / (settings.FPNET_OFFSET + rank)
    fused = sorted(fused, key=lambda key: -fused[key])[:TOP_K]
    lead, rest = [], []
    if molecule.library is not None:
        library = molecule.library
        confident = (library["held"] > 0) & (library["cosine"] >= settings.PUBCHEM_BELOW)
        lead, rest = list(library["key"][confident]), list(library["key"][~confident])
        if settings.CONSENSUS_TOP:
            agreed = set(fused[:settings.CONSENSUS_TOP])
            lead += [key for key, cosine, held in zip(library["key"], library["cosine"], library["held"])
                     if held > 0 and cosine >= settings.CONSENSUS_BELOW and key in agreed and key not in lead]
    return list(dict.fromkeys(lead + fused + rest))[:TOP_K]


def replay(molecules: list[Molecule], settings: Settings) -> pd.Series:
    """Each molecule's reciprocal rank under `settings`, by (split, molecule)"""
    ranks = {}
    for molecule in molecules:
        hits = [rank for rank, key in enumerate(guesses(molecule, settings), 1) if key in molecule.answers]
        ranks[(molecule.split, molecule.molecule)] = 1.0 / hits[0] if hits else 0.0
    return pd.Series(ranks)


def mixture(ranks: pd.Series) -> float:
    """compare_mixture's weighted sum of each scope's MRR@25"""
    splits = ranks.index.get_level_values(0)
    return sum(weight * ranks[np.isin(splits, SCOPES[scope])].mean() for scope, weight in WEIGHTS.items())


def agreement(ranks: pd.Series, records: pd.DataFrame) -> float:
    """The share of molecules whose replayed reciprocal rank is the run's own"""
    own = records.set_index(["split", "molecule"])["reciprocal_rank"]
    return float(np.isclose(ranks.reindex(own.index).to_numpy(), own.to_numpy()).mean())


def summary(label: str, ranks: pd.Series, records: pd.DataFrame | None = None) -> str:
    """One line: the mixture, each split's MRR@25 and, given the run's records, the agreement with them"""
    by_split = ranks.groupby(level=0).mean()
    line = f"{label}: mixture {mixture(ranks):.4f}  " + "  ".join(f"{s} {v:.4f}" for s, v in by_split.items())
    return line + (f"  agreement {agreement(ranks, records):.3f}" if records is not None else "")


def main(argv: list[str]) -> int:
    run_dir, overrides = Path(argv[0]), dict(argument.split("=", 1) for argument in argv[1:])
    candidates, records = load(run_dir)
    molecules = prepare(candidates, records)
    base = Settings()
    tuned = replace(base, **{name: type(getattr(base, name))(value) for name, value in overrides.items()})
    print(summary("base", replay(molecules, base), records))
    print(summary("tuned", replay(molecules, tuned), records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
