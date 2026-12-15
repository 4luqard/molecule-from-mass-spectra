#!/usr/bin/env python3
"""Validates one version of pipeline.py on Kaggle: main._validate over the competition's train, saved to runs/<label>/.

scripts/validation/validate_on_kaggle.py stages this file as driver.py beside code/<label>/, the version's modules, and the
train sources main._cached_train_sources caches locally, then runs it once per version, each in its own process.

Usage (on Kaggle): python driver.py LABEL SETTINGS_JSON
"""
import importlib
import io
import json
import lzma
import sys
from pathlib import Path

RAW = Path("/tmp/raw")  # the competition's files linked where main expects data/raw/; its store goes to /tmp/cache/
SOURCES = Path("train_sources.npy.xz")
PROCESSES = 1  # splits scored at once unless a run sets main.VALIDATION_PROCESSES: four on the GPU box took 64 min, one 7


def apply_settings(settings: dict) -> None:
    """Sets each "NAME" of main, or "module.NAME" of a module, to its value.

    Raises:
        AttributeError: If the module has no such constant, which a typo
            would otherwise leave silently unset.
    """
    for name, value in settings.items():
        module_name, _, constant = name.rpartition(".")
        module = importlib.import_module("casmi26.pipeline" if module_name in ("", "main") else f"casmi26.{module_name}")
        if not hasattr(module, constant):
            raise AttributeError(f"{name}: {module.__name__} has no {constant} to set")
        setattr(module, constant, value)


def run(label: str, settings: dict) -> None:
    """main._validate of the version on sys.path, with `settings` applied, its record saved to runs/<label>/."""
    RAW.mkdir(parents=True, exist_ok=True)
    data = next(Path("/kaggle/input").rglob("train.parquet")).parent
    for name in ("train.parquet", "test.parquet"):
        if not (RAW / name).exists():
            (RAW / name).symlink_to(data / name)
    import numpy as np
    import pandas as pd

    from casmi26 import pipeline as main

    if hasattr(main, "VALIDATION_PROCESSES"):  # versions before it scored the splits in turn
        main.VALIDATION_PROCESSES = PROCESSES
    apply_settings(settings)
    sources = np.load(io.BytesIO(lzma.decompress(SOURCES.read_bytes())))
    main._cached_train_sources = lambda data_dir, train: sources  # the copy groups cached locally
    train = pd.read_parquet(RAW / "train.parquet", columns=main.TRAIN_COLUMNS,
                            read_dictionary=main.CATEGORICAL_COLUMNS)
    main._validate(RAW, train, Path("runs") / label)


if __name__ == "__main__":  # main._score's spawned metric workers import this file again
    sys.path.insert(0, str(Path("code", sys.argv[1]).resolve()))
    run(sys.argv[1], json.loads(sys.argv[2]))
