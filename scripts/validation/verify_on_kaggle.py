#!/usr/bin/env python3
"""Runs configurations of scripts/validation/board_ledger.py on Kaggle through scripts/validation/validate_on_kaggle.py, reading the
simulator scores the fill kernel left.

Usage: python3 scripts/validation/verify_on_kaggle.py [--kernel K] [--caches-from K] [--missing] [LABEL[:NAME=VALUE,...] ...]
A label of the ledger takes its settings, others (with NAME=VALUE) stand on the working tree's defaults. With --missing
a run covers only the registered splits its label lacks, which is what adding a dataset costs: its own molecules. No
labels means every label of the ledger.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board_ledger as ledger  # noqa: E402
import validate_on_kaggle  # noqa: E402
import verify_report as report  # noqa: E402

KERNEL = "turhantas/casmi26-verify-a"
FILL = "turhantas/casmi26-verify-fa,turhantas/casmi26-verify-fb"


def run_of(argument: str) -> validate_on_kaggle.Run:
    """The Run of a ledger label, or of LABEL:NAME=VALUE,... on the working tree's defaults; tuples survive here, which
    validate_on_kaggle's command line could not carry"""
    label, _, extra = argument.partition(":")
    every = [split for spec in report.REGISTRY["sets"].values() for split in spec["splits"]]
    settings = {"VALIDATION_SPLITS": "|".join(every), "VALIDATION_PROCESSES": 4}
    settings |= ledger.SETTINGS.get(label, ledger.SIMULATED)
    settings |= validate_on_kaggle.parse_run(f"{label}:{extra}").settings if extra else {}
    return validate_on_kaggle.Run(label, None, settings)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--kernel", default=KERNEL)
    parser.add_argument("--caches-from", default=FILL)
    parser.add_argument("--simulators", action="store_true", help="on the GPU, simulating what the cache lacks")
    parser.add_argument("--gpu", action="store_true", help="on the GPU, for FPNet logits the caches lack")
    parser.add_argument("--missing", action="store_true", help="only the registered splits each label has no record of")
    parser.add_argument("labels", nargs="*")
    args = parser.parse_args()
    labels = args.labels or list(ledger.SETTINGS)
    runs = []
    for label in labels:
        run = run_of(label)
        if args.missing:
            splits = report.missing_splits(run.label, run.settings["VALIDATION_SPLITS"].split("|"))
            if not splits:
                continue
            run.settings["VALIDATION_SPLITS"] = "|".join(splits)
        runs.append(run)
    if not runs:
        print("Every label has a record of every registered split")
        return 0
    print("\n".join(f"{run.label}: {run.settings['VALIDATION_SPLITS']}" for run in runs), flush=True)
    arguments = ["--kernel", args.kernel, "--caches-from", args.caches_from, "--simulators" if args.simulators else "--image"]
    if args.gpu:
        arguments.append("--gpu")
    return validate_on_kaggle.main(arguments, runs)


if __name__ == "__main__":
    raise SystemExit(main())
