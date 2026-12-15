#!/usr/bin/env python3
"""Collects a finished validation kernel's records into runs/ when the local process that pushed it is gone.

Usage: python3 scripts/validation/collect_kernel.py OWNER/KERNEL STAMP LABEL [LABEL ...]
STAMP names the runs (the UTC time it was pushed, as 20261105T025300Z: it decides which `revisions` the records pass).
A label of scripts/validation/board_ledger.py takes its settings as its overrides, which verify_report matches runs by.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board_ledger as ledger  # noqa: E402
import validate_on_kaggle as validate  # noqa: E402


def main() -> int:
    kernel, stamp, *labels = sys.argv[1:]
    notes = {label: {"source": "working tree", "overrides": ledger.SETTINGS.get(label, {})} for label in labels}
    with tempfile.TemporaryDirectory() as output:
        validate.download(kernel, Path(output))
        collected, missing = validate.collect(Path(output), validate.RUNS_DIR, stamp, notes)
    print("Saved", *collected, sep="\n  ")
    if missing:
        print("No record of", ", ".join(missing))
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
