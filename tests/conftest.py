"""Shared test setup: each test starts main's clock afresh, so that its time guards (FPNET_FRAGMENT_UNTIL,
ANALOG_MODIFIED_UNTIL, PUBCHEM_DOCUMENTED_UNTIL, PUBCHEM_FPNET_UNTIL), which count from main's import, never fire because
a long session ran before the test; tests of a guard set its threshold themselves."""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True)
def fresh_clock(monkeypatch):
    if "main" in sys.modules:
        monkeypatch.setattr(sys.modules["main"], "_STARTED", time.time())


@pytest.fixture(autouse=True)
def classic_rerank(monkeypatch):
    """main.ISOMER_RANKER reads a model from a dataset the tests do not mount: tests of the re-rank within formulas test
    the fused, fragment and simulator one, and tests of the ranker set it themselves (tests/test_isomer_ranker.py)"""
    if "main" in sys.modules:
        monkeypatch.setattr(sys.modules["main"], "ISOMER_RANKER", None)
