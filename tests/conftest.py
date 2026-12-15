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
    if "casmi26.pipeline" in sys.modules:
        monkeypatch.setattr(sys.modules["casmi26.pipeline"], "_STARTED", time.time())


@pytest.fixture(autouse=True)
def classic_rerank(monkeypatch):
    """main.ISOMER_RANKER reads a model from a dataset the tests do not mount: tests of the re-rank within formulas test
    the fused, fragment and simulator one, and tests of the ranker set it themselves (tests/test_isomer_ranker.py)"""
    if "casmi26.pipeline" in sys.modules:
        monkeypatch.setattr(sys.modules["casmi26.pipeline"], "ISOMER_RANKER", None)


@pytest.fixture(autouse=True, scope="session")
def no_lotus():
    """main.POOL_LOTUS reads LOTUS references from a dataset the tests do not mount: every test ranks the pool without
    them, the module fixtures too (tests/test_fpnet.py's rank it before any function fixture runs, so this one is the
    session's); tests of the references set what they read themselves (tests/test_lotus.py)"""
    from casmi26 import pipeline as main
    patch = pytest.MonkeyPatch()
    patch.setattr(main, "POOL_LOTUS", 0.0)
    yield
    patch.undo()


@pytest.fixture(autouse=True, scope="session")
def no_external():
    """main.EXTERNAL_LIBRARY reads public spectra from datasets the tests do not mount: every test, the module fixtures
    too, runs on train's library alone; tests of the external library set what they read themselves
    (tests/test_external_library.py)"""
    from casmi26 import pipeline as main
    patch = pytest.MonkeyPatch()
    patch.setattr(main, "EXTERNAL_LIBRARY", ())
    yield
    patch.undo()
