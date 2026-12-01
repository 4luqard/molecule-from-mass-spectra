"""Shared test setup: each test starts main's clock afresh, so that its time guards (FPNET_FRAGMENT_UNTIL,
ANALOG_MODIFIED_UNTIL, PUBCHEM_DOCUMENTED_UNTIL, PUBCHEM_FPNET_UNTIL), which count from main's import, never fire because
a long session ran before the test; tests of a guard set its threshold themselves.

A test may take TEST_SECONDS at most, its setup, call and teardown together, or it fails. numba compiles a kernel at its
first call in a process, which would charge whichever test calls it first with the compiling (formula_scoring's listing
kernel alone takes some 20 s): so a module whose tests call kernels defines warm_up(), which runs here once, before the
first test, compiling them."""
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TEST_SECONDS = float(os.environ.get("TEST_SECONDS", "10"))  # the most a test may take; 0 lifts the limit
_PHASES = pytest.StashKey[dict]()  # a test's seconds by phase: setup, call, teardown
_SETTLED = pytest.StashKey[bool]()  # whether a test already failed or was skipped, for its time or otherwise
_WARMED = pytest.StashKey[tuple]()  # the warm-ups run and their seconds


def pytest_collection_finish(session):
    """Runs the warm_up() of each collected test module, each distinct one once, before any test is timed"""
    if session.config.option.collectonly or not session.items:
        return
    warm_ups = {}  # each distinct warm_up, with the modules it serves
    for item in session.items:
        warm_up = getattr(getattr(item, "module", None), "warm_up", None)
        if callable(warm_up):
            warm_ups.setdefault(warm_up, set()).add(item.module.__name__)
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    began = time.perf_counter()
    for warm_up, modules in warm_ups.items():
        try:
            warm_up()
        except Exception as error:  # its tests then compile what they call themselves, and say what is wrong
            if reporter is not None:
                reporter.write_line(f"warm_up of {', '.join(sorted(modules))} failed: {type(error).__name__}: {error}",
                                    yellow=True)
    session.config.stash[_WARMED] = (set().union(*warm_ups.values()), time.perf_counter() - began)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Fails a test whose setup, call and teardown took more than TEST_SECONDS together"""
    report = (yield).get_result()
    phases = item.stash.setdefault(_PHASES, {})
    phases[report.when] = report.duration
    spent = sum(phases.values())
    if not report.passed:
        item.stash[_SETTLED] = True  # its own failure or skip is what it reports
    elif TEST_SECONDS > 0 and report.when != "setup" and spent > TEST_SECONDS and not item.stash.get(_SETTLED, False):
        item.stash[_SETTLED] = True
        report.outcome = "failed"
        report.longrepr = (f"took {spent:.2f} s ({', '.join(f'{when} {seconds:.2f} s' for when, seconds in phases.items())}),"
                           f" over the {TEST_SECONDS:g} s a test may take (TEST_SECONDS, tests/conftest.py)")


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    modules, seconds = config.stash.get(_WARMED, ((), 0.0))
    if modules:
        terminalreporter.write_line(f"warm_up: compiled the kernels the tests of {len(modules)} modules call in "
                                    f"{seconds:.1f} s, before the first test")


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


@pytest.fixture(autouse=True, scope="session")
def no_lotus():
    """main.POOL_LOTUS reads LOTUS references from a dataset the tests do not mount: every test ranks the pool without
    them, the module fixtures too (tests/test_fpnet.py's rank it before any function fixture runs, so this one is the
    session's); tests of the references set what they read themselves (tests/test_lotus.py)"""
    import main
    patch = pytest.MonkeyPatch()
    patch.setattr(main, "POOL_LOTUS", 0.0)
    yield
    patch.undo()


@pytest.fixture(autouse=True, scope="session")
def no_external():
    """main.EXTERNAL_LIBRARY reads public spectra from datasets the tests do not mount: every test, the module fixtures
    too, runs on train's library alone; tests of the external library set what they read themselves
    (tests/test_external_library.py)"""
    import main
    patch = pytest.MonkeyPatch()
    patch.setattr(main, "EXTERNAL_LIBRARY", ())
    yield
    patch.undo()
