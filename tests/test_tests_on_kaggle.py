"""scripts/test_on_kaggle.py: which of the tests the notebook it stages packs."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import test_on_kaggle


def _packed_tests(monkeypatch, named):
    monkeypatch.setattr(test_on_kaggle.lzma, "compress", lambda data, **_: data)  # what is packed, not how small
    return {name for name in test_on_kaggle.payload(named) if name.startswith("tests/")}


def test_named_tests_are_packed_with_the_helpers_and_the_test_modules_they_import(monkeypatch):
    """A named test reads conftest.py and warm_kernels.py, and test_candidate_pools.py reads test_guesses.py's
    molecules: they go with it, and no other test does"""
    packed = _packed_tests(monkeypatch, ["test_candidate_pools.py"])
    assert {"tests/conftest.py", "tests/warm_kernels.py"} <= packed
    assert {name for name in packed if Path(name).name.startswith("test_")} == {
        "tests/test_candidate_pools.py", "tests/test_guesses.py"}


def test_every_test_is_packed_when_none_is_named(monkeypatch):
    assert _packed_tests(monkeypatch, []) == {f"tests/{path.name}" for path in (ROOT / "tests").glob("*.py")}
