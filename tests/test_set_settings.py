#!/usr/bin/env python3
"""_set_ranks applies a registered set's settings for its splits alone. The registry is shared with the verification
lineage, whose sets turn off features this code may not have (NEURAL: False): such a setting is skipped, since a
feature the code lacks is off already; one that would turn on something the code lacks stops the run."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from casmi26 import pipeline as main  # noqa: E402


def test_settings_turning_off_a_lacked_feature_are_skipped(monkeypatch):
    seen = {}
    monkeypatch.setattr(main, "_validation_ranks", lambda *a, **k: seen.update(pool=main.SPEC2MOL_POOL) or "ranked")
    before = main.SPEC2MOL_POOL
    assert "NO_SUCH_FEATURE" not in vars(main)
    result = main._set_ranks({"SPEC2MOL_POOL": 0.0, "NO_SUCH_FEATURE": False, "NO_SUCH_WEIGHT": 0.0})
    assert result == "ranked" and seen["pool"] == 0.0  # the known setting applied for the set
    assert main.SPEC2MOL_POOL == before and "NO_SUCH_FEATURE" not in vars(main)  # restored, nothing added


def test_settings_turning_on_a_lacked_feature_stop_the_run(monkeypatch):
    monkeypatch.setattr(main, "_validation_ranks", lambda *a, **k: "ranked")
    with pytest.raises(ValueError, match="NO_SUCH_FEATURE"):
        main._set_ranks({"NO_SUCH_FEATURE": True})
