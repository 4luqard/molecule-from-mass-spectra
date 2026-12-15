#!/usr/bin/env python3
"""_fpnet_logits' cache keys: rows past train's own (registered sets', the external library's) are numbered by what a
run appends, so the same rows can name another molecule in another run; such molecules' logits are keyed by molecule
too, while train's own rows keep their keys (and the logits cached under them)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from casmi26 import pipeline as main  # noqa: E402


def _peaks(rows, molecule):
    return pd.DataFrame({"molecule_id": [molecule] * len(rows)}, index=rows)


def _computing(calls):
    def fake(peaks, models=None):
        calls.append(sorted(set(peaks["molecule_id"])))
        return {m: np.full(3, float(sum(map(ord, m)))) for m in set(peaks["molecule_id"])}
    return fake


def _setup(monkeypatch, tmp_path, calls, keyed_from):
    monkeypatch.setattr(main, "FPNET_CACHE", tmp_path)
    monkeypatch.setattr(main, "FPNET_SINGLE_VIEWS", False)
    monkeypatch.setattr(main, "_fpnet_computed", _computing(calls))
    monkeypatch.setattr(main, "_FPNET_KEYED_FROM", keyed_from)


def test_appended_rows_of_another_molecule_are_computed_not_read(tmp_path, monkeypatch):
    """Rows 100 and 101 hold molecule A in one run and molecule B in another: B gets its own logits"""
    calls = []
    _setup(monkeypatch, tmp_path, calls, 100)
    first = main._fpnet_logits(_peaks([100, 101], "A"))
    second = main._fpnet_logits(_peaks([100, 101], "B"))
    assert calls == [["A"], ["B"]]
    assert not np.array_equal(first["A"], second["B"])
    assert np.array_equal(main._fpnet_logits(_peaks([100, 101], "A"))["A"], first["A"])  # and A is read again
    assert calls == [["A"], ["B"]]


def test_train_rows_keep_their_keys(tmp_path, monkeypatch):
    """Train's own rows name one molecule in every run: they stay keyed by rows alone, so logits cached before the
    change are still read"""
    calls = []
    _setup(monkeypatch, tmp_path, calls, 100)
    first = main._fpnet_logits(_peaks([5, 6], "A"))
    again = main._fpnet_logits(_peaks([5, 6], "A2"))  # the same train rows under another id: read, not computed
    assert calls == [["A"]]
    assert np.array_equal(first["A"], again["A2"])


def test_no_threshold_keeps_every_key(tmp_path, monkeypatch):
    """Without _FPNET_KEYED_FROM (the submission), keys are the rows and models only, as before"""
    calls = []
    _setup(monkeypatch, tmp_path, calls, None)
    main._fpnet_logits(_peaks([100, 101], "A"))
    main._fpnet_logits(_peaks([100, 101], "B"))
    assert calls == [["A"]]
