"""POOL_LOTUS: a pool structure's ln(1 + LOTUS references) in its learned score."""
import numpy as np
import pandas as pd

from casmi26 import pipeline as main


def test_references_are_read_once_per_key(tmp_path, monkeypatch):
    pd.DataFrame({"ik14": ["AAAAAAAAAAAAAA", "AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"],
                  "n_references": [3.0, 9.0, None]}).to_parquet(tmp_path / "np.parquet")
    monkeypatch.setattr(main, "_dataset_dir", lambda owner, slug: tmp_path)
    monkeypatch.setattr(main, "NP_KNOWLEDGE", ("owner", "dataset", "np.parquet"))
    monkeypatch.setattr(main, "_LOTUS", None)
    references = main._lotus_references()
    assert references["AAAAAAAAAAAAAA"] == np.log1p(3.0)  # a key's first row
    assert references["BBBBBBBBBBBBBB"] == 0.0  # no count reads as none
    assert "CCCCCCCCCCCCCC" not in references

