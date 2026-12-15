#!/usr/bin/env python3
"""The constants the spectral-veto candidates take from the panel (docs/isomer-spectral-veto.md): the 97th percentile
(method "higher") of the panel answers' mean strongest-missing predicted peak, both models (their minimum), tight
tolerance (SPECTRAL_VETO_LIMIT), and each simulator's Laplace-smoothed log P(measured bin | predicted bin) over all of
the panel answers' positions at the runners' tolerance (SPECTRAL_LL_TABLES), from scripts/studies/isomer_spectral_veto.py's
members (turhantas/casmi26-specveto-members).

Usage (Kaggle, CPU): python3 scripts/kaggle/job_on_kaggle.py --kernel turhantas/casmi26-job-specconst
    --dataset turhantas/casmi26-specveto-members --only scripts/studies/spectral_constants.py scripts/studies/spectral_constants.py
Writes job/spectral_constants.json.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("/kaggle/working/job") if Path("/kaggle/working").is_dir() else Path("build/job-output/specconst")
NB = 5


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    found = sorted(glob.glob("/kaggle/input/**/spectral_veto_members.parquet", recursive=True))
    frame = pd.read_parquet(found[0])
    panel = frame[(frame["run"] == "casmi26-simdump") & frame["is_answer"]]
    values = np.minimum(panel["ice_tight_missing_mean"].to_numpy(float), panel["gl_tight_missing_mean"].to_numpy(float))
    values = values[np.isfinite(values)]
    out = {"answers": int(len(values)),
           "SPECTRAL_VETO_LIMIT": float(np.quantile(values, 0.97, method="higher")),
           "share_over_limit": float(np.mean(values > np.quantile(values, 0.97, method="higher"))), "tables": {}}
    for model in ("ice", "gl"):
        rows = panel[panel[f"{model}_runner_read"] > 0]
        counts = np.ones((NB, NB)) + np.sum(np.stack([np.asarray(c, float) for c in rows[f"{model}_runner_counts"]]),
                                            axis=0).reshape(NB, NB)
        out["tables"][model] = np.log(counts / counts.sum(axis=1, keepdims=True)).round(6).tolist()
        out[f"{model}_rows"] = int(len(rows))
    (OUT / "spectral_constants.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
