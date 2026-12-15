#!/usr/bin/env python3
"""Where the answers' masses sit against each library's precursor m/z: (exact mass - neutral mass) / neutral mass in ppm,
the neutral mass from the precursor and the adduct as main reads it. Runs on Kaggle (scripts/kaggle/job_on_kaggle.py); the table
lands in /kaggle/working/job/mass_band.json. A rule on a candidate's mass error only helps where the test's spectra sit in
a band narrower than the 10 ppm main accepts."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from casmi26 import pipeline as main  # noqa: E402

OUTPUT = Path("/kaggle/working/job")


def main_() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data_dir = main._data_dir()
    train = pd.read_parquet(data_dir / "train.parquet", columns=["inchikey14", "adduct", "precursor_mz", "ingest_lib",
                                                                "instrument_type"])
    meta = pd.read_parquet(main._dataset_dir(*main.FPNET_POOL) / "pool_meta.parquet", columns=["key", "mass"])
    mass = meta.drop_duplicates("key").set_index("key")["mass"].astype(float)
    exact = train["inchikey14"].astype(str).map(mass).to_numpy(float)
    neutral = np.array([main._molecule_mass(adduct, mz) for adduct, mz in
                        zip(train["adduct"].astype(str), train["precursor_mz"].astype(float))], float)
    ppm = (exact - neutral) / neutral * 1e6
    frame = pd.DataFrame({"lib": train["ingest_lib"].astype(str), "adduct": train["adduct"].astype(str), "ppm": ppm,
                          "instrument": train["instrument_type"].astype(str)})
    frame = frame[np.isfinite(frame["ppm"]) & (frame["ppm"].abs() < 50)]
    report = {}
    for (lib, adduct), part in list(frame.groupby(["lib", "adduct"])) + [
            ((f"instrument {name}", "any"), part) for name, part in frame.groupby("instrument")] + [
            ((f"instrument {name}", f"lib {lib}"), part) for (name, lib), part in frame.groupby(["instrument", "lib"])]:
        if len(part) < 200:
            continue
        values = part["ppm"].to_numpy()
        report[f"{lib} {adduct}"] = {
            "spectra": int(len(values)), "median": round(float(np.median(values)), 2),
            "p05": round(float(np.percentile(values, 5)), 2), "p95": round(float(np.percentile(values, 95)), 2),
            "within -4.5..+1.5": round(float(np.mean((values >= -4.5) & (values <= 1.5))), 3),
            "beyond 5 of -1.5": round(float(np.mean(np.abs(values + 1.5) > 5)), 3)}
    (OUTPUT / "mass_band.json").write_text(json.dumps(report, indent=1))
    for name, row in sorted(report.items(), key=lambda item: -item[1]["spectra"])[:40]:
        print(f"{name:40s} {row}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main_())
