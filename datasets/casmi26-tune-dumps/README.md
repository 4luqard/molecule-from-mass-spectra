Every candidate my final pipeline considered for 1,927 validation molecules, with every feature and every intermediate
ranking, so that the pipeline's final answers can be reproduced exactly, and new ranking ideas tested in seconds,
without re-running it. From my solution to the
[Enveda CASMI 2026 competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
(molecule identification from MS/MS spectra; bronze medal, rank 714 of 7,275). The code is at
[github.com/4luqard/molecule-from-mass-spectra](https://github.com/4luqard/molecule-from-mass-spectra).

## What it shows

`scripts/validation/replay_final.py` (in the repository) rebuilds each molecule's final 25 guesses from these files alone,
without the pipeline or RDKit, and checks them against the run. It matches 1,927 of 1,927 molecules exactly:

```bash
python3 scripts/validation/replay_final.py /path/to/dataset/dpg /path/to/dataset/ddg   # from a clone of the repository
```

`--extra NAME=WEIGHT` adds a new within-formula feature column at a given weight and reports the score with it.

## Files

- `dpg/`: the timsTOF panel, 250 molecules read four ways (splits `np`, `novel`, `lowdoc`, `outside`); 703,721 rows.
- `ddg/`: the development set, molecules from other instruments (splits `dnovel` and `doutside`, 416 molecules each,
  and `drecord`, 95); 560,552 rows.
- In each folder:
  - `candidates.parquet`: one row per candidate and step. `source` says which: library matches (`library`),
    candidate-pool and PubChem candidates (`pool`, `pubchem`, `pubchem_fp`), the fused window that the isomer re-rank
    reorders (`window`, with every feature, including both forward simulators' scores `sim0` and `sim1`), the
    placement rules' inputs (`placed`), the final list (`final`), one row per molecule (`molecule`) and the run's
    settings (`settings`). `correct` marks the candidates the competition's metric reads as the answer.
  - `molecules.parquet`: each molecule's split, structure (InChIKey14), source library and reciprocal rank.
  - `run.json`: the run's code version and settings.
- `code/`: the replay as of 12 Dec 2026, and the cached variant I used for the final tuning sweeps.

Every window member is scored by both simulators, on GPU, as in the hidden test. Run with the competition-final
pipeline (the 27 Nov version in the repository).

## License

CC BY-NC-SA 4.0: non-commercial use only. The molecules come from the competition's training data (licensed CC BY-NC
4.0 for non-commercial use). The files hold each molecule's candidate structures, its answer and the pipeline's
features, but no spectra. Candidate structures come from PubChem and from the candidate pool
([ahmedberatozer/casmi26-v2-pool](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v2-pool)). The simulator
scores come from ICEBERG and GLACIER ([ms-pred](https://github.com/coleygroup/ms-pred), trained on MassSpecGym), run
through Ahmed Berat Özer's public Kaggle runners. The fused score includes the ranking of the public v4b engine
([ahmedberatozer/casmi26-v4b-models](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v4b-models)).
