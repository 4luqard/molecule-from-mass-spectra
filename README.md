# CASMI 2026: Molecule Identification from MS/MS Spectra

My solution for [Enveda CASMI 2026: Molecule ID from Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra):
**rank 744 of 7,424** (top ~10%), **0.374** private MRR@25 (0.428 public). Each hidden molecule (1-16 timsTOF MS/MS
spectra) gets 25 ranked structures, scored by MRR@25 on the metric's structure identity.

```mermaid
flowchart LR
    Q[MS/MS spectra] --> L["library match<br/>cosine vs 2.5M train + public spectra"]
    Q --> C["candidates by mass<br/>PubChem + natural-product pool"]
    C --> S["scoring<br/>FPNet fingerprints + learned linear prior"]
    L --> F["weighted reciprocal-rank fusion<br/>of 4 ranked lists"]
    S --> F
    F --> I["isomer re-rank within each formula<br/>simulated spectra, fragments, vetoes"]
    I --> P[placement: top 25]
```

## Navigating this repo

- **`submission-13dec` tag:** the counted final (0.374 private, 0.428 public): `git checkout submission-13dec`.
- **`submission-27nov` tag:** the other selected submission (0.370 private, 0.438 public).
- **`main`:** the same pipeline, reorganized. The counted final is `main` with `SPECTRAL_VETO = False`,
  `FPNET_FRAGMENT = 0.5`, `PUBCHEM_SEEN_BELOW = 0.6` and `EXTERNAL_FIRST = 0.7`.

```
casmi26/              pipeline.py (retrieval, fusion, isomer re-rank, placement, validation), reranker,
                      spectral features, formula enumeration, metric, verification_sets/ (the benchmark registry)
scripts/validation/   paired verdicts, run comparisons, exact replay, the Kaggle validation runner
scripts/build/        model and dataset builders (natural-product prior, set encoder, external evaluation sets)
scripts/studies/      one-off analyses (isomers, forward simulators, data curation)
scripts/kaggle/       submission (submit.sh) and Kaggle job and test runners
tests/                424 tests
docs/                 methodology, results, data guide, acknowledgements, a first look at the spectra
datasets/             cards of the Kaggle datasets this project published
```

## Key ideas

- **A benchmark per test class.** The hidden test mixes four classes, measured by leaderboard probes: library-matchable
  (19%), in the candidate pool (40%), PubChem-only (26%), in no database (15%). Changes were judged per class on
  registered sets built to resemble each class, with every answer withheld by identity group (a tautomer twin left in
  the library made 58 of 474 molecules score 0.93), and combined at the measured shares.
- **The leaderboard cannot resolve small changes.** 125 public molecules give about ±0.017 per reading, against 0.004 to
  0.008 per molecule. Over the 30 versions submitted from 10 Nov, public and private rankings correlate at Spearman 0.25,
  and the best private submission (0.376) read 0.430 in public and was retired by a pre-registered public rule.
  Decisions use paired bootstrap verdicts on a confirmation half instead.
- **Isomers are the bottleneck.** 40% of the test sits in the pool but loses to same-formula isomers. Forward
  simulators (ICEBERG, GLACIER) re-rank within each formula (+0.030 public, the largest single gain); fragment
  explainability, fragmentation-chain consistency and chemistry vetoes add z-scored evidence.
- **Exact replay.** Every candidate and feature is dumped; `scripts/validation/replay_final.py` rebuilds the final
  top 25 exactly (1,927 of 1,927 molecules) in seconds, so ranking ideas are tested without rerunning the pipeline.
- **Audit the evaluation, not only the model.** Partial simulator coverage made cached validation about 0.01
  optimistic on unseen structures (measured by re-simulating every candidate); a leak produced a fake +0.09; a veto
  calibrated on structures the simulators had seen removed 21-25% of answers on unseen ones, against 3% on seen ones.

## Results

| submission | public | private |
|---|---|---|
| 27 Nov pipeline (selected) | **0.438** | 0.370 |
| + simulator satellite peaks removed (not selected) | 0.430 | **0.376** |
| + spectral veto off | 0.437 | 0.374 |
| + fusion settings tuned on the full benchmark (selected, counted) | 0.428 | 0.374 |

Timeline from 0.065 (1 Oct) to 0.438 (27 Nov), every experiment and its measured effect: [`docs/results.md`](docs/results.md).
Benchmark design, statistics and the evaluation audits: [`docs/methodology.md`](docs/methodology.md).

## Data provenance

The pipeline, its evaluation and the analyses are mine. As the competition allowed, it uses public pretrained models
as signals (FPNet fingerprint models, the ICEBERG and GLACIER forward simulators, spec2mol, and the v4b ranking
engine's list as one of the four fused lists) and public data (PubChem, COCONUT, LOTUS, NPAtlas, CC0 spectral
libraries). None of it is included here. Sources, licenses and references: [`docs/acknowledgements.md`](docs/acknowledgements.md).

Published from this work as Kaggle datasets: the natural-product prior and external-conflict list the pipeline reads,
two external evaluation sets and the set encoder models ([`datasets/`](datasets/README.md)).

## Setup

```bash
pip install -e ".[dev]"
python -m casmi26.pipeline                               # locally: validation; on Kaggle: writes submission.csv
python scripts/validation/replay_final.py RUN_DIR        # exact replay of a candidate dump (no RDKit needed)
python scripts/kaggle/test_on_kaggle.py tests/           # the tests, run where the competition data is mounted
```

The pipeline expects the competition data in `data/raw/` and its public datasets in `data/external/`. Full runs ran
as Kaggle notebooks: `scripts/kaggle/submit.sh` (submission) and `scripts/validation/validate_on_kaggle.py`
(validation).

## License

MIT ([`LICENSE`](LICENSE)), except the third-party pieces it names.
