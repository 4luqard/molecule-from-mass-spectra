# CASMI 2026: Molecule Identification from MS/MS Spectra

My solution for [Enveda CASMI 2026: Molecule ID from Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra):
a **bronze medal**, **rank 714 of 7,275** (top 10%), **0.374** private MRR@25 (0.428 public). Each hidden molecule (1-16 timsTOF MS/MS
spectra) gets 25 ranked structures, scored by MRR@25 on the metric's structure identity. Every change was judged
offline, by a validation that could tell a better version from a worse one without spending a submission.

![Pipeline: the query goes to a library match and to candidates by mass; candidates are scored into four ranked lists, fused by weighted reciprocal rank, re-ranked within each formula, and placed into the final top 25](assets/pipeline.png)

Isomers were the bottleneck: 40% of the test sits in the candidate pool but loses to same-formula isomers. Forward
simulators (ICEBERG, GLACIER) re-rank each formula's members by simulated against measured spectra (+0.030 public, the
largest single gain), with fragment explainability, fragmentation-chain consistency and chemistry vetoes as further
z-scored evidence.

## Validation: judging a change without submitting it

The public leaderboard scores 125 molecules, about ±0.017 per reading, while most changes moved the score by 0.002 to
0.010; over the 30 versions submitted from 10 Nov, public and private rankings correlate at only Spearman 0.25. So
every change was accepted or rejected offline, and a submission only checked status.

1. **A benchmark per test class.** Leaderboard probes measured the hidden test's mix: library-matchable 19%, in the
   candidate pool 40%, PubChem-only 26%, in no database 15%. Registered sets (`casmi26/verification_sets/`) stand for
   each class, and a change's per-class effects are combined at those shares: many apparent gains were trades between
   classes.
2. **Leak-free splits.** The answer's whole identity group is withheld from every library (a tautomer twin left behind
   made 58 of 474 molecules score 0.93). Splits mimic each class: the answer's spectra removed, or also its pool entry,
   so that only PubChem can supply it.
3. **Paired statistics.** Two versions are scored on the same molecules; a paired bootstrap interval per class, a
   sign-flip test and the molecules moved up and down give IMPROVED, WORSENS or NOT PROVEN
   (`scripts/validation/verify_change.py`). The test caught 6 of 6 planted effects and called sign-flipped real changes
   proven 1.15% of the time.
4. **Choose on one half, confirm on the other.** Pass bars are written down before a result is read; choices are made
   on a development half and confirmed once on a held-out half, where effects read 12% lower.
5. **Exact replay.** Every candidate and feature is dumped; `scripts/validation/replay_final.py` rebuilds the final top
   25 in seconds (1,927 of 1,927 molecules exact), so ranking ideas are swept without rerunning the pipeline.
6. **Audits of the evaluation.** Partial simulator coverage made validation about 0.01 optimistic, a split leak
   produced a fake +0.09, and a veto calibrated on structures the simulators had seen removed 21-25% of answers on
   unseen ones. Each was measured and corrected.

**Agreement with the leaderboard.** For changes not fitted to the validation sets, offline verdicts matched the public
board's sign 10 times in 12, estimated and board changes correlated at r = 0.89 over nine changes, and four effects
predicted before submitting all came out with the right sign. Validation failed for models fitted on its splits (a
learned within-formula ranker gained offline and lost 0.027 on the board), and a 29 Nov retrospective that summed
recorded per-class numbers at the test shares matched the board's sign only 4 times in 11, most of its misses within the
board's ±0.017. In the final three decisions the public board disagreed with validation every
time; the private board (275 molecules, about ±0.011) sided with validation twice and tied once:

| submission | offline, vs its parent | public | private |
|---|---|---|---|
| 27 Nov pipeline (selected) | | **0.438** | 0.370 |
| 27 Nov + simulator satellite peaks removed (not selected) | +0.004 | 0.430 | **0.376** |
| 27 Nov + spectral veto off | +0.004 | 0.437 | 0.374 |
| veto off + fusion settings tuned (selected, counted) | +0.005 | 0.428 | 0.374 |

Benchmark design and statistics: [`docs/methodology.md`](docs/methodology.md). Every experiment and its measured
effect, from 0.065 (1 Oct) to 0.438 (27 Nov): [`docs/results.md`](docs/results.md).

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
assets/               the figures, drawn by make_figures.py
```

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
