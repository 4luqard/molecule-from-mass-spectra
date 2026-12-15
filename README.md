# Molecule identification from mass spectra

My end-to-end pipeline for the Kaggle competition
[**Enveda CASMI 2026: Molecule ID from Mass Spectra**](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra):
given the MS/MS spectra of an unknown molecule, rank candidate chemical structures so that the true one comes first.

| | |
|---|---|
| **Final result** | **rank 744 of 7,424 teams** (top ~10%), private leaderboard MRR@25 **0.374** |
| **Task** | ~400 hidden molecules, 1-16 spectra each; return 25 ranked structures per molecule |
| **Metric** | MRR@25: mean of 1 / rank of the first correct structure (0 if absent from the 25) |
| **Scale** | 2.5M training spectra, candidates drawn from all of PubChem by mass, 9-hour offline run limit |
| **Code** | one pipeline file (`main.py`, ~6.6k lines), 60+ analysis and tooling scripts, 424 tests |

The interesting part of this project is less the model than the **measurement problem**: the public leaderboard scores
only 125 molecules, so a change worth one molecule (+0.004 to +0.008) is buried in about ±0.017 of sampling noise.
Most of the work went into building an offline evaluation that could be trusted more than the leaderboard, and into
finding the ways it could not be. See [Research methodology](#research-methodology).

---

## The problem in one picture

A mass spectrometer breaks a molecule into charged fragments and records their masses (m/z) and intensities. The
spectrum constrains the structure strongly but not uniquely: the molecular formula is usually recoverable from the
precursor mass, but many **isomers** (same formula, different structure) produce similar spectra.

```mermaid
flowchart LR
    S["MS/MS spectra<br/>of an unknown molecule"] --> F["formula<br/>(from precursor mass)"]
    F --> C["thousands of candidate<br/>structures with that mass"]
    C --> R["rank them"]
    R --> O["top 25 structures"]
```

The hidden test mixes four kinds of molecule, in shares I estimated from leaderboard probes:

| kind of answer | share | difficulty |
|---|---|---|
| has public reference spectra (a library match exists) | ~19% | mostly solved by spectral matching |
| no public spectra, but in a curated natural-product pool | ~40% | **found but out-ranked by its own isomers** |
| no public spectra, only in PubChem | ~26% | often never reaches the top 25 |
| in no database | ~15% | essentially unsolvable by retrieval |

## Pipeline

`main.py` is a retrieve-then-rank system. Each stage is a function, and every behaviour is a module-level setting, so
validation can override any of them:

```mermaid
flowchart TD
    Q[query spectra] --> L["1. Library matching<br/>binned cosine vs 2.5M train + public spectra"]
    Q --> M["2. Retrieval by mass<br/>PubChem + curated pool, ±10 ppm"]
    M --> P["3. Candidate scoring<br/>FPNet fingerprint prediction + learned linear score<br/>(documentation priors, analog support, fragment fit)"]
    L --> FU
    P --> FU["4. Weighted reciprocal-rank fusion<br/>of 4 ranked lists"]
    FU --> I["5. Isomer re-rank within each formula<br/>forward-simulated spectra, fragment explainability,<br/>fragmentation-chain consistency, chemistry vetoes"]
    I --> PL["6. Placement<br/>confident library matches lead; mass-error band"]
    PL --> OUT[25 structures per molecule]
```

| stage | function(s) in `main.py` | idea |
|---|---|---|
| Library matching | `_library_guesses` | cosine similarity of binned spectra; a near-identical spectrum is usually the answer |
| Retrieval | `_documented`, `_fingerprinted`, `_pubchem_fingerprinted` | every structure of the right mass, from PubChem and a natural-product pool |
| Scoring | `_fpnet_logits`, `_pool_features`, `_spectral_analogs`, `_fragment_scores` | a network predicts the molecule's fingerprint from the spectrum; a learned linear model adds priors |
| Fusion | `_fused_scored` | weighted reciprocal-rank fusion: `score = Σ wᵢ / (k + rankᵢ)` |
| Isomer re-rank | `_fragment_reranked`, `_simulated` | within a formula, z-scored evidence from forward spectrum simulators and fragment chemistry |
| Placement | `_neighbours_yielded`, `_mass_banded`, `_documented_placed` | final ordering rules |

Design choices worth noting:
- **Ranking, not classification.** Every signal is turned into a rank or a z-score within the candidate set, so signals
  with different scales combine without calibration.
- **Within-formula standardization.** The hardest errors are isomers, so isomer evidence is standardized inside each
  formula group, where it can only reorder structures the earlier stages already rated alike.
- **Hard time budgets.** Each expensive stage (simulators, PubChem reads) has a deadline inside the 9-hour limit and
  degrades gracefully when it is reached.

## Research methodology

The full write-up is in [`docs/methodology.md`](docs/methodology.md). In short:

1. **An offline benchmark built to resemble the test.** No held-out split looks like the hidden test, so I built
   registered *verification sets*, one per kind of test molecule (`verification_sets/`). Each answer is withheld
   together with its whole **identity group** (tautomers and other forms the metric treats as the same structure).
   Without that, 58 of 474 development molecules scored 0.93 because a twin was still in the library.
2. **Decisions by class mixture, not by average.** A change is scored per class, then combined at the class shares
   measured on the leaderboard. Most rejected ideas turned out to be *trades*: they helped one class and hurt another.
3. **Paired statistics with fixed rules.** Changes are compared molecule by molecule: paired bootstrap intervals,
   sign-flip tests, split-half consistency, and a confirmation half not used to choose the change. Pass/fail bars
   were written down before results were read. The verdict tool was calibrated on constructed controls (6 of 6
   detected) and on sign-flipped real changes (1.15% false "proven" rate, against 1.67% allowed).
4. **An exact replay harness.** The pipeline can dump every candidate with all its features. `scripts/replay_final.py`
   reproduces the final ranking from the dump *exactly* (1,927 of 1,927 molecules), so a new setting or feature can
   be evaluated in seconds instead of a multi-hour run.
5. **Auditing the evaluation itself.** Finding leaks and mismatches between validation and the real test was where
   the largest corrections came from. Examples:
   - Partial simulator coverage made validation **optimistic by about 0.01**. I measured this exactly by
     re-simulating every candidate.
   - A validation split hid an answer's documentation but not its natural-product reference count. That produced a
     **fake +0.09** gain for a weight that actually hurts.
   - A learned ranker's training lists contained the evaluation answers as negatives.
   - A feature (the "spectral veto") had been selected as the best of 264 variants. Re-measured fairly, its effect
     reversed sign.

## Results

Details in [`docs/results.md`](docs/results.md).

**Public leaderboard over time**

| date | change | public MRR@25 |
|---|---|---|
| 1 Oct | first baseline: training molecules of the right mass, ranked by spectral cosine | 0.143 |
| 28-29 Oct | PubChem candidates by mass; candidate pool scored by FPNet; learned pool score | 0.193 → 0.315 |
| 2 Nov | calibration run of that pipeline, the base for November's changes | 0.318 |
| 3 Nov | forward spectrum simulators re-rank isomers | 0.374 |
| 4 Nov | simulator weight and window tuned | 0.402 |
| 8 Nov | PubChem tier for matched molecules; mass-error band | 0.420 |
| 10-12 Nov | a public ranking engine's list fused as a fourth signal; its PubChem tier gated | 0.435 |
| 19-27 Nov | chemistry-based isomer vetoes, fragmentation-chain term | **0.438** |

**Final submissions (public vs private)**

| submission | public (125 molecules) | private (275 molecules) |
|---|---|---|
| final pipeline (27 Nov; selected) | **0.438** | 0.370 |
| final pipeline, simulator "satellite" peaks removed (27 Nov; not selected, see below) | 0.430 | **0.376** |
| final pipeline, spectral veto off (re-measured, 12 Dec) | 0.437 | 0.374 |
| veto off + fusion settings tuned on the full benchmark (13 Dec; selected, the counted final) | 0.428 | 0.374 |

The two selections hedged between the two kinds of evidence: the best public reading (the 27 Nov pipeline, the
code in this repository) and the strongest offline evidence (the tuned variant, which counted). The tuned variant
is `main.py` with four settings changed: `SPECTRAL_VETO = False`, `FPNET_FRAGMENT = 0.5`,
`PUBCHEM_SEEN_BELOW = 0.6`, `EXTERNAL_FIRST = 0.7`.

**How much the public board could tell.** Over the 47 versions of this pipeline submitted from 2 Nov, public and
private scores correlate strongly (Pearson 0.95), because large improvements move both boards. Among the 30 versions
submitted from 10 Nov, which mostly differ by a few molecules, the two rankings barely agree (Spearman 0.25): the best
public version (0.438) scored 0.370 in private, and the best private version (0.376) had read 0.430 in public. One
molecule is worth 0.004 to 0.008, while a reading carries about ±0.017 of noise in public and ±0.011 in private, so
changes of this size had to be decided offline.

**The 0.376 submission that was not selected.** It tested a hypothesis about the forward simulators: most of their
predicted peaks (52 to 64 of the 100 in the predictions examined) are small "hydrogen-shift satellites" of a stronger
peak, and removing them before comparing predicted with measured spectra should sharpen the isomer ranking. Offline it
gained +0.0044 on the three benchmark sets it was judged on (np, novel, mnovel), just short of its pre-registered bar
(+0.005). It was then submitted as a probe under a rule fixed in advance: keep it only if it reads 0.439 or more in
public. It read 0.430 (-0.008) and was retired, so it was not among the candidates for the final pair. On the private
board it scored 0.376, the best of all 94 submissions and +0.006 above the pipeline it modified: the same sign as the
offline estimate, the opposite of the public reading. Both differences are within one reading's noise, so this
illustrates the measurement problem rather than proving the change better. The lesson I took from it: for effects this
small, a rule that lets a single public reading override positive offline evidence is the wrong tool.

**What did not work** (and why it was informative): learned rankers (LambdaRank, gradient boosting) gained in-sample
and lost on the leaderboard, because they learned how the validation splits were constructed. A set-encoder network
and a contrastive isomer scorer had real held-out skill but did not transfer to natural products. Chemistry-rule
scorers had the right signs but too little ranking power. The full table, with numbers, is in `docs/results.md`.

## Repository layout

```
main.py                 the pipeline: submission (_submit) and validation (_validate) in one file
reranker.py             candidate model and ranking policy
spectral_features.py    modified cosine and spectral similarity features
metric.py               the competition metric, verbatim from Kaggle (MRR@25 with its structure identity)
denovo.py, formula_*.py formula enumeration from mass/spectrum and de novo candidate generation (studied, off)
scripts/                evaluation and statistics tooling, Kaggle orchestration, research analyses (see scripts/README.md)
tests/                  424 unit tests (pytest)
verification_sets/      the registered benchmark sets and their protocol (see verification_sets/README.md)
docs/                   methodology, results, and a guide to the data
datasets/               the Kaggle datasets this project built: descriptions, licenses, what stays private and why
notebooks/spectra.ipynb a first look at the spectra
LICENSE                 MIT, with the third-party pieces named
```

## Running it

```bash
pip install -r requirements.txt          # RDKit is pinned to the competition metric's version
pytest tests/                             # unit tests (some need the competition data in data/raw/)
python main.py                            # locally: validation on held-out molecules; on Kaggle: writes submission.csv
python scripts/replay_final.py runs/<run> # exact replay of a validation run's candidate dump
```

The full pipeline expects the competition data in `data/raw/` and several public Kaggle datasets (pretrained models,
PubChem tables). At full scale it ran as Kaggle notebooks, staged by `scripts/validate_on_kaggle.py` (validation) and
`scripts/submit.sh` (submission).

## Acknowledgements and references

The pipeline architecture, the evaluation framework, the analyses and the code in this repository are my own, except
the two pieces named in [`LICENSE`](LICENSE). As the competition rules allowed, the pipeline also uses public
pretrained models and public data as signals. None of them is included in this repository: they are loaded at run time
from the public Kaggle datasets below, each under its own terms.

| resource | used for | source | license |
|---|---|---|---|
| FPNet fingerprint models | candidate scoring | Kaggle datasets [dmitriigluzdov/casmi26-fold-safe-fpnet](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-fold-safe-fpnet), [ahmedberatozer/casmi26-fpnet-full1](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-fpnet-full1) | not stated ("other") |
| ICEBERG and GLACIER forward simulators, with Ahmed Berat Özer's runners | isomer re-rank | Kaggle datasets [ahmedberatozer/casmi26-iceberg](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-iceberg), [ahmedberatozer/casmi26-glacier](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-glacier); models from [ms-pred](https://github.com/coleygroup/ms-pred) [1], trained on MassSpecGym [2] | not stated ("other") |
| spec2mol | candidate scoring | Kaggle dataset [dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets) | CC BY-NC-SA 4.0 |
| v4b ranking engine (its ranked list is one fused signal) | rank fusion | Kaggle datasets [ahmedberatozer/casmi26-v4b-models](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v4b-models), [ahmedberatozer/casmi26-v2-pool](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v2-pool); includes DreaMS [3] | not stated ("other") |
| PubChem documentation table | candidates by mass, documentation prior | Kaggle dataset [dmitriigluzdov/casmi26-pubchem-popularity-prior](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior), built from PubChem [4] | not stated ("other") |
| natural-product knowledge table | natural-product prior | Kaggle dataset [dmitriigluzdov/casmi26-natural-product-knowledge-table](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-knowledge-table), from COCONUT [5], LOTUS [6] and NPAtlas [7] | not stated ("other") |
| external spectral library | library matching | Kaggle dataset [takumuhata/casmi26-extlib](https://www.kaggle.com/datasets/takumuhata/casmi26-extlib), from GNPS [8], MassBank [9] and MoNA | CC0 1.0 |
| identity-disjoint validation folds | cross-validation splits | Kaggle dataset [dmitriigluzdov/casmi26-identity-disjoint-validation-folds](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-identity-disjoint-validation-folds) | not stated ("other") |
| competition data and metric | training, scoring | [the competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) (data not included here), [metric notebook](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank) | competition rules |
| RDKit | cheminformatics | [rdkit.org](https://www.rdkit.org) | BSD 3-Clause |

The CC BY-NC-SA 4.0 dataset restricts commercial use: anyone reusing this pipeline commercially would need to replace
that component.

**References**

1. S. Goldman, J. Li, C. W. Coley. Generating molecular fragmentation graphs with autoregressive neural networks.
   *Analytical Chemistry* 96, 3419-3428 (2024).
2. R. Bushuiev et al. MassSpecGym: a benchmark for the discovery and identification of molecules. *NeurIPS 2024
   Datasets and Benchmarks Track* (2024).
3. R. Bushuiev et al. Self-supervised learning of molecular representations from millions of tandem mass spectra
   using DreaMS. *Nature Biotechnology* (2025).
4. S. Kim et al. PubChem 2023 update. *Nucleic Acids Research* 51, D1373-D1380 (2023).
5. M. Sorokina, P. Merseburger, K. Rajan, M. A. Yirik, C. Steinbeck. COCONUT online: Collection of Open Natural
   Products database. *Journal of Cheminformatics* 13, 2 (2021).
6. A. Rutz et al. The LOTUS initiative for open knowledge management in natural products research. *eLife* 11, e70780
   (2022).
7. J. A. van Santen et al. The Natural Products Atlas 2.0: a database of microbially-derived natural products.
   *Nucleic Acids Research* 50, D1317-D1323 (2022).
8. M. Wang et al. Sharing and community curation of mass spectrometry data with Global Natural Products Social
   Molecular Networking. *Nature Biotechnology* 34, 828-837 (2016).
9. H. Horai et al. MassBank: a public repository for sharing mass spectral data for life sciences. *Journal of Mass
   Spectrometry* 45, 703-714 (2010).

## License

The code is released under the MIT License ([`LICENSE`](LICENSE)), except the third-party pieces it names.
