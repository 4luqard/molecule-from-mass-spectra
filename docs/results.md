# Results

## Public leaderboard over time

| date | change | public MRR@25 |
|---|---|---|
| 1 Oct | first baseline: training molecules of the same mass, in file order | 0.065 |
| 1 Oct | rank them by spectral cosine similarity | 0.143 |
| 28 Oct | PubChem candidates by mass, with a natural-product prior | 0.193 |
| 28 Oct | candidate pool ranked by an FPNet fingerprint model, fused with PubChem's list | 0.254 |
| 29 Oct | five fold-safe FPNets; learned pool score; fragment-explainability re-rank | 0.276 to 0.315 |
| 2 Nov | calibration run of the same pipeline (no ranking change), the base for November's changes | 0.318 |
| 2 Nov | a second FPNet model ("full1") beside the five fold-safe ones | 0.344 |
| 3 Nov | forward spectrum simulators (ICEBERG, GLACIER) re-rank isomers within each formula | 0.374 |
| 4 Nov | simulator weight 0.5 → 1.0; re-rank window 40 → 60 | 0.393, 0.402 |
| 4-5 Nov | the evaluation protocol: identity-group withholding, class mixture, paired bootstrap, two halves | (offline) |
| 7-8 Nov | PubChem tier for molecules with a library match; mass-error band | 0.419, 0.420 |
| 10 Nov | a public ranking engine's list (v4b) fused as a fourth signal | 0.427, 0.430 |
| 12 Nov | v4b scores the PubChem tier, gated by its own confidence gap | 0.435 |
| 19 Nov | chemistry-based isomer vetoes; adduct-pattern veto | 0.435, 0.436 |
| 27 Nov | fragmentation-chain term + spectral missing-peak veto: **the final pipeline** | **0.438** |
| 27 Nov | probe: the simulators' hydrogen-shift satellite peaks removed (retired on this reading) | 0.430 |
| 2-8 Dec | audits of the evaluation; exact replay harness; full-coverage benchmark | (offline) |
| 12-13 Dec | spectral veto off; fusion settings tuned on the full benchmark | 0.437, 0.428 |

## Final standing

**Bronze medal, rank 714 of 7,275 teams, private MRR@25 0.374** (the winning score was 0.509). At the deadline it
read 744 of 7,424, before Kaggle removed teams in its post-deadline review. The private leaderboard scores the
other 275 molecules:

| submission | public | private |
|---|---|---|
| final pipeline (27 Nov; selected) | 0.438 | 0.370 |
| final pipeline, simulator satellite peaks removed (27 Nov; retired after its public reading) | 0.430 | **0.376**, the best of all 94 submissions |
| final pipeline, spectral veto off (12 Dec) | 0.437 | 0.374 |
| veto off + fusion settings tuned on the full benchmark (13 Dec; selected, the counted final) | 0.428 | 0.374 |

The two selections hedged between the best public reading (the 27 Nov pipeline) and the strongest offline evidence
(the tuned variant, which counted).

Over the 47 versions of the pipeline submitted from 2 Nov, public and private scores correlate at Pearson 0.95.
Over the 30 versions submitted from 10 Nov, which mostly differ by a few molecules, the rankings correlate at only
Spearman 0.25 (`docs/methodology.md`, section 1).

**Why the 0.376 submission was not selected.** The hypothesis: most of the forward simulators' predicted peaks (52 to
64 of the 100 in the predictions examined, 10-22% of their intensity) are hydrogen-shift satellites of a stronger
peak, and removing them before the spectral similarity should sharpen the isomer order. Offline, through the full
pipeline, the mean of its changes on the three sets it was judged on (np, novel, mnovel) was +0.0044, against a
pre-registered bar of +0.005: a near-miss by 0.0006 (pooled over molecules, +0.0042 [-0.0016, +0.0098]). It was
submitted as a probe under a rule fixed in advance (kept at 0.439 or more in public), read 0.430, and the idea was
retired; a follow-up variant that doubled the satellites' weight lost offline. So it was not among the candidates for
the final pair. In private it scored +0.006 over the pipeline it modified, the sign of the offline estimate and the
opposite of the public reading; both differences are within a reading's noise.

## What was tried

The most informative experiments. "Bar" refers to the pre-registered pass criteria (`docs/methodology.md`).

| idea | targets | measured effect | verdict |
|---|---|---|---|
| forward simulators re-ranking isomers | isomer order | public +0.030 | **adopted**; the largest single gain |
| second FPNet model beside the fold-safe ensemble | candidate scoring | public 0.318 → 0.344 | **adopted** |
| higher / lower simulator weight | isomer order | trades: pool +0.021, PubChem-only -0.017 | tuned once, then left |
| learned LambdaRank within formulas | isomer order | in-sample +0.017, out-of-sample +0.005 to +0.012, public -0.027 | rejected: learned how the splits were constructed |
| gradient-boosted candidate score from dumps | whole list | development -0.07 to -0.10 | rejected |
| learned regioisomer ranker | position isomers | held out +0.025, panel -0.006 | rejected: failed the bar three times |
| set encoder (all spectra of a molecule read jointly) | fingerprint prediction | +0.025 on one fold; full scale -0.023 | rejected |
| ranking objective against the molecule's own isomers | isomer order | development +0.009, panel -0.006; after removing a training leak, panel -0.002 | closed: displaced 4-7% of already-correct firsts |
| contrastive isomer scorer trained on the test's instrument | isomer order | held-out 0.770; natural products 0.12-0.25 vs simulators 0.55 | rejected: did not transfer |
| first-principles fragmentation rules | isomer order | ranking near chance; two vetoes moved 15 up / 0 down | vetoes **adopted** |
| fragmentation-chain consistency | isomer order | as a veto -0.088; as a weighted term +0.0025 | term **adopted** |
| spectral missing-peak veto | isomer order | none of 264 variants passed the bar; shipped on a public rise of +0.001; re-measured fairly: -0.004 | adopted 27 Nov; turned off in the final submission after the fair re-measurement (one private reading: +0.004) |
| product-ion stability scorer (resonance, cation type, neutral loss) | sugar and position isomers | right chemistry signs; ranking 0.20-0.24 vs simulators 0.48-0.50 | rejected |
| residual correction of the simulators | simulator fidelity | fidelity +0.050, ranking -0.041 | rejected: better fit, worse ranking |
| public ranking engine fused, with a gated PubChem tier | PubChem-only class | public 0.420 → 0.435 | **adopted** |
| documentation priors in the re-rank | pool vs PubChem | offline +0.011, public -0.006 | rejected |
| unit-resolution library matching | library class | library +0.002, pool -0.003 (worsens) | rejected |
| analogs and de novo structure generation | answers in no database | top-1 about 4%, at most +0.003 | rejected: precision too low |
| removing the simulators' hydrogen-shift satellite peaks | isomer order | offline +0.0044 (bar +0.005), public -0.008, private +0.006 | near-miss, retired after its public reading; the best private score of all submissions |
| fusion tuning on the full-coverage benchmark | fusion weights | +0.008 tuned, +0.005 on held-out splits; public -0.010; one private reading +0.004 vs the 27 Nov pipeline | **selected**: the counted final |

## Lessons

- **Size the noise before reading a result.** With ±0.017 on the public board, almost every individual change of
  this project was below what one reading can resolve. The private board confirmed it: among versions of similar
  quality, public and private rankings correlated at only 0.25, and the version the public board rejected (-0.008)
  scored best in private (+0.006).
- **Do not let one noisy reading overrule a positive offline estimate.** The satellite probe's rule retired it on a
  single public reading; for effects this small, the offline estimate and its interval were the better guide.
- **Learned models overfit the benchmark's construction, not just its molecules.** Every learned ranker gained
  in-sample and lost on the board. The validation splits are built by removing answers in specific ways, and a
  flexible model can learn the removal pattern.
- **Most "improvements" were trades between classes.** Weighting the classes by their measured share turned many
  apparent gains into losses.
- **Audit the evaluation as carefully as the model.** The single largest correction (+0.09 fake gain) came from a
  leak in a validation split, not from a modelling error.
