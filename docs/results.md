# Results

## Public leaderboard over time

| date | change | public MRR@25 |
|---|---|---|
| 2 Nov | own pipeline baseline: library matching, PubChem candidates, FPNet fingerprint scoring | 0.318 |
| 2 Nov | a second FPNet model ("full1") beside the five fold-safe ones | 0.344 |
| 3 Nov | forward spectrum simulators (ICEBERG, GLACIER) re-rank isomers within each formula | 0.374 |
| 4 Nov | simulator weight 0.5 → 1.0; re-rank window 40 → 60 | 0.393, 0.402 |
| 4-5 Nov | the evaluation protocol: identity-group withholding, class mixture, paired bootstrap, two halves | (offline) |
| 7-8 Nov | PubChem tier for molecules with a library match; mass-error band | 0.419, 0.420 |
| 10 Nov | a public ranking engine's list (v4b) fused as a fourth signal | 0.427, 0.430 |
| 12 Nov | v4b scores the PubChem tier, gated by its own confidence gap | 0.435 |
| 19 Nov | chemistry-based isomer vetoes; adduct-pattern veto | 0.435, 0.436 |
| 27 Nov | fragmentation-chain term + spectral missing-peak veto: **the final pipeline** | **0.438** |
| 2-8 Dec | audits of the evaluation; exact replay harness; full-coverage benchmark | (offline) |
| 12-13 Dec | spectral veto off; fusion settings tuned on the full benchmark | 0.437, 0.428 |

Private leaderboard (275 molecules): final pipeline 0.370; veto off 0.374; tuned settings 0.374.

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
| spectral missing-peak veto | isomer order | none of 264 variants passed the bar; shipped on a public rise of +0.001; re-measured fairly: -0.004 | adopted, later **removed** (private +0.004) |
| product-ion stability scorer (resonance, cation type, neutral loss) | sugar and position isomers | right chemistry signs; ranking 0.20-0.24 vs simulators 0.48-0.50 | rejected |
| residual correction of the simulators | simulator fidelity | fidelity +0.050, ranking -0.041 | rejected: better fit, worse ranking |
| public ranking engine fused, with a gated PubChem tier | PubChem-only class | public 0.420 → 0.435 | **adopted** |
| documentation priors in the re-rank | pool vs PubChem | offline +0.011, public -0.006 | rejected |
| unit-resolution library matching | library class | library +0.002, pool -0.003 (worsens) | rejected |
| analogs and de novo structure generation | answers in no database | top-1 about 4%, at most +0.003 | rejected: precision too low |
| fusion tuning on the full-coverage benchmark | fusion weights | +0.008 tuned, +0.005 on held-out splits; public -0.010, private +0.004 vs final | submitted as a variant |

## Lessons

- **Size the noise before reading a result.** With ±0.017 on the public board, almost every individual change of
  this project was below what one reading can resolve. The December submissions confirmed it: a change that read
  -0.010 in public scored +0.004 in private.
- **Learned models overfit the benchmark's construction, not just its molecules.** Every learned ranker gained
  in-sample and lost on the board. The validation splits are built by removing answers in specific ways, and a
  flexible model can learn the removal pattern.
- **Most "improvements" were trades between classes.** Weighting the classes by their measured share turned many
  apparent gains into losses.
- **Audit the evaluation as carefully as the model.** The single largest correction (+0.09 fake gain) came from a
  leak in a validation split, not from a modelling error.
