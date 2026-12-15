# Research methodology

How changes to the pipeline were evaluated, and what went wrong with the evaluation along the way.

## 1. Why the leaderboard could not be the judge

The public leaderboard scores 125 molecules. Moving one molecule's answer from rank 2 to rank 1 changes MRR@25 by
0.004; a typical idea moves a handful of molecules each way. Bootstrapping 125-molecule samples from validation runs
puts the 95% interval of a reading at about ±0.017 (median width 0.034): a true gain of +0.02 on the pool class reads
as zero or worse about a third of the time.

On changes not fitted to the validation sets, the board mostly agreed with validation: offline verdicts matched its
sign 10 times in 12 (9 Nov), estimated and board changes correlated at r = 0.89 over nine changes (5 Nov), and four
effects predicted before submitting all came out with the right sign (7 Nov). A 29 Nov retrospective that summed
recorded per-class numbers at the class shares matched the board's sign only 4 times in 11, most of its misses within
the board's ±0.017. That is not evidence that the offline numbers were wrong: with that much noise on the board, a
single reading cannot tell. So the rule became: **a change is proven on our own data first, and a submission is a
status check, not the judge.**

The private leaderboard (the other 275 molecules), revealed at the end, measures how far the public board could be
trusted. Over the 47 versions of the pipeline submitted from 2 November, public and private scores correlate at
Pearson 0.95: large improvements move both boards. Over the 30 versions submitted from 10 November, which mostly
differ by a few molecules, public and private rankings correlate at only Spearman 0.25. The best public version
(0.438) scored 0.370 in private; the best private version (0.376) had read 0.430 in public and been retired on that
reading. Scaled to 275 molecules, the private board's own noise is about ±0.011, so it too separates versions this
close only weakly.

## 2. A benchmark that resembles the test

The test is a hidden mix of four kinds of molecule (see the README), and they respond to changes in opposite
directions. A higher weight on the forward simulators, for example, helped the pool class (+0.021) and hurt the
PubChem-only class (-0.017). A single held-out average hides such trades, so the benchmark is built per class:

- **Registered verification sets** (`casmi26/verification_sets/`). Each is a list of molecule identities chosen to resemble
  one class of test molecule, with its profile compared with the test's (documentation level, nearest relatives,
  mass, spectral coverage) in `profile.csv`. Sets are registered before they are read, and `fresh` / `freshrec` were
  not read by any version until a change had been chosen.
- **Withholding by identity group.** The metric treats tautomers and other representations as the same structure.
  Withholding a molecule by InChIKey alone left a twin in the library for 58 of 474 development molecules, and they
  scored 0.93. Validation now withholds the answer's whole identity group from every library the pipeline sees.
- **Splits that mimic each class.** `novel` removes the answer's spectra from every library; `outside` also removes
  it from the curated pool, so only PubChem can supply it, as for a PubChem-only test molecule. `record` keeps a
  second library's record.
- **Class mixture.** A change's per-class effects are combined at the shares measured on the leaderboard (library
  0.19, pool 0.40, PubChem-only 0.26; the 0.15 in no database scores ~0 either way).

## 3. Statistics and decision rules

- **Paired comparisons.** Two versions are scored on the same molecules, so each molecule's change is compared
  directly. `scripts/validation/compare_runs.py` and `scripts/validation/verify_change.py` report a paired bootstrap interval (resampling
  molecules within each split), a sign-flip test, and the count of molecules up and down.
- **Two halves.** Molecules are split by a hash into a development half (where choices are made) and a confirmation
  half (read once, for the verdict). Effects read on the half they were chosen on overstated the confirmation
  half's by about 12% (regression slope 0.88).
- **Verdicts per class:** IMPROVED, WORSENS or NOT PROVEN, from whether the class's interval excludes zero.
- **Calibration of the verdict tool.** It detected 6 of 6 constructed controls of known effect. Applied to real
  changes with their signs flipped, it called them "proven" 1.15% of the time, against an allowed 1.67%.
- **Rules fixed before reading.** Every experiment's bar was written in the log before its result was read. When an
  experiment had many variants, the chosen variant was re-read on held-out data.
- **Determinism as the noise floor.** Two identical validation runs give identical per-molecule results, so any
  difference between configurations is the configuration's effect on those molecules, not run-to-run noise.

## 4. The exact replay harness

A full validation run takes one to two hours on Kaggle. To test an idea that only changes the final ranking, the
pipeline can instead dump every candidate of every molecule with all its features (`CANDIDATE_DUMP=True`).
`scripts/validation/replay_final.py` then rebuilds the final 25 guesses from the dump, without RDKit or the pipeline:
- the within-formula re-rank (the same z-scores, weights and vetoes);
- the cross-molecule yields;
- the top-25 cut;
- the mass band;
- the placement rules.

The replay is checked against the run molecule by molecule. On the final dumps it reproduced 1,927 of 1,927
molecules exactly, with zero drift in any weight or score. A new feature column or setting is then evaluated in
seconds per split, which made broad sweeps cheap. A sweep's winner was still confirmed by a real validation
run of the pipeline itself, before any submission.

## 5. Auditing the evaluation

The largest corrections came from finding where validation did not behave like the test. Each of these was found,
measured and fixed:

| issue | effect on the evaluation | how it was found |
|---|---|---|
| a tautomer twin of the answer left in the library | 58 molecules read 0.93 | per-molecule inspection of suspiciously easy wins |
| validation read the forward simulators' scores from a cache that covered only part of each isomer group, mostly the answers | development read about 0.01 too high; in the full test configuration, scoring more rivals costs -0.004 to -0.010 | re-simulating every candidate and replaying with and without the new scores, which reproduced the cached result exactly |
| the "spectral veto" was not applied to cached candidates at all | validation judged the pipeline without one of its components | the veto fired on one split and on none of the others |
| a split hid the answer's documentation, but a new feature read the answer's natural-product references | a weight increase read +0.09 on that split; with the leak fixed, it reads -0.026 | a gain concentrated on one split, then a code read |
| a learned ranker's training lists included the evaluation answers as negatives | that model's held-out reads were biased against the answers | an audit of how its training lists were built |
| validation skipped the external spectral library that the submission matches | the library-match class was judged on another pipeline | an audit of validation against the submission path |
| per-row arrays out of step when the registered sets joined the training data | validation runs on those sets crashed or would have read the wrong rows | a crash, then a length check on every per-row array |
| a feature chosen as the best of 264 variants after reading them | its expected gain (+0.0015) reversed sign (-0.0038) when re-measured fairly | the fair re-measurement above |

Two habits came out of this. A suspiciously large gain on one split is a reason to look for a leak before
celebrating. And any simplification made to speed up evaluation (a cache, a replay, a subsample) needs its own check
that it reproduces the real pipeline.
