# scripts/

Everything that is not the pipeline (`casmi26/`). Each script's docstring states its question, inputs and output.

## validation/: deciding whether a change helps

| script | purpose |
|---|---|
| `verify_change.py` | the decision tool: paired, per-class verdicts (library, pool, PubChem-only) with bootstrap intervals, read on a confirmation half |
| `compare_runs.py` | paired test of two validation runs: per-molecule bootstrap interval and sign-flip test |
| `compare_mixture.py` | leaderboard change predicted from per-split changes at the measured class shares |
| `compare_natural.py`, `compare_record.py`, `compare_test_like.py`, `compare_unseen.py` | the same comparison on specific subsets |
| `verify_report.py`, `board_ledger.py` | per-class scores of several configurations; every submitted version with its board reading and settings |
| `verification_sets.py` | builds the registered benchmark sets in `casmi26/verification_sets/` |
| `replay_final.py` | exact replay of the final top 25 from a candidate dump (no RDKit) |
| `tune_fusion.py`, `learn_pool.py`, `learn_ranker.py` | offline replays of the fusion, used to test and fit settings on dumps |
| `validate_on_kaggle.py`, `validation_driver.py`, `verify_on_kaggle.py`, `collect_kernel.py` | run `casmi26.pipeline`'s validation on Kaggle and collect the per-molecule records |

## build/: models and datasets

| script | builds |
|---|---|
| `np_prior.py` | the natural-product prior over fingerprint bits (Kaggle dataset `casmi26-np-prior`) |
| `external_conflicts.py` | external spectra that copy a training spectrum under another structure (`casmi26-external-conflicts`) |
| `natural_pool.py`, `natural_outside.py` | the external evaluation sets `xpool` and `xout` (`casmi26-natural-pool`, `casmi26-natural-outside`) |
| `set_encoder.py`, `rank_lists.py` | the set encoder, its averaging control and the ranking model, with its training lists (`casmi26-set-encoder-models`; the `--class-loss` variant also needs `window_keys.py`, not included) |
| `build_analog_library.py`, `build_extlib_fraghub.py` | the compressed library for the cross-mass analog search; an external FragHub library |
| `train_ranker.py` | a candidate ranking policy fitted on source-separated training spectra |
| `sim_dump.py`, `sim_enveda.py` | forward-simulator (ICEBERG, GLACIER) predictions kept for study |

## kaggle/: running on Kaggle

| script | purpose |
|---|---|
| `submit.sh` | stages the package as the submission notebook, waits for its run, submits |
| `job_on_kaggle.py`, `test_on_kaggle.py` | run any script, or the tests, in a Kaggle notebook with the competition data mounted |
| `v4b_job.py` | runs the public v4b engine's runner (`casmi26/v4b_runner.py`) as a Kaggle job |

## studies/: one-off analyses

Each answers one question; the findings are summarized in `docs/results.md`.

- **Where the errors are:** `isomer_taxonomy.py`, `isomer_oracle.py`, `isomer_ceiling.py`, `dump_analysis.py`, `dev_profile.py`.
- **Isomer evidence:** `isomer_features.py`, `isomer_class_rules.py`, `isomer_rule_filter.py`, `isomer_chain_filter.py`,
  `isomer_spectral_veto.py`, `isomer_adduct_veto.py`, `isomer_veto_check.py`, `isomer_test_neighbours.py`, `spectral_constants.py`.
- **Learned isomer rankers:** `isomer_gbm.py`, `isomer_gbm2.py`, `isomer_combiner.py`, `isomer_joint.py`, `isomer_joint2.py`.
- **Forward simulators:** `sim_correction.py`, `sim_rules.py`, `sim_variants.py`, `device_patterns.py`.
- **Data and external sources:** `curation_library.py`, `curation_isomers.py`, `curation_hard.py`, `curation_dreams.py`,
  `extlib_false_leads.py`, `mass_band.py`, `adduct_prior.py`, `v4b_pubchem_probe.py`, `v4b_tier_probe.py`.
