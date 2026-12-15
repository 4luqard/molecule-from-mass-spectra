# scripts/

Everything that is not the pipeline itself (`main.py`): the evaluation and statistics tooling, the Kaggle
orchestration, model and data builders, and the one-off research analyses behind the decisions in
[`docs/results.md`](../docs/results.md). Each script starts with a docstring stating its question, inputs and output.

## Evaluation and statistics (start here)

| script | what it does |
|---|---|
| `verify_change.py` | **The decision tool.** Did a change improve the pipeline? Paired, molecule-by-molecule verdicts per class of test molecule (library / pool / PubChem-only), bootstrap intervals, read on a confirmation half the change was not chosen on. |
| `compare_runs.py` | Paired test of two validation runs, molecule by molecule (sign counts, bootstrap interval of the MRR difference). |
| `compare_mixture.py` | Predicts the leaderboard change of a candidate from its per-split changes, weighting each class by its measured share of the test. |
| `verify_report.py` | Per-class MRR@25 and the class-mixture estimate for several configurations at once. |
| `verification_sets.py` | Builds and maintains the registered verification sets (`verification_sets/`): which molecules each holds and why. |
| `board_ledger.py` | Every submitted version with its leaderboard reading and the settings that reproduce it. |
| `tune_fusion.py`, `learn_pool.py` | Exact offline replays of the final ranking from a candidate dump: evaluate new settings in seconds instead of re-running the pipeline. |

## Running on Kaggle

The pipeline needs GPUs, 30 GB of RAM and several public datasets, so validation and tests ran as private Kaggle
notebooks staged from the working tree.

| script | what it does |
|---|---|
| `validate_on_kaggle.py` | Runs `main._validate` for one or more versions/settings in a Kaggle kernel and downloads the per-molecule records into `runs/`. |
| `verify_on_kaggle.py` | Runs the registered verification configurations through `validate_on_kaggle.py`. |
| `validation_driver.py` | The in-notebook driver that `validate_on_kaggle.py` stages. |
| `job_on_kaggle.py` | Runs any script of the repository as a Kaggle job (CPU or GPU) on the competition's datasets. |
| `test_on_kaggle.py` | Runs the test suite in a Kaggle notebook. |
| `collect_kernel.py` | Collects a finished validation kernel's records when the local process that launched it is gone. |
| `submit.sh` | Stages `main.py` as the submission notebook, waits for its run and submits it. |

## Model and data builders

| script | what it does |
|---|---|
| `train_ranker.py` | Fits and evaluates a candidate ranking policy on source-separated training spectra. |
| `learn_ranker.py` | Learns a linear candidate score from a validation run's candidate dump. |
| `np_prior.py` | Learns a natural-product prior over fingerprint bits for ranking PubChem structures. |
| `build_analog_library.py` | Builds the compressed spectral library used by the cross-mass analog search. |
| `build_extlib_fraghub.py` | Builds an external spectral library from public FragHub references. |
| `external_conflicts.py` | Lists external-library spectra that copy a training spectrum under another structure; the final pipeline leaves them out (dataset `casmi26-external-conflicts`). |
| `set_encoder.py` | The set encoder (attention over all of a molecule's spectra), its averaging control and the ranking model: architecture, training and evaluation (dataset `casmi26-set-encoder-models`). Its `--class-loss` variant also needs `window_keys.py`, which is not included. |
| `rank_lists.py` | Builds the ranking model's training lists from validation dumps, with the evaluation molecules removed from the negatives. |
| `sim_dump.py`, `sim_enveda.py` | Run the forward spectrum simulators (ICEBERG, GLACIER) as the pipeline does, keeping their predictions for study. |
| `v4b_runner.py`, `v4b_job.py` | Runner for the public "v4b" ranking engine (by ahmedberatozer), whose list the pipeline fuses as one signal. |

## Research analyses

One-off studies, each answering one question; their findings are summarized in `docs/results.md`.

- **Where the errors are:** `isomer_taxonomy.py` (which isomers the pipeline loses to, and whether a spectrum can
  separate them at all), `isomer_oracle.py` and `isomer_ceiling.py` (how much a perfect within-formula re-rank could
  gain), `dump_analysis.py` (retrieval failures against ranking failures, by class), `dev_profile.py`.
- **Isomer signals:** `isomer_features.py`, `isomer_class_rules.py`, `isomer_rule_filter.py`, `isomer_chain_filter.py`,
  `isomer_spectral_veto.py`, `isomer_adduct_veto.py`, `isomer_veto_check.py`, `isomer_test_neighbours.py`,
  `spectral_constants.py`.
- **Learned isomer rankers:** `isomer_gbm.py`, `isomer_gbm2.py`, `isomer_combiner.py`, `isomer_joint.py`,
  `isomer_joint2.py` (LambdaRank and linear combiners within formula groups, evaluated offline on held-out folds).
- **Simulator studies:** `sim_correction.py`, `sim_rules.py`, `sim_variants.py`, `device_patterns.py` (does each
  instrument leave a measurable pattern on spectra?).
- **Data curation and external data:** `curation_library.py`, `curation_isomers.py`, `curation_hard.py`,
  `curation_dreams.py`, `extlib_false_leads.py`, `mass_band.py`, `adduct_prior.py`, `natural_pool.py`,
  `natural_outside.py` (the last two build the evaluation sets published as `casmi26-natural-pool` and
  `casmi26-natural-outside`), `v4b_pubchem_probe.py`, `v4b_tier_probe.py`.
- **Other comparisons:** `compare_natural.py`, `compare_record.py`, `compare_test_like.py`, `compare_unseen.py`.
