# datasets/

The Kaggle datasets this project built: which of them are published, under which license and why, and how to publish
them. Each folder holds one dataset's description (`README.md`, shown on Kaggle), its settings (`meta.json`) and the
Kaggle metadata generated from both (`dataset-metadata.json`, by `make_metadata.py`).

## What the competition rules allow

The competition's data is licensed "Competition Use and Non-Commercial & Academic Research, CC BY-NC 4.0" (rules,
section 7). It may be used for non-commercial purposes only (4.a), and it may not be published or redistributed to
anyone who did not take part in the competition (4.b). So:

- datasets that contain the competition's spectra, or its training or test rows in any form, stay private;
- models and statistics learned from the data can be shared, under a non-commercial license (CC BY-NC-SA 4.0 here);
- sets built from public CC0 spectral libraries can be shared under CC0 1.0.

## Datasets to publish

| dataset | contents | license | built by |
|---|---|---|---|
| [casmi26-np-prior](https://www.kaggle.com/datasets/turhantas/casmi26-np-prior) | the natural-product prior the final pipeline uses | CC BY-NC-SA 4.0 | `scripts/build/np_prior.py` |
| [casmi26-external-conflicts](https://www.kaggle.com/datasets/turhantas/casmi26-external-conflicts) | external spectra that contradict a training label, which the final pipeline leaves out | CC BY-NC-SA 4.0 | `scripts/build/external_conflicts.py` |
| [casmi26-natural-pool](https://www.kaggle.com/datasets/turhantas/casmi26-natural-pool) | 1,237 spectra of 894 pool natural products absent from training (evaluation set `xpool`) | CC0 1.0 | `scripts/build/natural_pool.py` |
| [casmi26-natural-outside](https://www.kaggle.com/datasets/turhantas/casmi26-natural-outside) | 1,584 spectra of 1,188 PubChem-only structures (evaluation set `xout`) | CC0 1.0 | `scripts/build/natural_outside.py` |
| [casmi26-set-encoder-models](https://www.kaggle.com/datasets/turhantas/casmi26-set-encoder-models) | the set encoder, its averaging control and the ranking model (a new dataset) | CC BY-NC-SA 4.0 | `scripts/build/set_encoder.py`, `scripts/build/rank_lists.py` |
| [casmi26-tune-dumps](https://www.kaggle.com/datasets/turhantas/casmi26-tune-dumps) (optional) | the candidate dumps that `scripts/validation/replay_final.py` replays exactly | CC BY-NC-SA 4.0 | `casmi26/pipeline.py` (`CANDIDATE_DUMP`) |

`casmi26-tune-dumps` holds no spectra, but it does pair each validation molecule (from the training data) with its
answer structure, so publishing it is a judgement call under rule 4.b.

The final pipeline reads three of my datasets: `casmi26-np-prior`, `casmi26-external-conflicts`, and
`casmi26-analog-library`, which stays private (below). Anyone with the competition's data can rebuild that one with
`scripts/build/build_analog_library.py`. `scripts/kaggle/submit.sh` also mounts two private models the final settings do not read
(`casmi26-pool-ranker`, `casmi26-isomer-ranker`), so to run the submission notebook from a fork, rebuild the analog
library and drop those two mounts.

## Kept private

| dataset(s) | why |
|---|---|
| casmi26-analog-library | a compressed copy of every training spectrum (rebuild with `scripts/build/build_analog_library.py`) |
| casmi26-train-enriched, casmi26-train-source-metadata | one row per training spectrum, joined to its public source record |
| casmi26-rank-lists, casmi26-rank-lists-clean | per-molecule training lists of the training data's answers and their candidates |
| casmi-approved-raw-peak-lists, casmi-autoencoder-development, casmi-complete-analog-pairs, casmi-pair-discovery-input | training spectra, or pairs of them (October experiments) |
| casmi26-gen-dumps-a to -m, casmi26-judge-dumps, casmi26-meta-dumps, casmi26-dps-dump, casmi26-pool-rows, casmi26-dumps-index, casmi26-ranker-tables, casmi26-ranker-population, casmi26-residual-tables | about 10 GB of validation dumps (molecules with their answers) used to train rankers that were not adopted |
| casmi26-simdump, casmi26-devsim, casmi26-ensim, casmi26-specveto-members, casmi26-tims-isomer, casmi26-verify-outside, casmi26-probe-tier | per-molecule study data of validation and training molecules |
| casmi26-xpool-engines | rankings produced by other participants' public engines |
| casmi26-extlib-fraghub | 88,560 FragHub spectra whose upstream licenses vary by record |
| casmi26-natural-pubchem | the first PubChem-only evaluation set (125 spectra of 50 structures), superseded by casmi26-natural-outside: it was built before the conflict check, and 94 of the 154 PubChem-only molecules in its source library copy a training spectrum under another structure |
| casmi26-pool-ranker, -pool-ranker2, -isomer-ranker, -meta-ranker, -v3-ranker, -rank-model, -rank-cls-model, -rank-np-model, -neural-twin | models of experiments that were not adopted, or were superseded; shareable under CC BY-NC-SA 4.0 but of little use alone (neural-twin follows Dmitrii Gluzdov's CC BY-NC-SA 4.0 recipe) |
| casmi26-setenc-model, casmi26-rank-model-clean | superseded by casmi26-set-encoder-models; the latter's source also holds per-molecule evaluation files, which stay private |
| six casmi-*-code-* bundles | October code snapshots, superseded by this repository |

## How to publish

1. If you edit a description (`README.md`) or a setting (`meta.json`), regenerate the metadata:
   `python3 datasets/make_metadata.py`.
2. Existing datasets: upload the title, subtitle, description, license and file descriptions. The dataset stays
   private, because every `dataset-metadata.json` here sets `"isPrivate": true`:

   ```bash
   kaggle datasets metadata --update -p datasets/casmi26-np-prior turhantas/casmi26-np-prior
   kaggle datasets metadata --update -p datasets/casmi26-external-conflicts turhantas/casmi26-external-conflicts
   kaggle datasets metadata --update -p datasets/casmi26-natural-pool turhantas/casmi26-natural-pool
   kaggle datasets metadata --update -p datasets/casmi26-natural-outside turhantas/casmi26-natural-outside
   kaggle datasets metadata --update -p datasets/casmi26-tune-dumps turhantas/casmi26-tune-dumps   # optional
   ```

3. The new dataset: its files are staged in `build/kaggle-datasets/casmi26-set-encoder-models/` (git-ignored; the
   set encoder's five files and the clean ranking model's three, with its metadata). Create it, private:

   ```bash
   kaggle datasets create -p build/kaggle-datasets/casmi26-set-encoder-models
   ```

   Creating it also sets its title, subtitle, description, license and file descriptions.

   To stage it again, download those files from `turhantas/casmi26-setenc-model` and `rank_set.pt`,
   `rank_set_config.json` and `rank_set_report.json` from `turhantas/casmi26-rank-model-clean` into the folder, and
   copy `datasets/casmi26-set-encoder-models/dataset-metadata.json` beside them.
4. Check each page on Kaggle, then publish it: the dataset's Settings, Visibility, Public. Or set `"isPrivate": false`
   in its `dataset-metadata.json` and repeat step 2.

Two Kaggle behaviours to keep in mind:

- `kaggle datasets metadata --update` makes a dataset **public** when its metadata has no `isPrivate` field.
- Every version of a public dataset can be downloaded. That is why the set encoder models go into a new dataset rather
  than a new version of `casmi26-rank-model-clean`, whose evaluation files stay private.
