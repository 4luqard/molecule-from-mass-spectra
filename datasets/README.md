# datasets/

Cards of the Kaggle datasets this project published. Each folder holds the description shown on Kaggle (`README.md`),
its settings (`meta.json`: title, license, visibility, file and column descriptions) and the Kaggle metadata generated
from both (`dataset-metadata.json`, by `python3 datasets/make_metadata.py`).

## Published

| dataset | contents | license | built by |
|---|---|---|---|
| [casmi26-np-prior](https://www.kaggle.com/datasets/turhantas/casmi26-np-prior) | natural-product prior used by the final pipeline | CC BY-NC-SA 4.0 | `scripts/build/np_prior.py` |
| [casmi26-external-conflicts](https://www.kaggle.com/datasets/turhantas/casmi26-external-conflicts) | external spectra contradicting a training label, left out by the final pipeline | CC BY-NC-SA 4.0 | `scripts/build/external_conflicts.py` |
| [casmi26-natural-pool](https://www.kaggle.com/datasets/turhantas/casmi26-natural-pool) | 1,237 spectra of 894 pool natural products absent from training (set `xpool`) | CC0 1.0 | `scripts/build/natural_pool.py` |
| [casmi26-natural-outside](https://www.kaggle.com/datasets/turhantas/casmi26-natural-outside) | 1,584 spectra of 1,188 PubChem-only structures (set `xout`) | CC0 1.0 | `scripts/build/natural_outside.py` |
| [casmi26-set-encoder-models](https://www.kaggle.com/datasets/turhantas/casmi26-set-encoder-models) | set encoder, averaging control and ranking model | CC BY-NC-SA 4.0 | `scripts/build/set_encoder.py`, `scripts/build/rank_lists.py` |

`casmi26-tune-dumps` (the candidate dumps `scripts/validation/replay_final.py` replays) has a card but stays private: it
pairs validation molecules from the training data with their answers.

## What the competition rules allow

The competition data is licensed CC BY-NC 4.0 for non-commercial use (rules 7, 4.a) and may not be redistributed to
non-participants (4.b). So datasets that hold its spectra or per-row training or test data stay private; models and
statistics learned from it are published under CC BY-NC-SA 4.0; sets built from public CC0 libraries under CC0 1.0.

The other 57 datasets stay private: the compressed copy of the training spectra the pipeline reads (`casmi26-analog-library`;
rebuild with `scripts/build/build_analog_library.py`), training rows joined to their public records, training lists and
about 10 GB of validation dumps (molecules with their answers), simulator outputs and other per-molecule study data,
rankings by other participants' engines, a FragHub library with per-record licenses, `casmi26-natural-pubchem`
(superseded by `casmi26-natural-outside`, built before the conflict check), models of experiments not adopted or
superseded (including the two the set encoder models were drawn from), and October code snapshots.

## Updating a card

Edit its `README.md` or `meta.json`, run `python3 datasets/make_metadata.py`, then
`kaggle datasets metadata --update -p datasets/<slug> turhantas/<slug>`. Visibility follows `meta.json`'s `"public"`;
the CLI makes a dataset public when `isPrivate` is missing, so `make_metadata.py` always writes it.
