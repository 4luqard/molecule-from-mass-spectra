A logistic-regression prior that scores how much a structure looks like a known natural product, from the 10,226
fingerprint bits that FPNet predicts. It is part of my solution to the
[Enveda CASMI 2026 competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
(molecule identification from MS/MS spectra; bronze medal, rank 714 of 7,275). The code is at
[github.com/4luqard/molecule-from-mass-spectra](https://github.com/4luqard/molecule-from-mass-spectra).

## How the pipeline uses it

Besides its curated natural-product pool, the pipeline proposes for every molecule the PubChem structures of the right
mass that the pool lacks. This prior re-ranks those PubChem-only candidates: its score, standardized within the
molecule's candidate window, is added at weight 2.0 (`NP_PRIOR` and `TIER_NP_PRIOR` in `casmi26/pipeline.py`).

## Files

- `np_prior.npy`: 10,227 float32 values: one weight per fingerprint bit, then the bias. A structure's score is
  `bits @ weights[:-1]`, where `bits` is its 0/1 fingerprint in the bit order of the PubChem tables of
  [dmitriigluzdov/casmi26-pubchem-popularity-prior](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior)
  (the layout FPNet predicts). The bias does not change a ranking, and the pipeline leaves it off.
- `np_prior.json`: the fit report.

## How it was trained

By `scripts/build/np_prior.py`, in 1,553 mass windows centred on natural products of the candidate pool:

- positives (151,446) are the window's PubChem structures flagged as natural products (in COCONUT, LOTUS or NPAtlas);
- negatives (241,708) are the window's structures that the pool lacks and no natural-product database flags.

Both sides' fingerprints come from the same table, so the model cannot learn how either list was made. The
competition's 250 timsTOF example molecules, on which the pipeline was evaluated, were left out. The windows were split
into a fitting set and a held-out set: AUC 0.971 on the fitting windows, 0.960 on the held-out windows, and 0.939
within held-out windows, which is how the pipeline uses the prior (among candidates of the same mass).

## License

CC BY-NC-SA 4.0: non-commercial use only. The prior was learned from the candidate pool
([ahmedberatozer/casmi26-v2-pool](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v2-pool)) and the PubChem
tables above (built from PubChem, COCONUT, LOTUS and NPAtlas), with the competition's data, licensed CC BY-NC 4.0 for
non-commercial use, used to set aside its evaluation molecules.
