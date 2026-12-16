Public MS/MS spectra of 894 natural products that the competition's candidate pool holds but its training data does
not: 1,237 spectra from [takumuhata/casmi26-extlib](https://www.kaggle.com/datasets/takumuhata/casmi26-extlib) (CC0).

About 40% of the hidden test molecules are of this kind: no public reference spectrum, but present in the candidate
pool. Because none of these structures is in the training data, no model trained on it has seen them, so methods can
be compared on them fairly. I used them as the registered evaluation set `xpool` in my solution to the
[Enveda CASMI 2026 competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
(bronze medal, rank 714 of 7,275; code at [github.com/4luqard/molecule-from-mass-spectra](https://github.com/4luqard/molecule-from-mass-spectra)).

## Files

- `natural_pool.parquet`: one row per spectrum, in the column layout of the competition's `train.parquet`
  (`normalized_smiles`, `inchikey`, `inchikey14`, `molecular_formula`, `adduct`, `precursor_mz`, `ms2_mzs`,
  `ms2_normalized_intensities`, collision energy, instrument, ...) plus `spectrum_id` and `external_row`, the
  spectrum's row in the source library.
- `xpool_queries.parquet`: the same spectra as queries, in the column layout of the competition's `test.parquet`, with
  the structure's InChIKey14 as `molecule_id`.
- `natural_pool.json`: the selection summary (adducts, instruments, documentation levels, and what was left out).

Mostly Orbitrap spectra (LC-ESI-Orbitrap 1,035, LC-ESI-QFT 187); 1,070 positive and 167 negative mode. The most
common adducts are [M+H]+ (706), [M-H]- (163) and [M+NH4]+ (162).

## How it was built

By `scripts/build/natural_pool.py`. A structure is kept when RDKit reads it as a neutral single-component molecule, the
candidate pool ([ahmedberatozer/casmi26-v2-pool](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v2-pool):
the training structures plus COCONUT) holds it, and no training structure shares its identity (tautomers and other
forms the competition's metric reads as one structure count as one). A spectrum is kept when its adduct is one the test
uses and its precursor m/z lies within 10 ppm of the structure's mass; spectra listed in
[casmi26-external-conflicts](https://www.kaggle.com/datasets/turhantas/casmi26-external-conflicts) are left out. The 9
structures that MassSpecGym (the forward simulators' training data) holds were also removed, so the set stays unseen
by every model used.

## License

CC0 1.0, as its source library. The selection was made against the competition's training data and the candidate
pool, neither of which is included.
