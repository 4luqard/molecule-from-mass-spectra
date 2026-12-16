Public MS/MS spectra of 1,188 structures that PubChem holds but neither the competition's training data nor its
candidate pool does: 1,584 spectra from
[takumuhata/casmi26-extlib](https://www.kaggle.com/datasets/takumuhata/casmi26-extlib) (CC0).

About a quarter of the hidden test molecules are of this kind ("PubChem-only"): the answer can only come from PubChem's
much larger candidate lists. No model trained on the competition's data has seen these structures, so methods can be
compared on them fairly. I used them as the registered evaluation set `xout` in my solution to the
[Enveda CASMI 2026 competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
(bronze medal, rank 714 of 7,275; code at [github.com/4luqard/molecule-from-mass-spectra](https://github.com/4luqard/molecule-from-mass-spectra)).

## Files

- `natural_outside.parquet`: one row per spectrum, in the column layout of the competition's `train.parquet`
  (`normalized_smiles`, `inchikey`, `inchikey14`, `molecular_formula`, `adduct`, `precursor_mz`, `ms2_mzs`,
  `ms2_normalized_intensities`, collision energy, instrument, ...) plus `spectrum_id` and `external_row`, the
  spectrum's row in the source library.
- `xout_queries.parquet`: the same spectra as queries, in the column layout of the competition's `test.parquet`, with
  the structure's InChIKey14 as `molecule_id`.
- `natural_outside.json`: the selection summary, including the structures' PubChem documentation levels (records and
  PubMed articles): most are poorly documented (793 of 1,188 in the lowest of four levels).

Almost all Orbitrap spectra (LC-ESI-Orbitrap 1,582 of 1,584); 1,544 positive and 40 negative mode. The most common
adducts are [M+H]+ (1,101), [M+Na]+ (217) and [M+NH4]+ (158).

## How it was built

By `scripts/build/natural_outside.py`. A structure is kept when it is in neither the training data nor the candidate pool
([ahmedberatozer/casmi26-v2-pool](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v2-pool)), compared both by
InChIKey14 and by the structure key the competition's metric uses; when PubChem holds it within 10 ppm of its
formula's mass; and when RDKit reads it as a neutral single-component molecule. A spectrum is kept when its adduct is
one the test uses and its precursor m/z lies within 10 ppm of the structure's mass; spectra listed in
[casmi26-external-conflicts](https://www.kaggle.com/datasets/turhantas/casmi26-external-conflicts) are left out.
Structures were drawn by a hash of their key, natural products first (by PubChem's natural-product flags). None of
them is in MassSpecGym (the forward simulators' training data), so the set is unseen by every model used.

## License

CC0 1.0, as its source library. The selection was made against the competition's training data, the candidate pool
and PubChem, none of which is included.
