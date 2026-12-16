Spectra in a public external MS/MS library that are near-identical (cosine 0.95 or more) to a spectrum of the
competition's training data, but labelled with a different structure. Either one of the two labels is wrong, or the two
structures cannot be told apart by their spectra; either way, matching a query against the external copy can only
contradict what the training data already says.

Part of my solution to the
[Enveda CASMI 2026 competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
(molecule identification from MS/MS spectra; bronze medal, rank 714 of 7,275). The final pipeline leaves these spectra out of the
external library it matches against (`EXTERNAL_CONFLICTS` in `casmi26/pipeline.py` at
[github.com/4luqard/molecule-from-mass-spectra](https://github.com/4luqard/molecule-from-mass-spectra)).

## File

`external_conflicts.parquet`: 136 rows, covering 126 external structures and 124 training structures.

| column | meaning |
|---|---|
| `dataset` | the external library: `casmi26-extlib` is [takumuhata/casmi26-extlib](https://www.kaggle.com/datasets/takumuhata/casmi26-extlib) |
| `external_row` | the spectrum's row in that library, in the order the pipeline reads it (`_external_library` in `casmi26/pipeline.py`) |
| `inchikey14` | the external spectrum's structure (first 14 characters of its InChIKey) |
| `conflict` | its best cosine with a training spectrum of another structure (0.95 to 1.0) |
| `conflict_key` | that training spectrum's structure (InChIKey14) |
| `own` | its best cosine with a training spectrum of its own structure; 0 where training has none |

## How it was built

By `scripts/build/external_conflicts.py`. Each external spectrum is compared with the training spectra whose structure's
mass lies within 10 ppm of its own, by the cosine of binned spectra (0.01 Da bins, as the pipeline's library matching
compares them). Structures are compared by identity group: tautomers and other forms the competition's metric reads as
one structure count as the same. A spectrum is listed when its best match with another structure reaches 0.95 and
beats its best match with its own.

## License

CC BY-NC-SA 4.0: non-commercial use only. The list is derived from comparisons with the competition's training data
(licensed CC BY-NC 4.0 for non-commercial use, and not included here) and from a CC0 external library.
