# Acknowledgements and references

The pipeline architecture, the evaluation framework, the analyses and the code in this repository are my own, except
the two pieces named in [`LICENSE`](../LICENSE). As the competition rules allowed, the pipeline also uses public
pretrained models and public data as signals. None of them is included in this repository: they are loaded at run time
from the public Kaggle datasets below, each under its own terms.

| resource | used for | source | license |
|---|---|---|---|
| FPNet fingerprint models | candidate scoring | Kaggle datasets [dmitriigluzdov/casmi26-fold-safe-fpnet](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-fold-safe-fpnet), [ahmedberatozer/casmi26-fpnet-full1](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-fpnet-full1) | not stated ("other") |
| ICEBERG and GLACIER forward simulators, with Ahmed Berat Özer's runners | isomer re-rank | Kaggle datasets [ahmedberatozer/casmi26-iceberg](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-iceberg), [ahmedberatozer/casmi26-glacier](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-glacier); models from [ms-pred](https://github.com/coleygroup/ms-pred) [1], trained on MassSpecGym [2] | not stated ("other") |
| spec2mol | candidate scoring | Kaggle dataset [dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets) | CC BY-NC-SA 4.0 |
| v4b ranking engine (its ranked list is one fused signal) | rank fusion | Kaggle datasets [ahmedberatozer/casmi26-v4b-models](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v4b-models), [ahmedberatozer/casmi26-v2-pool](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v2-pool); includes DreaMS [3] | not stated ("other") |
| PubChem documentation table | candidates by mass, documentation prior | Kaggle dataset [dmitriigluzdov/casmi26-pubchem-popularity-prior](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior), built from PubChem [4] | not stated ("other") |
| natural-product knowledge table | natural-product prior | Kaggle dataset [dmitriigluzdov/casmi26-natural-product-knowledge-table](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-knowledge-table), from COCONUT [5], LOTUS [6] and NPAtlas [7] | not stated ("other") |
| external spectral library | library matching | Kaggle dataset [takumuhata/casmi26-extlib](https://www.kaggle.com/datasets/takumuhata/casmi26-extlib), from GNPS [8], MassBank [9] and MoNA | CC0 1.0 |
| identity-disjoint validation folds | cross-validation splits | Kaggle dataset [dmitriigluzdov/casmi26-identity-disjoint-validation-folds](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-identity-disjoint-validation-folds) | not stated ("other") |
| competition data and metric | training, scoring | [the competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) (data not included here), [metric notebook](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank) | competition rules |
| RDKit | cheminformatics | [rdkit.org](https://www.rdkit.org) | BSD 3-Clause |

The CC BY-NC-SA 4.0 dataset restricts commercial use: anyone reusing this pipeline commercially would need to replace
that component.

## References

1. S. Goldman, J. Li, C. W. Coley. Generating molecular fragmentation graphs with autoregressive neural networks.
   *Analytical Chemistry* 96, 3419-3428 (2024).
2. R. Bushuiev et al. MassSpecGym: a benchmark for the discovery and identification of molecules. *NeurIPS 2024
   Datasets and Benchmarks Track* (2024).
3. R. Bushuiev et al. Self-supervised learning of molecular representations from millions of tandem mass spectra
   using DreaMS. *Nature Biotechnology* (2025).
4. S. Kim et al. PubChem 2023 update. *Nucleic Acids Research* 51, D1373-D1380 (2023).
5. M. Sorokina, P. Merseburger, K. Rajan, M. A. Yirik, C. Steinbeck. COCONUT online: Collection of Open Natural
   Products database. *Journal of Cheminformatics* 13, 2 (2021).
6. A. Rutz et al. The LOTUS initiative for open knowledge management in natural products research. *eLife* 11, e70780
   (2022).
7. J. A. van Santen et al. The Natural Products Atlas 2.0: a database of microbially-derived natural products.
   *Nucleic Acids Research* 50, D1317-D1323 (2022).
8. M. Wang et al. Sharing and community curation of mass spectrometry data with Global Natural Products Social
   Molecular Networking. *Nature Biotechnology* 34, 828-837 (2016).
9. H. Horai et al. MassBank: a public repository for sharing mass spectral data for life sciences. *Journal of Mass
   Spectrometry* 45, 703-714 (2010).
