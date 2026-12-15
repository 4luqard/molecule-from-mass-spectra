# Understanding the mass spectrometry dataset

**Each row describes one mass-spectrum measurement of a molecule. Your job is to work backward from that measurement to the molecule’s structure.** The same molecule can have several rows because it was measured under different conditions.

The training file has 18 columns. The examples below are invented for teaching.

Imagine having many copies of an unknown LEGO model. You weigh the intact model, break copies apart in controlled ways, and record which pieces appear most often. You then try to reconstruct the original design.

In chemistry, those “models” are molecules, and the pieces detected by the instrument are **charged particles called ions**. The technique is **tandem mass spectrometry**, written **MS/MS** or **MS²**. When liquid chromatography separates the mixture first, it is called **LC-MS/MS**. Collisions with gas can make the selected ions fragment—called **collision-induced dissociation (CID)**. [Waters introduction](https://www.waters.com/nextgen/en/education/primers/the-mass-spectrometry-primer/what-is-ms-and-how-does-it-work.html), [IUPAC definition of CID](https://goldbook.iupac.org/terms/view/C01167).

```mermaid
flowchart LR
    A["Separate the mixture<br/>Liquid chromatography"] --> B["Make charged particles<br/>Ionization"]
    B --> C["Select an ion to investigate<br/>Precursor selection"]
    C --> D["Make it break apart<br/>Fragmentation"]
    D --> E["Measure the resulting ions<br/>MS/MS spectrum"]
```

A spectrum combines signals from many ions undergoing different fragmentation pathways. Its peaks are not a complete pile of pieces from one broken molecule.

The columns describing the measurement are:

| Your column | Scientific meaning / searchable term | In everyday language |
|---|---|---|
| `precursor_mz` | **Precursor ion mass-to-charge ratio**, m/z. | The selected particle’s mass divided by how many charges it carries, before fragmentation. |
| `adduct` | **Precursor adduct / ion form**. | What was added to or removed from the molecule to make the measured ion. |
| `ionization_mode` | **Positive or negative ion mode**. | Whether the instrument measures positively or negatively charged particles. |
| `ms2_mzs` | **Product-ion m/z values**; peak positions. | Where the detected pieces appear along the graph’s horizontal axis. |
| `ms2_normalized_intensities` | **Relative peak intensities**. | How tall each corresponding peak is compared with the strongest peak. |
| `num_peaks` | Number of recorded spectral peaks. | How many sticks appear in the spectrum. |
| `base_peak_intensity` | Original signal of the **base peak**, before normalization. | How strong the biggest signal was before rescaling the graph. |
| `collision_energy_ev` | **Collision energy**, expressed in electronvolts. | The energy setting used to make ions break apart. |
| `instrument_type` | Mass-spectrometer type or description. | Which kind of machine recorded the measurement. |

**m/z needs particular attention.** A singly charged ion with mass approximately 200 Da appears near m/z 200. A doubly charged ion with mass approximately 200 Da appears near m/z 100. Here, **Da**, or **dalton**, is a unit of mass. Negative-ion spectra still conventionally display positive m/z values; the charge sign is recorded separately. [IUPAC mass-spectrometry terminology](https://publications.iupac.org/pac/pdf/asap/pdf/PAC-REC-06-04-06.pdf).

The adduct tells you how the measured ion relates to the underlying molecule, represented by `M`:

| Adduct | Scientific description | Everyday interpretation |
|---|---|---|
| `[M+H]+` | Protonated molecule. | The molecule picked up a proton and carries one positive charge. |
| `[M-H]-` | Deprotonated molecule. | The molecule lost a proton and carries one negative charge. |
| `[M+Na]+` | Sodium adduct. | The molecule is measured with a sodium ion attached. |
| `[M+2H]2+` | Doubly protonated molecule. | It picked up two protons and carries two positive charges. |

This is why **precursor m/z and neutral molecular mass are different quantities**. Your pipeline uses the adduct to convert between them.

Consider this simplified teaching spectrum:

```text
adduct:                     [M+H]+
precursor_mz:               181.0707
ms2_mzs:                    [113.0597, 163.0601, 181.0707]
ms2_normalized_intensities: [0.20,     1.00,     0.10]
```

The two arrays pair by position:

| Peak m/z | Relative intensity | Interpretation |
|---:|---:|---|
| 113.0597 | 0.20 | Signal is 20% as strong as the tallest peak. |
| 163.0601 | 1.00 | This is the **base peak**: the tallest peak. |
| 181.0707 | 0.10 | Signal at the precursor’s m/z remains after fragmentation. |

Plot the first array horizontally and the second vertically, drawing one vertical stick per pair. That gives the spectrum.

In this dataset, normalization makes the tallest peak equal to `1.0`. The intensities do **not** need to sum to one: `0.20` means 20% of the tallest signal, not 20% probability that the molecule contains that fragment. The original base-peak intensity may be missing when a source supplied only normalized measurements. [Competition data dictionary](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data).

The strongest peak need not be the intact precursor. Fragmentation can leave little or no precursor signal. [Waters guide to interpreting spectra](https://www.waters.com/nextgen/en/education/primers/the-mass-spectrometry-primer/interpreting-mass-spectrometer-output.html).

The columns describing the known molecule are:

| Your column | Scientific meaning / searchable term | In everyday language |
|---|---|---|
| `molecular_formula` | **Elemental composition**, such as `C6H12O6`. | An ingredient list: six carbons, twelve hydrogens, six oxygens. |
| `normalized_smiles` | Standardized **SMILES molecular representation**. | A text blueprint describing atoms and how they connect. |
| `inchikey` | **InChIKey**, a compact hash of a chemical identifier. | A lookup code for the structure; you cannot decode it into a blueprint. |
| `inchikey14` | First InChIKey block, identifying molecular connectivity. | A code for grouping the basic molecular skeleton. |

**A formula does not uniquely specify a structure.** For example, ethanol and dimethyl ether both have formula `C2H6O`, but their SMILES are `CCO` and `COC`. Their atoms connect differently. Such molecules are **constitutional isomers**.

SMILES can also write the *same* structure in several ways: `CCO` and `OCC` both describe ethanol. This explains why comparing SMILES strings directly is insufficient for deciding whether two guesses represent the same molecule. [Daylight’s SMILES specification](https://www.daylight.com/dayhtml/doc/theory/theory.smiles.html).

InChIKey’s first block summarizes connectivity; other parts encode additional distinctions, including stereochemistry. Your competition applies tautomer canonicalization before comparing the first blocks. [InChI technical FAQ](https://www.inchi-trust.org/technical-faq/), [competition overview](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview).

The remaining columns preserve provenance and measurement details:

| Your column | Scientific meaning | In everyday language |
|---|---|---|
| `ingest_lib` | Source spectral library. | Which collection supplied this record. |
| `adduct_orig` | Original adduct notation. | What the source wrote before standardization. |
| `collision_energy_orig` | Original collision-energy entry. | The source’s original energy-setting text. |
| `collision_energy_orig_units` | Original energy units or convention. | How to interpret that setting: eV, NCE, V, or unknown. |
| `precursor_error_ppm` | Precursor error against the value implied by the labelled structure and adduct. | How closely the measured weight agrees with the known answer. |

`collision_energy_ev` can contain multiple values because acquisitions at several energies were merged. Its conversion from original units can be approximate, and unresolved values can be missing. [Dataset documentation](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data).

**NCE—normalized collision energy—is a different scale from eV.** An NCE setting of 30 does not simply mean 30 eV for every ion. [Thermo Fisher’s instrument manual](https://assets.thermofisher.com/TFS-Assets/CMD/manuals/man-1323070-exactive-plus-soft-man1323070-en.pdf).

A few further terms will help you connect the data to your pipeline:

| Term | Scientific explanation | Everyday interpretation |
|---|---|---|
| **Isotope** | Atoms of the same element with different neutron counts. | Slightly heavier or lighter versions of the same building block. |
| **Isotopic peaks** | Peaks associated with different isotope compositions. | Extra nearby signals can come from heavier versions of the same ion. |
| **Deisotoping** | Identifying and reducing isotope-related peak groups. | Grouping those related signals rather than treating every one as a different fragment. |
| **Monoisotopic mass** | Mass calculated using specified reference isotopes. | A precise reference weight, rather than an average over isotope mixtures. |
| **ppm** | Parts per million: a relative mass-error scale. | At mass 300 Da, 10 ppm corresponds to 0.003 Da. |
| **Cosine similarity** | Similarity between two spectral vectors. | Whether two spectra put their strong and weak peaks in similar places. |
| **Analog** | A molecule structurally related to another. | A similar blueprint with a chemical modification. |

Isotope patterns can carry useful identifying information, so nearby peaks are not automatically noise. [Waters discussion of isotope patterns](https://www.waters.com/nextgen/en/education/primers/the-mass-spectrometry-primer/interpreting-mass-spectrometer-output.html).

In your current pipeline, these concepts connect directly:

- **Mass shortlisting:** `precursor_mz` and `adduct` estimate the query’s molecular mass; library formulas provide candidate masses.
- **Spectral ranking:** the paired peak arrays describe fragmentation patterns, which are compared using cosine similarity.
- **Analog expansion:** a compatible mass difference suggests a possible edit to a known structure.
- **Prediction:** the output is a ranked list of SMILES structures for each molecule, combining evidence from its spectra.

The labels—SMILES, formula, and structure identifiers—describe known reference molecules. The measured spectra provide the evidence used to identify an unknown one. [Pipeline inputs and spectrum representation](casmi26/pipeline.py#L105).
