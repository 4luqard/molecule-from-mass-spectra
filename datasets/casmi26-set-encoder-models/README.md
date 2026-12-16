Neural models that read all of a molecule's MS/MS spectra jointly to predict its structure's fingerprint, and a
version fine-tuned to rank candidate structures. They were built and tested for my solution to the
[Enveda CASMI 2026 competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
(molecule identification from MS/MS spectra; bronze medal, rank 714 of 7,275). The code is `scripts/build/set_encoder.py` at
[github.com/4luqard/molecule-from-mass-spectra](https://github.com/4luqard/molecule-from-mass-spectra), with a
summary of the study in its `docs/results.md`.

## The question

A test molecule comes with 1 to 16 spectra (different adducts, polarities and collision energies). The usual practice
predicts a fingerprint from each spectrum and averages the predictions. The set encoder instead lets the spectra attend
to each other, so that information split across them can be combined before the prediction.

## Models

| file | model | parameters |
|---|---|---|
| `setenc_set.pt` | **set encoder**: a shared spectrum encoder, then 2 attention layers over the molecule's spectra with a molecule token | 2.75M |
| `setenc_average.pt` | **control**: the same spectrum encoder, each spectrum's fingerprint logits averaged (late fusion) | 2.16M |
| `rank_set.pt` | **ranking model**: the set encoder plus a candidate head, fine-tuned to rank the true structure above its isomers; a dict with `base` and `head` state dicts | encoder + 2.28M head |

- Inputs per spectrum: its 48 most intense peaks (m/z, neutral loss from the precursor, square-root relative
  intensity), the precursor m/z, adduct (30 types, listed in `setenc_config.json`), polarity, collision energy in eV
  (missing values flagged), a merged-spectrum flag and the instrument class (timsTOF, Orbitrap, QTOF, ion trap, other).
- Spectrum encoder: a peak MLP and 3 transformer layers (width 192, 6 heads).
- Output of the encoders: logits for a 2,048-bit Morgan fingerprint (radius 2). The ranking model embeds a
  candidate's Morgan (2,048 bits) and hashed atom-pair (2,048 bits) fingerprints and scores it against the spectra in
  a 256-dimensional space.

## Training

- Encoders: 266,462 molecules (2,299,403 spectra) of the competition's training data, 3 epochs on CPU, binary
  cross-entropy on the fingerprint. Every molecule I used for evaluation (4,983 identity groups) was left out. The set
  encoder stopped at 95% of its schedule (time budget); the control ran to the end.
- Ranking model: warm-started from `setenc_set.pt`, 2 epochs ranking each training molecule's true structure above the
  same-formula candidates my pipeline proposed for it (32 sampled negatives per list, 213,144 molecules), with every
  evaluation molecule removed from the negatives.

## Results

- In the proof of concept (the same architectures trained on 80,000 molecules, read on a held-out fold's molecules
  with two or more spectra), the set encoder beat the averaging control at placing the true structure first among
  same-formula candidates: MRR +0.025 [+0.021, +0.029]. The published models are the full-scale versions.
- Ranking model on 11,411 held-out molecules' lists: MRR 0.574, against 0.287 for the encoder's plain fingerprint
  similarity. The warm-start encoder had trained on those molecules' spectra, so this read is optimistic.
- Neither improved the full competition pipeline, whose forward-simulator evidence already orders isomers better, so
  neither was used in the final submission. They are published as research artifacts.

## Loading

```python
import json, sys, torch
sys.path.insert(0, "scripts")          # in a clone of the repository
import set_encoder as se

config = json.load(open("setenc_config.json"))
model = se.build_models(len(config["adducts"]))("set")
model.load_state_dict(torch.load("setenc_set.pt", map_location="cpu"))

state = torch.load("rank_set.pt", map_location="cpu")
base, head = se.build_models(len(config["adducts"]))("set"), se.build_rank_head()()
base.load_state_dict(state["base"]); head.load_state_dict(state["head"])
```

All three files load strictly with the repository's `set_encoder.py` (checked before publishing). `Batcher` and
`predict` in that file show how spectra are encoded as inputs.

## Files

- `setenc_set.pt`, `setenc_average.pt`, `setenc_config.json`: the encoders and their shared configuration.
- `set_encoder_set_report.json`, `set_encoder_average_report.json`: their training reports (data counts, losses).
- `rank_set.pt`, `rank_set_config.json`, `rank_set_report.json`: the ranking model, its configuration and its
  training report.

## License

CC BY-NC-SA 4.0: non-commercial use only. The models were trained on the competition's data, which is licensed
CC BY-NC 4.0 for non-commercial use (and not included here). Candidate lists for the ranking model came from my
pipeline's candidate pool and PubChem tables.
