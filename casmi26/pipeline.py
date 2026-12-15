#!/usr/bin/env python3
"""Structure identification from MS/MS spectra (Enveda CASMI 2026, Kaggle): the full pipeline.

For each test molecule (1-16 MS/MS spectra from one timsTOF instrument) the pipeline returns 25 candidate structures,
best first, scored by MRR@25. It is a retrieve-then-rank system; every stage below is a function of this file.

1. Library matching (_library_guesses): binned spectra (BIN_WIDTH) compared by cosine with the training library and
   with a public external library (EXTERNAL_LIBRARY); a confident match is usually the answer.
2. Candidate retrieval by mass: every structure of the molecule's neutral mass (PUBCHEM_PPM) from PubChem and from a
   curated candidate pool (_documented, _fingerprinted, _pubchem_fingerprinted).
3. Candidate scoring: FPNet, a public network predicting a molecular fingerprint from the spectrum (_fpnet_logits),
   scores each structure; a learned linear score (FPNET_LEARNED, _pool_features) adds documentation priors (PubChem
   records, natural-product databases), cross-mass analog support (_spectral_analogs), fragment explainability
   (_fragment_scores) and a second spectrum-to-structure model (_spec2mol_scores).
4. Rank fusion (_fused_scored): weighted reciprocal-rank fusion of the documented list, the pool list, the PubChem
   tier and a public ranking engine's list (ENGINE_V4B), each weight with an offset (FPNET_OFFSET).
5. Isomer re-rank (_fragment_reranked): within each molecular formula, members are reordered by the fused score plus
   fragment explainability, the similarity of forward-simulated spectra (_simulated: ICEBERG and GLACIER) to the
   measured ones, and a fragmentation-chain term, standardized within the formula; chemically implausible members
   (ISOMER_VETOES, adduct vetoes, SPECTRAL_VETO) go below the rest.
6. Placement (_neighbours_yielded, _mass_banded, _documented_placed): duplicate leads across molecules yield,
   guesses outside the instrument's mass-error band drop, and confident library matches lead the final 25.

Every behaviour is a module-level setting (the constants below), so validation runs can override any of them.

Running: as a Kaggle notebook (scripts/kaggle/submit.sh) it writes submission.csv for the hidden test (_submit). Locally,
or through scripts/validation/validate_on_kaggle.py, _validate scores held-out molecules instead: identity-disjoint splits of the
training data and registered verification sets (casmi26/verification_sets/), each standing for one class of test molecule,
with per-molecule records saved to runs/ for the paired statistics of scripts/validation/verify_change.py and
scripts/validation/compare_runs.py.
"""
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import mmap
import multiprocessing
import os
import pickle
import re
import subprocess
import sys
import threading
import time
import zlib
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
from functools import lru_cache, partial
from itertools import repeat
from pathlib import Path

# Bound both numerical kernels and metric workers to the local CPU budget.
for _thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_thread_variable] = str(min(4, int(os.environ.get(_thread_variable, "4"))))

import numba
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rich.console import Console
from rich.progress import track
from scipy import sparse
from scipy.sparse.csgraph import connected_components

try:
    _rdkit_version = importlib.metadata.version("rdkit")
except importlib.metadata.PackageNotFoundError:
    _rdkit_version = None
if _rdkit_version not in ("2026.3.3", "2026.03.3"):
    if not Path("/kaggle/input").is_dir():
        raise ImportError("Install requirements.txt: ranking requires the metric's rdkit==2026.3.3")
    # Install before importing RDKit; an incompatible preinstalled wheel also needs replacing. The wheel is looked for
    # by this interpreter's tag, as a pinned image may run another Python than Kaggle's latest (SIMULATORS need 3.12).
    _wheel = f"rdkit-2026.3.3-cp{sys.version_info.major}{sys.version_info.minor}-*.whl"
    subprocess.run([
        sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--force-reinstall",
        f"--find-links={next(Path('/kaggle/input').rglob(_wheel)).parent}", "rdkit==2026.3.3",
    ], check=True)
    importlib.invalidate_caches()
import rdkit
if rdkit.__version__ != "2026.03.3":
    raise RuntimeError("RDKit is already imported with another version; restart with rdkit==2026.3.3")
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from casmi26.reranker import Candidate, CandidateRanker, ChemistryCache, Evidence, canonical_key, rank_candidates
from casmi26.spectral_features import modified_cosines

SEED = 13
TOP_K = 25  # most guesses the competition accepts per molecule
MZ_TOLERANCE_PCT = 0.001  # percent of the m/z or mass matched, i.e. 10 ppm
BIN_WIDTH = 0.01  # m/z width of the fragment bins spectra are compared in
N_BINS = round(5_000 / BIN_WIDTH)  # past every train fragment; heavier ones share the last bin
SHIFTED_SHARE = 0.5  # share of each parent peak's intensity fixed transfer moves by its analogs' mass shift
BATCH_ROWS = 16_384  # train spectra per slice, bounding the memory of a slice
RANK_ROWS = 1_000_000  # most shortlisted train rows ranked at once, bounding the memory ranking takes
SIMILARITY_PAIRS = 250_000  # bound pair-index arrays even when a query has many replicate spectra
READ_AHEAD = 1  # row groups decoded in a thread ahead of the one in use; a second one costs 0.7 GB, saving no time
COPY_COSINE = 0.99  # spectra of a molecule this cosine-similar across libraries are copies of one record
N_FOLDS = 3  # CV folds, run locally only
VALIDATION_MOLECULES = 400  # molecules held out, and scored in each CV fold; scoring a whole fold takes hours
TEST_LIKE = "enveda-np-examples"  # "the closest library to the test set": common natural products measured on the
# test set's instruments and processed by its pipeline (the competition's data page)
TEST_LIKE_SPLIT = "np"  # the validation split of TEST_LIKE's molecules, held out of every library as the holdout is
TEST_LIKE_NOVEL_SPLIT = "novel"  # TEST_LIKE's molecules again, every source of theirs out of every library and de novo
TEST_LIKE_OUTSIDE_SPLIT = "outside"  # TEST_LIKE's molecules as novel guesses them, each answer also out of the pool and
# read by both PubChem lists as OUTSIDE_CITED documented and no natural product: the test's class 2 answers only
# PubChem holds, about half of it by the composition fits (docs/own-beams.md), which no other split holds
EXTERNAL_LIBRARY: tuple = (("takumuhata", "casmi26-extlib"),)  # (owner, dataset) of public spectral libraries outside train whose spectra join the
# library, matched as train's are: takumuhata/casmi26-extlib holds 200,724 Orbitrap spectra of 151,338 structures,
# 143,966 in neither the pool nor train, and spectra of 78 of the timsTOF panel's 265 molecules. Validation keeps them in
# every split's library, as a test molecule with no train spectrum may have someone else's; () adds none
EXTERNAL_ADDUCTS = {"[M+H-H2O]+": "[M-H2O+H]+", "[M+H-2H2O]+": "[M-2H2O+H]+"}  # their spellings of train's adducts
EXTERNAL_PPM: float | None = 20.0  # an external spectrum stays only if a common ion of its structure (an adduct, dimer
# or double charge) lies this close to its precursor: 1,571 of takumuhata's 194,856 (0.8%) lie nowhere near one, a record
# whose precursor contradicts its structure; None keeps them
EXTERNAL_HELD = False  # whether EXTERNAL_LIBRARY's structures count as held where penalties and the pool's features ask
# (PUBCHEM_SEEN_PENALTY, the seen and held features): read so, ext2 lost the panel 0.02, an Orbitrap spectrum that does
# not match a timsTOF query saying little; off, its spectra only add matches
EXTERNAL_FIRST: float | None = 0.9  # a library match whose structure only EXTERNAL_LIBRARY's spectra hold in this
# library leads the guesses where its cosine reaches this: such a structure is mostly outside the pool, so its match,
# yielding its place as any library match does (PUBCHEM_BELOW), never reached the 25; None places it so
EXTERNAL_OVER_TRAIN: float | None = None  # with EXTERNAL_FIRST, an external match leads only where its cosine beats the
# molecule's best train match's by this much: a test answer with a train spectrum matches it best and keeps its place,
# where ext4 put external isomers of similar spectra over it (frecord -0.037); None asks nothing of train's
EXTERNAL_SEPARATE = True  # EXTERNAL_LIBRARY's spectra are matched apart from train's, only for EXTERNAL_FIRST's lead:
# joined to the library they changed the library ranks and cosines the pool's learned score reads (ext3: most window
# isomers changed, library class -0.034 on the stand-ins); False joins them, as ext1 to ext3 read them
EXTERNAL_CONFLICTS: tuple | None = ("turhantas", "casmi26-external-conflicts", "external_conflicts.parquet")  # (owner, dataset, file) listing external spectra (external_row) that copy a
# train spectrum, cosine 0.95 or more, under another structure (scripts/build/external_conflicts.py): one label is wrong, and
# leaving the copy out keeps train's reading; None keeps them
VERIFICATION_SETS = "verification_sets"  # beside pipeline.py: registry.json, which names the sets of molecules validation
# guesses beyond TEST_LIKE's and each split of them, and their molecules' files. A set is an entry of it, so adding or
# removing one touches no code and no other set's results (docs/verification-v2.md)
VERIFICATION_CONDITIONS = {  # what a registered split withholds: (out of every library as far as, outside, lowdoc)
    "novel": ("molecule", False, False),  # as a test molecule of class 2 the pool holds: its every source, in any library
    "outside": ("molecule", True, False),  # and out of the pool too, as one only PubChem holds (_OUTSIDE)
    "lowdoc": ("molecule", False, True),  # as novel, its answer poorly documented (_LOWDOC)
    "record": ("source", False, False),  # its other sources in the library, as a rare test molecule of class 1
    "recordlow": ("source", False, True),  # and its answer poorly documented (_LOWDOC)
}
TEST_ADDUCTS = ("[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-",
                "[M+CH2O2-H]-", "[M+Cl]-")  # the data page's adducts of the test's spectra, the ones a registered
# molecule's spectra are drawn from
KNOWN_ENERGY = ("eV", "NCE", "V")  # collision_energy_orig_units of a spectrum whose energy the simulators can read; the
# test's are all eV, and a spectrum without one is compared with their merged prediction, which costs them half their
# worth on the development set (docs/verification-v2.md)
VALIDATION_ALL_MODELS = False  # validation reads every molecule with all FPNets and full1, those that saw it too: an unfair
# upper bracket of the test's evidence, for asking whether a verdict depends on how strong the evidence is
VALIDATION_DISTINCT = False  # validation keeps METRIC_DISTINCT, as the test does
VALIDATION_SIMULATORS = False  # validation keeps SIMULATORS: hours of a GPU, or SIMULATOR_CACHED_ONLY's lookups
TEST_LIKE_LOWDOC_SPLIT = "lowdoc"  # TEST_LIKE's molecules as novel guesses them, each answer read as OUTSIDE_CITED
# documented by the pool and both PubChem lists, its natural-product flag kept (COCONUT holds it): the test's in-pool
# class 2 answers, far less documented than the panel's, on which documentation alone scored 0.193 on the board
OUTSIDE_CITED = 0.0  # ln(1 + substance records) + ln(1 + PubMed articles) of an outside or lowdoc split's answer
VALIDATION_SPLITS = ""  # the splits _validate scores, joined by "|" ("fold1|fold2"), so one validation can be shared
# between kernels; empty scores every split
NATURAL_MOLECULES = 0  # natural products (answers among FPNET_POOL's COCONUT structures) of each CV fold scored beyond
# its VALIDATION_MOLECULES, as split natural<k> from the fold's library; 0 scores none
NATURAL_SKIP = 0  # of those, how many to pass over first, for a set no earlier change was chosen on
VALIDATION_LOGITS_ONLY = False  # _validate only computes FPNet's logits of the molecules it would score, into
# FPNET_CACHE, and stops: a GPU kernel does that in minutes, then a CPU kernel (fast at library matching) scores them
# rule: like test molecules in no public library, they can only be found de novo
ANALOG_CACHE: Path | None = None  # where _analog_rankings keeps its rankings between runs; _validate sets it
FPNET_CACHE: Path | None = None  # where _fpnet_logits keeps validation molecules' logits between runs; _validate sets it
CANDIDATE_DUMP = False  # validation: keep every scored molecule's candidates with their features (CANDIDATES), saved
# beside its records as candidates.parquet, to tune their ranking offline; with each molecule's fused window as the
# re-rank read it, the steps after it and its final guesses, which scripts/validation/replay_final.py replays (_dump_windows)
CANDIDATE_DEPTH = 300  # most pool structures by f.z, and PubChem ones by documentation, a molecule's dump keeps
CANDIDATES: list | None = None  # the dump's rows while _validate collects them; None collects none
_CANDIDATE_SPLIT: str | None = None  # the split _validation_ranks is guessing, labelling the dump's rows
RUNS_DIR = Path("runs")  # where _validate saves each run's per-molecule scores, which scripts/validation/compare_runs.py tests
VALIDATION_PROCESSES = 1  # splits _validate scores at once, each in a forked process: Kaggle's 30 GB hold 4
CODE_FILES = ("pipeline.py", "metric.py", "reranker.py", "spectral_features.py", "denovo.py", "formula_from_mass.py",
              "formula_from_spectrum.py", "formula_lists.py", "formula_scoring.py")  # what a validation run can run
N_JOBS = min(4, os.cpu_count() or 1)  # leave the same bound locally and on Kaggle
PARENT_LIMIT = 50  # analog parent/transformation pairs considered before candidate ranking
FITTED_RANKER = False  # rank candidates by the policy fitted offline instead of by spectral cosine alone
ANALOGS = False  # shortlist library molecules as parents of analogs gaining or losing _groups(), ranked by cosine;
# off since PubChem guesses lead: without analogs and de novo guesses, novel loses 2 molecules of 250 (not proven)
ANALOGS_MERGED = TOP_K  # analogs ranked among the library molecules by cosine; later ones take free places only
ANALOGS_BELOW = 0.7  # best library cosine under which analogs merge; from it, every analog takes free places only
ANALOG_GROUPS = "base"  # groups analogs gain or lose: "base", SUBSTITUENTS; "more", MORE_SUBSTITUENTS too
ANALOG_TIES = "prior"  # how analogs tied on their parent's cosine are ordered: "none", in the order they are made;
# "predicted", by the cosine of the spectrum denovo.guesses predicts them; "prior", by how common their Morgan
# environments are among the library's molecules (_environment_prior)
MORGAN_RADIUS = 2  # of the environments _environment_prior counts
DENOVO_ANALOGS = True  # hand the analogs ANALOGS would rank to denovo.guesses, to be ranked as its candidates are
DENOVO = False  # guess each molecule a few de novo molecules of its first formulas (denovo.py), placed by PLACEMENT
PLACEMENT = "beaten_free"  # "beaten": right after the library guesses holding a copy of the molecule's spectrum (cosine
# COPY_COSINE) when their best cosine beats the next library guess's, else in free places only; "confident": first
# when the best library guess's cosine is below NOVEL_FIRST_BELOW, else right after it when their best cosine
# reaches NOVEL_CONFIDENT, else in free places only; "after": first then,
# else right after the NOVEL_AFTER best; "copies": right after the library guesses with a copy of the molecule's
# spectrum (cosine COPY_COSINE) when the next one's cosine is below NOVEL_FIRST_BELOW, else last; "below": first
# then, else among the library's guesses by their own cosines; "cosine": by their own cosines only; "last": last.
# "beaten_free": the best one as "beaten", the rest in free places only.
# Public LB (shortlist alone 0.154), guesses from bond-cut spectra: "after" 1 with one guess of the first formula
# 0.154, "after" 2 with three 0.140, "copies" with one of three formulas 0.145: on test, a library guess
# displaced costs what de novo earns
NOVEL_FIRST_BELOW = 0.7  # cosine under which a library guess, not a copy, yields its place to the de novo ones
NOVEL_CONFIDENT = 0.7  # cosine from which a de novo guess displaces all but the best library guess
NOVEL_AFTER = 1  # best library guesses the de novo ones follow otherwise, under "after"
PUBCHEM = True  # guess each molecule the best-documented PubChem structures of its mass too (_documented)
PUBCHEM_DATASET = "casmi26-pubchem-popularity-prior"  # public Kaggle dataset of PubChem structures sorted by
# neutral mass, with each one's substance records and PubMed articles: of the 250 enveda-np-examples molecules, the
# best documented structure within 10 ppm of the answer's mass is the answer for 66% (its README)
PUBCHEM_OWNER = "dmitriigluzdov"  # whose datasets Kaggle mounts under /kaggle/input/datasets/<owner>/ in new notebooks
PUBCHEM_PARTS = (  # file prefixes of each part's masses, offsets and SMILES, then of its InChIKey14s and documentation
    ("casmi26-pubchem-tier/pc_", "pc_"),  # 105,875,489 structures, sorted by neutral mass
    ("delta_pc_", "delta_pc_"),  # 36,303 absent from it
    ("growth_pc_", "growth_pc_"),  # 11,177 deposited since
)
PUBCHEM_PPM = 10.0  # ppm of a molecule's mass the PubChem structures guessed are within
MASS_BAND: dict | None = {"ESI-QFT": [-2.8, 2.83],
             "ESI-QTOF": [-2.89, 2.77],
             "ESI-TOF": [-8.04, 2.05],
             "Flow-injection QqQ/MS": [-2.29, 2.22],
             "Hybrid FT": [-3.87, 4.01],
             "Ion Trap": [-21.63, 19.21],
             "LC-ESI-ITFT": [-2.38, 3.9],
             "LC-ESI-QFT": [-2.28, 3.74],
             "LC-ESI-QQ": [-3.86, 2.57],
             "LC-ESI-QQQ": [-4.6, 2.13],
             "LC-ESI-QTOF": [-4.26, 4.92],
             "LC-ESI-TOF": [-12.85, 15.72],
             "Linear Ion Trap": [-31.6, 17.49],
             "Maxis II HD Q-TOF Bruker": [-3.26, 4.21],
             "Orbitrap": [-4.36, 5.03],
             "QQQ": [-18.7, 13.17],
             "QTOF": [-13.18, 22.24],
             "ToF": [-6.93, 3.89],
             "iontrap": [-3.32, 3.08],
             "orbitrap": [-3.32, 3.22],
             "qToF": [-5.31, 5.15],
             "qTof": [-8.85, 6.71],
             "qtof": [-2.8, 2.11],
             "timsTOF": [-5.0, 2.0]}
# {instrument_type: [low, high]}: ppm of a guess's exact mass against the molecule's measured
# neutral mass (the median over its spectra) inside which answers lie, as scripts/studies/mass_band.py reads train; a guess
# outside moves below those inside, both kept in order, where the molecule's spectra name an instrument of the table.
# Candidates come from 10 ppm, while timsTOF's [M+H]+ answers lie in -3.6 to -0.7 for 90% (enveda-180); None reorders none
PUBCHEM_LOADED = ("mass", "lsid", "lpmid", "np")  # PubChem arrays read into memory (1.4 GB), the rest memory-mapped
PUBCHEM_PREFETCH = True  # read them in a thread from the run's start, so that their one sequential read (43-399 s
# on Kaggle's machines) overlaps FPNet, the analog search and the pool list: a second stream of another file keeps
# its speed on Kaggle's mounts, where chunks of one file read at once do not (verification.md, Speed)
POOL_PREFETCH = True  # likewise read the pool, its fingerprints (909 MB) into memory, in a second thread from the
# start: the analog search's scattered memory-mapped reads of them took ~300 s on the slowest machine seen
PUBCHEM_DOCUMENTED_UNTIL: float | None = None  # seconds from the start after which molecules not yet read get no
# documented list (an empty one, so the fusion still ranks them by their pool and tier lists); None reads every
# molecule's. Off, as every guard: one that fires makes the scored rerun depend on the machine it lands on (the same
# ranking code scored 0.302 and 0.319), and the competition allows 9 hours (the slowest read seen took 399 s)
PUBCHEM_NP_BONUS = 5.0  # documentation a structure in COCONUT, LOTUS or NPAtlas gains, test molecules being natural
# products: 233 of the 234 enveda-np-examples answers the pool holds are in COCONUT, 9% of other train molecules
PUBCHEM_BELOW = 1.01  # library cosine under which a library match yields its place to the PubChem guesses: above
# any cosine, as FPNET_LEARNED weighs a library match's cosine among the pool's own evidence (round 9)
PUBCHEM_SEEN_PENALTY = 3.0  # documentation a structure the library holds loses unless its cosine reaches
# PUBCHEM_SEEN_BELOW: a molecule unlike its library spectra is likely not it, and test molecules without public spectra
# are in no library
PUBCHEM_SEEN_BELOW = 0.5  # library cosine from which a structure keeps its documentation; PUBCHEM_BELOW's at most.
# At 0.7, penalty 3 lost 16 of 250 enveda-np-examples molecules, answers measured on other instruments; at 0.5, none
PUBCHEM_SUPPORT = 0.0  # documentation a PubChem structure gains per unit of support (_support): its greatest Morgan
# Tanimoto similarity to one of the molecule's PUBCHEM_SUPPORTERS best library matches, times that match's cosine
PUBCHEM_SUPPORTERS = 5  # best library matches by cosine whose structures support PubChem structures
PUBCHEM_POOL = 100  # best-documented structures per molecule that support reranks
FPNET = True  # fuse each molecule's PubChem guesses with the candidate pool's structures of its mass ranked by FPNet
# (_fingerprinted, _fused)
FPNET_WEIGHT = 4.0  # weight of a guess's FPNet reciprocal rank against its documentation's in _fused: 2 lifted
# the CV's out-of-fold MRR 0.331 -> 0.504 for novel's -0.055 (round 8a, LB 0.254 -> 0.276); with FPNET_LEARNED, 4 keeps
# the PubChem-only structures validation cannot credit from rank ~13 on (round 9)
FPNET_OFFSET = 3  # added to both ranks in _fused, as public notebooks fuse FPNet with their other rankings
DOCUMENTED_WEIGHT = 1.0  # weight of a guess's reciprocal rank among the documented list's in _fused
FPNET_POP = 0.15  # weight of a pool structure's documentation added to its FPNet score f.z, its authors' best for
# natural products among 0.05-1.0 (casmi26-fold-safe-fpnet's results_prior_fold0.json)
FPNET_SEEN_PENALTY = 0.0  # score a pool structure loses when the library holds it but it is not one of the
# molecule's _matched library matches, as PUBCHEM_SEEN_PENALTY demotes such PubChem structures: its spectra would match
FPNET_LEARNED: tuple | None = (0.7788, -0.1607, 0.365, -1.2838, -0.8473, -1.8494, -0.2279, 0.8516)  # weights of
# _pool_features scoring the pool list in place of f.z, documentation and penalty, learned with FPNET_SUPPORT's and
# FPNET_FRAGMENT's by learn_pool.fit on the fresh natural products of runs/20261029T121148Z-nat3dump and
# -133716Z-nat4dump, molecules weighted 0.85 / 0.15 between answers without and with a library record, as the test
# is made; None scores as those say. With the support alone (1.1344, -0.1665, 0.3389, -1.3360, -0.7434, -2.1493,
# -0.2734, 0.9170; support 0.5839) they beat the main dump's weights by +0.0278 / +0.0348 test-weighted on fresh sets 8
# / 10; the fragment score added +0.0291 on an eleventh (no record +0.0292, p 0.0007); refit with the modified
# similarity's support (ANALOG_SIMILARITY; L6's were 0.9477, -0.1503, 0.3488, -1.2634, -0.7293, -1.9688, -0.2287,
# 0.9103, support 0.5227, fragment 0.7299) they beat L6 by +0.0098 test-like on fresh sets 8 and 10-14 (AS)
POOL_DOCUMENTATION_SCALE = 1.0  # factor on FPNET_LEARNED's weight of a pool structure's documentation (its third)
POOL_DOC_UNMATCHED_SCALE = 1.0  # a further factor on it for a molecule none of whose library matches reaches cosine
# POOL_DOC_MATCHED_COSINE: documentation, learned on well-documented answers, then buries the poorly documented ones
# (the harness's lowdoc split), while answers with library records (np) keep it
POOL_DOC_MATCHED_COSINE = 0.8  # library cosine from which a molecule counts as matched for POOL_DOC_UNMATCHED_SCALE
UNMATCHED_DOCMIX = False  # for a molecule unmatched as POOL_DOC_UNMATCHED_SCALE reads it, also no documented list in
# the fusion and no documentation in its PubChem tier ranking (docmix's settings, for unmatched molecules only)
UNMATCHED_DOCUMENTED_WEIGHT = 0.0  # with UNMATCHED_DOCMIX, the documented list's weight in an unmatched molecule's
# fusion
UNMATCHED_TIER_WEIGHT: float | None = None  # with UNMATCHED_DOCMIX, the PubChem tier's weight in the fusion for an
# unmatched molecule in place of PUBCHEM_FPNET_WEIGHT; None keeps it
UNMATCHED_TIER_OUTSIDE = False  # with UNMATCHED_DOCMIX, an unmatched molecule's PubChem tier list holds only structures
# the pool lacks (the public PubChem channel's rule), so pool structures no longer take its places twice
MATCHED_TIER_OUTSIDE = True  # a matched molecule's PubChem tier list holds only structures the pool lacks too
MATCHED_TIER_WEIGHT: float | None = 3.0  # the PubChem tier's weight in a matched molecule's fusion; None keeps
# PUBCHEM_FPNET_WEIGHT
TIER_NP_PRIOR = 2.0  # with UNMATCHED_TIER_OUTSIDE, weight of an outside tier structure's natural-product prior
# (NP_PRIOR's linear score of its fingerprint bits, standardized over the window's outside structures) in its score
NP_KNOWLEDGE = ("dmitriigluzdov", "casmi26-natural-product-knowledge-table", "natural_products.parquet")  # LOTUS and NPAtlas
# natural products with the organisms and papers reporting them
POOL_LOTUS = 0.3  # weight of a pool structure's ln(1 + LOTUS references) (NP_KNOWLEDGE) added to its learned score: an
# in-pool answer is a reported natural product more often than its rivals among f.z's best 5 (38% against 26% in LOTUS
# on test-like molecules, 80% against 38% on the panel); 0 adds none. The timsTOF panel reads it +0.010 at the measured
# shares (pool +0.026 [+0.003, +0.058]), the stand-ins -0.007; sim04's board reading made the panel the judge
NP_PRIOR = ("turhantas", "casmi26-np-prior", "np_prior.npy")  # the prior's weights over FPNet's bits, then its bias:
# a logistic regression of natural-product pool structures against mass-matched PubChem structures the pool lacks,
# the 250 panel molecules left out (scripts/build/np_prior.py)
FPNET_RANKER: str | None = None  # "owner/dataset/file" of a LightGBM ranker of all _pool_features, learned by
# scripts/validation/learn_pool.py --gbm, scoring the pool list in place of FPNET_LEARNED; None leaves that to FPNET_LEARNED.
# Off: turhantas/casmi26-pool-ranker/pool_ranker.txt ranked 1,200 fresh natural products +0.0143 over the linear
# score, but all of it on answers with a library record (+0.0395; without one -0.0083), which few test answers have;
# with PUBCHEM_FPNET_POP 0.5 it scored 0.298 on the public leaderboard against the linear score's 0.315
FPNET_SUPPORT = 0.7154  # weight of a pool structure's cross-mass analog support (_analog_support), standardized over
# the structures FPNET_LEARNED scores, added to their learned score, learned with FPNET_LEARNED; 0 searches no analogs
FPNET_FRAGMENT = 0.7377  # weight of a pool structure's fragment score (_fragment_scores of its molecule's first
# FRAGMENT_SPECTRA spectra), standardized over the structures FPNET_LEARNED scores (one RDKit cannot read scoring the
# window's least), added to their learned score, learned with FPNET_LEARNED; 0 scores none
FPNET_FRAGMENT_UNTIL: float | None = None  # seconds from the start after which molecules' pool lists leave the
# fragment score out; None scores every molecule's, as _validate does (off, as PUBCHEM_DOCUMENTED_UNTIL)
ANALOG_LIBRARY = ("turhantas", "casmi26-analog-library")  # every train spectrum's _vectors cut to its ANALOG_PEAKS
# largest bins, with its polarity, molecule mass, InChIKey14 code and pool row (scripts/build/build_analog_library.py)
ANALOG_PEAKS = 20  # largest bins of a library spectrum the analog search compares (its build's cut)
ANALOG_QUERY_PEAKS = 40  # largest bins of a molecule's merged query of a polarity that it compares
ANALOG_SHIFT = (1.0, 200.0)  # Da between an analog's molecule mass and the query's, so neither the answer's own
# records nor its isomers, which share its mass, support anything
ANALOG_COSINE = 0.3  # least cosine of an analog
ANALOG_STRUCTURES = 20  # best analog structures by cosine a molecule keeps, before those outside the pool are dropped
ANALOG_ROWS = 200_000  # library rows the search compares at once
ANALOG_SIMILARITY = "modified"  # how an analog's spectrum is compared with the query: "cosine", plainly; "modified",
# by spectral_features.modified_cosines, fragments paired at the same m/z or shifted by the molecules' mass
# difference, as an analog's fragments that carry the substituent are (verification.md, AS)
ANALOG_PAIR_COSINE = 0.05  # least plain cosine of a pair the modified similarity rescores
ANALOG_MODIFIED_UNTIL: float | None = None  # seconds from the start by which the plain search must be done for the
# modified similarity to rescore its pairs; later, the plain cosine is kept with the pool list's PLAIN_WEIGHTS, as L6
# ran. None always rescores them (off, as PUBCHEM_DOCUMENTED_UNTIL)
ANALOG_SEARCH_UNTIL: float | None = None  # seconds from the start after which the search compares no more library
# rows (analogs from those compared; none if it is late from the first); None compares them all (off, as
# PUBCHEM_DOCUMENTED_UNTIL)
PLAIN_WEIGHTS = ((0.9477, -0.1503, 0.3488, -1.2634, -0.7293, -1.9688, -0.2287, 0.9103), 0.5227, 0.7299)  # L6's
# FPNET_LEARNED, FPNET_SUPPORT and FPNET_FRAGMENT, learned with the plain cosine's analog support
FPNET_STANDARDIZED = 0  # best f.z of a molecule's window whose mean and deviation standardize its f.z before
# FPNET_POP's documentation is added, as the public pool re-rank does over its top 60; 0 adds it to f.z as it is
FPNET_MODELS = ("dmitriigluzdov", "casmi26-fold-safe-fpnet")  # the dataset of FPNET_CHECKPOINTS
FPNET_CHECKPOINTS = tuple(f"fpnet_fold{fold}.pt" for fold in range(5))  # the ensemble ranking test molecules, by the
# mean of its logits; model k was trained without fold k of FPNET_FOLDS and without the 250 enveda-np-examples
# molecules, so validation ranks each train molecule with the model that never saw it (_fpnet_folds) and np and novel
# with the whole ensemble, as the test
FPNET_EXTRA: tuple = (("ahmedberatozer", "casmi26-fpnet-full1", "fpnet_full1.pt"),)  # (owner, dataset, file) of the
# FPNets that read every test molecule beside FPNET_CHECKPOINTS: Ahmed Berat Özer's full1, trained on all of train, the
# 250 enveda-np-examples natural products (the test's instrument) included, which the public main engine ranks by;
# () in validation, where it would read answers it saw
FPNET_EXTRA_WEIGHT = 0.5  # share of a molecule's logits from the FPNET_EXTRA models' mean, the rest from the mean of the
# FPNET_CHECKPOINTS models reading it
SPEC2MOL = ("dmitriigluzdov", "casmi26-attributed-v4g-reproduction-assets", "casmi26-spec2mol/spec2mol.pt")  # Dmitrii
# Gluzdov's spectrum-structure model (_spec2mol_network): a transformer embeds each spectrum, a network a structure's
# FPNet fingerprint bits, trained contrastively against up to 32 PubChem structures within 10 ppm of each answer, the
# test's decoys, so it scores pool and tier structures from the bits they store
SPEC2MOL_BITS = 10226  # fingerprint bits it reads, FPNet's
SPEC2MOL_PEAKS = 64  # most intense peaks of a spectrum it reads; fewer than 3 and the spectrum is not read
SPEC2MOL_ADDUCTS = ("[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M+Cl]-", "[M+FA-H]-", "[M+H-H2O]+",
                    "[M+2H]2+", "[M-2H]2-")  # the adducts it embeds, from 1; any other is 0
POOL_ONLY: str | None = None  # a composition probe: the pool list keeps only structures the library holds ("library") or
# only those it lacks ("unlisted"), so that the board reads the share of the test whose answers are of that kind times
# the list's MRR on them; None keeps all
SPEC2MOL_POOL = 0.7  # weight of a pool structure's _spec2mol_scores standardized over the structures FPNET_LEARNED
# scores, added to their learned score as FPNET_SUPPORT's and FPNET_FRAGMENT's terms are; 0 adds none
SPEC2MOL_TIER = 2.0  # weight of a PubChem tier structure's _spec2mol_scores standardized over its window's
# SPEC2MOL_TIER_ROWS best, added to their f.z standardized over the best 60; 0 adds none
SPEC2MOL_TIER_ROWS = 300  # best tier structures of a window by f.z and documentation that it rescores
FPNET_FOLDS = ("dmitriigluzdov", "casmi26-identity-disjoint-validation-folds", "structures.parquet")  # each train
# structure's identity fold (fold_identity)
FPNET_POOL = ("ahmedberatozer", "casmi26-v2-pool")  # 710,701 COCONUT and train structures sorted by mass, with the
# fingerprints FPNet predicts (pool_fp.npy), row for row as PUBCHEM_DATASET's pool_* arrays
FPNET_SPECTRA = 8  # spectra of a molecule's polarity merged into one query, as FPNet was evaluated
FPNET_SINGLE_VIEWS = True  # also read each of a polarity's spectra alone: its logits half the merged query's, half
# the mean of the single spectra's, as public pipelines average FPNet's views of a molecule. Lifted 600 fresh natural
# products of the CV folds +0.0075 (35 up 29 down, p 0.041; round 15), nothing worse elsewhere (round 14)
PUBCHEM_FPNET = True  # also rank each molecule's PubChem tier structures by FPNet, from the fingerprints
# PUBCHEM_DATASET stores for them, as a third list _fused weighs by PUBCHEM_FPNET_WEIGHT (_pubchem_fingerprinted):
# answers outside the pool, which only PubChem holds, found +0.046 to +0.047 on np and novel (round 10's outside
# replay), the usual validation not worse (round 13)
PUBCHEM_FPNET_WEIGHT = 1.0  # weight of that list's reciprocal rank in _fused
PUBCHEM_FPNET_POP = 0.0  # weight of a PubChem structure's documentation added to its f.z standardized over the
# window's best 60, as the public PubChem channel scores them (0.5 lifted 600 fresh natural products +0.0052, but
# shipped with the GBM pool ranker it scored 0.298 on the public leaderboard against 0.315 with 0.15)
PUBCHEM_FPNET_THREADS = 8  # windows _pubchem_fingerprinted reads at once: the reads wait on Kaggle's network mount
PUBCHEM_FPNET_UNTIL: float | None = None  # seconds from the start after which it reads no more windows; None reads
# them all, as validation does (off, as PUBCHEM_DOCUMENTED_UNTIL: 600 s cut the tier in 7 of 10 check runs, version
# 51 keeping it for 304 of 400 molecules)
PUBCHEM_PLACEMENT = "confident"  # "confident": right after the library matches whose cosine reaches PUBCHEM_BELOW,
# first when none does; "gate": first when none does, else in the places the library leaves free
ISOMER_RANKER: tuple | None = None  # (owner, dataset, file) of a LightGBM LambdaRank model ordering a formula's members
# within the slots it holds, over their fused score, first and second SIMULATORS scores (standardized within the formula,
# those two only where both score the member), -ln of their place in the window, whether the pool lacks them, that flag
# times the three scores, and their ranks and gaps within the formula (_isomer_features; scripts/studies/isomer_gbm.py, fit over
# the window dumps of five set families, every class weighed as the test's); None keeps the fused, fragment and simulator
# re-rank
FRAGMENT_RERANK = 0.5  # weight of a candidate's standardized fragment score (_fragment_scores) against its
# standardized fused score when the fused top FRAGMENT_WINDOW are reordered within each formula's own slots
# (_fragment_reranked); 0 reorders nothing. 0.5 lifted 600 fresh natural products of the CV folds +0.017 (87 up 38
# down, p 0.0001; round 12), np and novel not worse
ISOMER_VETOES = True  # the formula re-rank moves below its other members the ones two first-principles rules rule out
# (_isomer_vetoes; docs/isomer-first-principles.md, section 11): a methyl radical lost from the precursor at
# ISOMER_VETO_METHYL or more of the base peak marks an aryl methoxy, and a flavonol glycoside's radical aglycone at half
# its Y0- or more (negative mode, Y0- at ISOMER_VETO_Y0 or more) marks a sugar on C3's oxygen (98.6% of 74 on train).
# Through this code (scripts/studies/isomer_veto_check.py, job turhantas/casmi26-job-vetocheck) every validation split rose:
# novel +0.0021, np +0.0020, lowdoc +0.0009, outside +0.0011, dnovel +0.0007, drecord +0.0016, doutside +0.0002;
# 15 molecules up, none down. Caveats: the two rules were kept after the development splits were read, and 15 clean
# firings bound the loss rate only to under about 20% (the rule of three); under one board molecule, which no
# submission can read. On in the working tree, uncommitted, at the user's goal of 18 Nov; False turns it off
ISOMER_VETO_METHYL = 0.5  # relative intensity of the precursor's methyl-radical loss from which that rule fires
ISOMER_VETO_Y0 = 0.05  # relative intensity of a flavonol glycoside's Y0- from which the radical-aglycone rule reads
ISOMER_VETO_TOLERANCE = (0.004, 12.0)  # Da and ppm, the larger, a peak may be from its rule's m/z, as they were read
ISOMER_VETO_ADDUCTS = True  # the formula re-rank moves below its other members those holding a strong acid when the
# molecule shows a formate or chloride adduct and no [M-H]- (docs/isomer-spectral-veto.md, A5: precision 0.995 on
# enveda-180, 13 molecules up and none down over the seven validation splits)
NEIGHBOUR_YIELDS = True  # test molecules leading a formula with the same structure: all but the most confident move
# it below their formula's other members (docs/isomer-spectral-veto.md, U1: 6 up, none down over the seven splits)
CHAIN_RERANK = 0.25  # weight, beside the simulators in the formula re-rank, of each member's fragmentation-chain
# consistency (_chain_scores; docs/isomer-spectral-veto.md): the measured spectrum as a graph of known neutral losses
# from the precursor, and minus the depth-weighted count of its nodes a member cannot reach, each loss taken from the
# atoms the earlier ones left, standardized within the formula; 0 turns it off
CHAIN_PEAK_FLOOR, CHAIN_MAX_PEAKS = 0.02, 60  # a loss graph's peaks: 2% of the base peak or more, the 60 strongest
CHAIN_TOLERANCE = (0.005, 12.0)  # Da and ppm of the parent, the larger, within which a difference is a known neutral
CHAIN_MAX_STATES = 48  # removed-atom sets kept per node and member
FRAGMENT_WINDOW = 60  # fused guesses a molecule's fragment re-rank reorders, and _metric_distinct fills from
METRIC_DISTINCT = True  # drop a test guess the metric reads as an earlier one (_metric_identity), filling the list
# from deeper fused guesses: monotone, no molecule's first hit can move down. Off in validation, where its RDKit
# tautomer canonicalization of ~40 guesses a molecule would cost minutes
SIMULATORS = (  # forward models predicting a candidate's spectra at each of a molecule's covered conditions, run by
    # Ahmed Berat Özer's runners in a subprocess with their own RDKit 2025.03.6 (ICEBERG, then GLACIER: the Coley
    # group's ms-pred, MassSpecGym checkpoints): (owner, dataset, runner, weight, budget in s, whether it takes the
    # first's wheels). A candidate's score, the mean entropy similarity of its predicted spectra to the molecule's
    # SIMULATED_ADDUCTS spectra, reorders a formula's members in _fragment_reranked, as on the public board, where they
    # added +0.025 (with ICEBERG's engine) and +0.007; () simulates nothing
    ("ahmedberatozer", "casmi26-iceberg", "ice_runner.py", 1.0, 5400.0, False),
    ("ahmedberatozer", "casmi26-glacier", "gl_runner.py", 1.0, 4000.0, True),
)
SPECTRAL_VETO = True  # the formula re-rank moves below its other members those whose simulated spectra miss the
# measured one (_spectral_source's "missing": the mean over a molecule's spectra of the strongest predicted peak absent
# from it, the lesser of the two models') beyond SPECTRAL_VETO_LIMIT (docs/isomer-spectral-veto.md)
SPECTRAL_VETO_LIMIT = 0.8571320176124573  # the panel answers' 97th percentile of that reading
SPECTRAL_LL_RERANK = 0.0  # weight, beside the simulators, of the two models' summed calibrated
# likelihood of the measured spectrum within the formula (_spectral_source's "ll"), formula-z; 0 turns it off
SPECTRAL_LL_TABLES = {'ice': [[-0.03829, -3.635559, -4.726027, -6.318964, -7.535402], [-0.122357, -2.505627, -3.637071, -5.317811, -6.070489], [-0.360887, -1.770367, -2.299283, -3.737992, -4.763102], [-0.828943, -1.68984, -1.454843, -2.334138, -3.023936], [-1.615443, -2.405536, -1.514995, -1.70678, -1.17208]], 'gl': [[-0.035999, -3.682911, -4.818869, -6.469778, -7.446024], [-0.22698, -1.995522, -2.91057, -4.67486, -5.699114], [-0.560659, -1.488763, -1.873552, -3.283519, -4.386643], [-1.201153, -1.626465, -1.127928, -2.040179, -3.019602], [-1.773347, -2.728735, -1.555288, -1.567294, -1.06364]]}  # log P(measured bin | predicted bin) per runner, the panel answers' (bins: under 1%,
# 1-5%, 5-20%, 20-50%, 50% or more of the base peak)
_SPECTRAL_SIDE: dict = {}  # each SIMULATORS model's side readings by molecule id then SMILES: [missing, ll]
SIMULATED_ADDUCTS = ("[M+H]+", "[M+Na]+")  # positive-mode adducts the simulators predict; other spectra are not sent
SIMULATOR_COLUMNS = ["instrument_type", "collision_energy_orig", "collision_energy_orig_units"]  # what they read too
SIMULATOR_SITE = Path("/tmp/simulators")  # where the runners install their wheels and keep their input and output
SIMULATOR_SMOKE = 16  # molecules simulated when the test is the visible placeholder, so that a commit run ends in
# minutes; the scoring rerun on the hidden test simulates every molecule
SIMULATED_MOLECULES: int | None = None  # molecules _simulated sends, in window order; None sends all (_submit sets it)
SIMULATOR_SCALE = 1.0  # times each SIMULATORS weight, for validation runs of other weights
SIMULATOR_BUDGET_SCALE = 1.0  # times each SIMULATORS budget, as validation simulates more molecules than the test has
SIMULATOR_CACHE: Path | None = None  # validation's scores of (molecule, SMILES) by each SIMULATORS model (a pickle):
# they depend on the spectra and the SMILES alone, so runs of other weights, windows or fusions share them; None (the
# test) keeps none
SIMULATOR_CACHE_FILE = "scores.pickle"  # its name, for runs filling it side by side; _simulated_cache reads every such file
SIMULATORS_AT_ONCE = True  # the runners run side by side, each its own process on the GPU, the second started once
# the first has installed the wheels they share (its marker file in the site) so it reuses them; a runner that ends in
# error beside another runs again alone. One after the other they take about 35 and 19 minutes of the hidden test's
# run (the placeholder's 16 molecules, 83 s and 48 s, scaled to 400); the runners cut their batches when the GPU's
# memory runs short. False runs them in turn
SIMULATOR_CACHED_ONLY = False  # validation: simulate nothing, a candidate SIMULATOR_CACHE lacks goes unscored and is counted
SIMULATOR_SIDE_MISSING = True  # validation with SPECTRAL_VETO or SPECTRAL_LL_RERANK: an isomer whose scores the cache
# holds without its side readings is simulated again, so a simulating run fills them in. The cache kept scores alone
# until 7 Dec, so an isomer read from it had no readings and the spectral veto never acted on it: cached-only runs
# judged the stack without its spectral veto, and a later split kept only what it simulated itself. A cached-only run
# simulates nothing either way and reads the readings the cache holds (_simulated_side_cache)
SIMULATOR_SHARDS = 1  # validation: kernels filling the cache side by side, a molecule's id naming the one that simulates it,
SIMULATOR_SHARD = 0  # whatever each has done so far, so none falls between them; the files they leave are read as one
ENGINE_V4B: str | None = "v4b_runner.py"  # beside this module (scripts/kaggle/submit.sh packs it with the package), which ranks each test
# molecule's candidates with ahmedberatozer's v4b engine (ENGINE_V4B_MODELS: the casmi evidence engine with structures
# derived from strong analogs, fe_v4's feature families over FPNet A, B and a DreaMS fine-tune, a four-booster
# LightGBM ranker, and its authors' documentation re-rank of the pool); its list joins _fused_scored's at
# ENGINE_V4B_WEIGHT. Its networks learned from all of train, so no verification set judges it and validation never
# runs it: the board alone does (docs/own-beams.md, 10 Nov); None runs none
ENGINE_V4B_MODELS = ("ahmedberatozer", "casmi26-v4b-models")  # the published model dataset it runs
ENGINE_V4B_WEIGHT = 2.4  # weight of a guess's reciprocal rank in its list, in _fused_scored: the public base fuses its
# second engine at 0.6 of its first's weight, and FPNET_WEIGHT's pool list (4.0) leads main's window
ENGINE_V4B_DEPTH = 60  # structures of its list per molecule, as its authors keep
ENGINE_V4B_BUDGET = 5400.0  # seconds the runner may take, after which it reads no further molecule
ENGINE_V4B_SMOKE = 16  # molecules it ranks when the test is the visible placeholder, so that a commit run ends in minutes
ENGINE_V4B_SITE = Path("/tmp/v4b")  # where the runner keeps its work and writes its lists
ENGINE_V4B_TIER = 50  # best structures of each molecule's PubChem tier (_tier_guesses' order) a second v4b run scores
# beside the pool's (the runner's --extra, as structures not derived), once the tier is built; 0 runs no second run.
# Given PubChem's structures, v4b finds a PubChem-only answer far more often than main (xout, scripts/studies/v4b_tier_probe.py:
# MRR 0.257 against main's 0.067) but hands a third of the pool's molecules to PubChem decoys (xpool 0.527 against its
# own 0.708), so a molecule takes the second run's list only where ENGINE_V4B_TIER_GATE says PubChem's best stands out
ENGINE_V4B_TIER_GATE = 4.0  # the second run's best PubChem score over its best pool score (its "gap") from which a
# molecule's v4b list is that run's: at 4, xout +0.122 and xpool -0.007 on v4b's own list (open for 35% and 2%)
ENGINE_V4B_TIER_WEIGHT: float | None = 6.0  # v4b's list's weight in the fusion for a molecule whose gate opened, in
# place of ENGINE_V4B_WEIGHT: v4b's pick of PubChem's structures is the answer more often than the tier's FPNet order
# (on xout's probe molecules through main's fusion: 4 +0.013, 6 +0.023 over 2.4, xpool flat); None keeps 2.4
ENGINE_V4B_RANK2 = True  # the v4b list's first structure moves to rank 2 of a molecule's final guesses unless it
# holds rank 1 already (by metric identity), as the public lineage places its second engine's leader (antriksharya's
# rank-2 insert, read 0.443 there): a second opinion's best guess is never lower than second
_V4B_LISTS: dict[str, list[tuple[str, str]]] = {}  # each test molecule's v4b list as (SMILES, key), best first
_V4B_PENDING: list = []  # a v4b runner _submit started and _legacy_guesses has not yet waited for
_V4B_LATER: list = []  # (data_dir, molecules) of the second v4b run _legacy_guesses starts once the tier is built
_TIER_DEEP: dict[str, list[tuple[str, str]]] = {}  # each molecule's best ENGINE_V4B_TIER tier structures, for v4b
_V4B_GAPS: dict[str, float] = {}  # the second v4b run's gap per molecule
PLACEHOLDER = "654e030e4173780e945252b4a5adf70b"  # md5 of the visible placeholder test's sorted spectrum ids
FRAGMENT_SPECTRA = 8  # most spectra of a molecule its fragment scores are the mean over
FRAGMENT_TOLERANCE = 0.005  # Da a peak's m/z, less its carrier and hydrogen shift, may be from a fragment's mass
FRAGMENT_H_SHIFTS = (-2, -1, 0, 1, 2, 3)  # hydrogens a fragment ion may hold beyond (+) or short of (-) its piece's
FRAGMENT_CREDITS = (1.0, 1.0, 0.6)  # what a peak earns when the fewest bonds cut to explain it are 0, 1 or 2
FRAGMENT_PAIR_BONDS = 100  # most bonds a molecule may have for pairs of its bonds to be cut, not single ones only
FRAGMENT_DECIMALS = 5  # decimals of a Da that fragment masses are rounded to; equal rounded masses merge
FRAGMENT_ATOM_MASSES = {  # Da, monoisotopic; atoms of other elements weigh their most common isotope
    "H": 1.00782503207, "C": 12.0, "N": 14.0030740048, "O": 15.9949146196, "F": 18.99840322, "P": 30.97376163,
    "S": 31.97207100, "Cl": 34.96885268, "Br": 78.9183371, "I": 126.904473,
}
FRAGMENT_ELEMENT_MASSES = np.array([  # Da, of an atom of each atomic number from 0 ("*", weightless) to 118
    FRAGMENT_ATOM_MASSES.get(Chem.GetPeriodicTable().GetElementSymbol(number),
                             Chem.GetPeriodicTable().GetMostCommonIsotopeMass(number))
    for number in range(119)
])
FRAGMENT_ELECTRON_MASS = 0.00054857990  # Da
FRAGMENT_PROTON_MASS = 1.00727646677  # Da
FRAGMENT_ION_MASSES = {  # Da, of the ions other than a proton that a fragment ion may carry its charge as
    "NH4+": FRAGMENT_ATOM_MASSES["N"] + 4 * FRAGMENT_ATOM_MASSES["H"] - FRAGMENT_ELECTRON_MASS,
    "Na+": 22.9897692809 - FRAGMENT_ELECTRON_MASS,
    "K+": 38.96370668 - FRAGMENT_ELECTRON_MASS,
    "HCOO-": FRAGMENT_ATOM_MASSES["C"] + 2 * FRAGMENT_ATOM_MASSES["H"] + 2 * FRAGMENT_ATOM_MASSES["O"]
    - FRAGMENT_PROTON_MASS,
    "Cl-": FRAGMENT_ATOM_MASSES["Cl"] + FRAGMENT_ELECTRON_MASS,
}
FRAGMENT_CARRIERS = {  # Da the fragment ions of each precursor adduct may add to their fragment's mass, carrying their
    # charge: a proton gained (+) or lost (-), or the adduct's own ion; other adducts' carriers are _fragment_carriers'
    "[M+H]+": (FRAGMENT_PROTON_MASS,),
    "[M-H2O+H]+": (FRAGMENT_PROTON_MASS,),
    "[M-2H2O+H]+": (FRAGMENT_PROTON_MASS,),
    "[M+NH4]+": (FRAGMENT_PROTON_MASS, FRAGMENT_ION_MASSES["NH4+"]),
    "[M+Na]+": (FRAGMENT_PROTON_MASS, FRAGMENT_ION_MASSES["Na+"]),
    "[M+K]+": (FRAGMENT_PROTON_MASS, FRAGMENT_ION_MASSES["K+"]),
    "[M-H]-": (-FRAGMENT_PROTON_MASS,),
    "[M-H2O-H]-": (-FRAGMENT_PROTON_MASS,),
    "[M+CH2O2-H]-": (-FRAGMENT_PROTON_MASS, FRAGMENT_ION_MASSES["HCOO-"]),
    "[M+Cl]-": (-FRAGMENT_PROTON_MASS, FRAGMENT_ION_MASSES["Cl-"]),
}
METRIC_MEMOS = ("canonicalize_smiles_to_ik14", "heavy_atom_composition")  # metric.py's RDKit calls, kept across runs
CATEGORICAL_COLUMNS = [  # row lookups ~20x faster than on Arrow strings
    "normalized_smiles", "inchikey14", "adduct", "molecular_formula",
]
TRAIN_COLUMNS = [*CATEGORICAL_COLUMNS, "precursor_mz"]
TEST_COLUMNS = ["molecule_id", "adduct", "precursor_mz"]
PEAK_COLUMNS = ["ms2_mzs", "ms2_normalized_intensities"]
FPNET_COLUMNS = ["adduct", "precursor_mz", "ionization_mode", "collision_energy_ev", *PEAK_COLUMNS]  # what FPNet reads
KAGGLE_INPUT = Path("/kaggle/input")
SUBMISSION_PATH = Path("submission.csv")  # working directory, /kaggle/working on Kaggle

ELECTRON_MASS = 0.000548579909  # Da
MONOISOTOPIC_MASSES = {  # Da, of every element in train's formulas and adducts
    "H": 1.00782503223, "Li": 7.0160034366, "B": 11.00930536, "C": 12.0, "N": 14.00307400443,
    "O": 15.99491461957, "F": 18.99840316273, "Na": 22.989769282, "Si": 27.97692653465, "P": 30.97376199842,
    "S": 31.9720711744, "Cl": 34.968852682, "K": 38.9637064864, "Ca": 39.962590863, "As": 74.92159457,
    "Br": 78.9183376, "Se": 79.9165218, "Sn": 119.90220163, "I": 126.9044719,
}
SUBSTITUENTS = {  # groups an analog gains or loses in place of a hydrogen, as SMILES bonded through their first atom
    "methyl": "C", "hydroxy": "O", "amino": "N", "methoxy": "OC", "acetyl": "C(C)=O", "carboxy": "C(=O)O",
    "formyl": "C=O", "ethyl": "CC", "prenyl": "CC=C(C)C", "chloro": "Cl", "bromo": "Br", "fluoro": "F",
    "sulfo": "S(=O)(=O)O", "phospho": "P(=O)(O)O", "hexosyl": "C1OC(CO)C(O)C(O)C1O", "sulfanyl": "S",
    "nitro": "[N+](=O)[O-]", "cyano": "C#N",
}
MORE_SUBSTITUENTS = {  # natural products' sugars, acyl and terpenyl groups, gained or lost with ANALOG_GROUPS "more"
    "deoxyhexosyl": "C1OC(C)C(O)C(O)C1O", "pentosyl": "C1OCC(O)C(O)C1O", "glucuronosyl": "C1OC(C(=O)O)C(O)C(O)C1O",
    "malonyl": "C(=O)CC(=O)O", "galloyl": "C(=O)c1cc(O)c(O)c(O)c1", "coumaroyl": "C(=O)C=Cc1ccc(O)cc1",
    "caffeoyl": "C(=O)C=Cc1ccc(O)c(O)c1", "feruloyl": "C(=O)C=Cc1ccc(O)c(OC)c1", "geranyl": "CC=C(C)CCC=C(C)C",
    "hydroxymethyl": "CO",
}
SIGNS = {"+": 1, "-": -1}
ELEMENT = re.compile(r"([A-Z][a-z]?)(\d*)")  # an element and its count in a formula, like "Cl", "2" in "C6H4Cl2"
ADDUCT = re.compile(r"\[(\d*)M((?:[+-]\d*[A-Z][A-Za-z\d]*)*)\](\d*)([+-])")  # like "[2M+Na-2H]-"
ADDUCT_PART = re.compile(r"([+-])(\d*)([A-Z][A-Za-z\d]*)")  # a part gained or lost, like "-", "2", "H2O" in "-2H2O"

console = Console(log_time_format="[%Y-%m-%d %H:%M:%S]", log_path=False)
RDLogger.DisableLog("rdApp.*")  # analogs that fail to sanitize are skipped, without RDKit printing why


# ---- Progress ----

_STARTED = time.time()  # when this module was loaded, which _stage reports times from


def _stage(message: str) -> None:
    """Prints the time since _STARTED and a message to stdout, which Kaggle's log keeps (rich's console does not)"""
    print(f"[{time.time() - _STARTED:7.1f} s] {message}", flush=True)


def _progress(sequence: Iterable, description: str) -> Iterable:
    """`sequence`, shown on the console as a progress bar labeled `description`.

    The bar refreshes on its own thread: refreshed at every step instead,
    a fast loop like Expanding's hangs Kaggle's notebook.
    """
    return track(sequence, description=description, console=console)


# ---- Data ----

def _data_dir() -> Path:
    """Finds the directory holding train.parquet and test.parquet.

    Searches Kaggle's input mount first, then data/raw/ in the working
    directory and its parents, so the same code runs on Kaggle and locally.

    Raises:
        FileNotFoundError: If no directory holds both files.
    """
    candidates = [path.parent for path in KAGGLE_INPUT.rglob("test.parquet")]
    candidates += [base / "data" / "raw" for base in (Path.cwd(), *Path.cwd().parents)]
    for candidate in candidates:
        if (candidate / "train.parquet").is_file() and (candidate / "test.parquet").is_file():
            return candidate
    raise FileNotFoundError("No directory holds both train.parquet and test.parquet")


def _read_peaks(path: Path, group: int) -> pa.Table:
    """PEAK_COLUMNS of one row group of the parquet file at `path`, opened per call so threads can read at once."""
    return pq.ParquetFile(path).read_row_group(group, columns=PEAK_COLUMNS)


def _row_groups(data_dir: Path, description: str) -> Iterator[pa.Table]:
    """Streams train's PEAK_COLUMNS one row group at a time, as iter_batches holds twice the memory.

    The next READ_AHEAD row groups are decoded in threads while the current
    one is used. Progress is shown as `description`.
    """
    path = data_dir / "train.parquet"
    n_groups = pq.ParquetFile(path).num_row_groups
    with ThreadPoolExecutor(READ_AHEAD) as pool:
        ahead = deque(pool.submit(_read_peaks, path, group) for group in range(min(READ_AHEAD, n_groups)))
        for group in _progress(range(n_groups), description):
            peaks = ahead.popleft().result()
            if group + READ_AHEAD < n_groups:
                ahead.append(pool.submit(_read_peaks, path, group + READ_AHEAD))
            yield peaks


# ---- Spectra ----

def _vectors(peaks: pa.Table) -> sparse.csr_matrix:
    """Embeds spectra so that the dot product of two embeddings is their cosine similarity.

    A spectrum becomes the unit vector of the square roots of its peak
    intensities, binned by fragment m/z into BIN_WIDTH wide bins.

    Args:
        peaks: Spectra with PEAK_COLUMNS, one per row.

    Returns:
        A len(peaks) x N_BINS matrix, one row per spectrum.
    """
    mzs, intensities = (pc.list_flatten(peaks[column]).to_numpy() for column in PEAK_COLUMNS)
    indptr = np.concatenate([[0], np.cumsum(pc.list_value_length(peaks["ms2_mzs"]).to_numpy())])
    bins = np.minimum(mzs / BIN_WIDTH, N_BINS - 1).astype(np.int32)
    vectors = sparse.csr_matrix((np.sqrt(intensities, dtype=np.float32), bins, indptr), shape=(len(peaks), N_BINS))
    vectors.sum_duplicates()  # peaks sharing a bin add up
    vectors.data /= np.repeat(sparse.linalg.norm(vectors, axis=1), np.diff(vectors.indptr))
    return vectors


@numba.njit(cache=True, nogil=True)
def _transfer_row(indices, data, start, stop, offset, weights, out_indices, out_data, out):
    """Merges a CSR row's bins, as they are and moved `offset` and `offset` + 1 bins, in ascending bin order.

    Each copy of a bin holds its value squared times the copy's weight, and
    copies sharing a bin add up; bins outside [0, N_BINS) are dropped.

    Returns:
        How many bins the merged row holds, written from out_indices[out]
        and out_data[out] on when they have room for them.
    """
    kept, moved, spread, count = start, start, start, 0
    while kept < stop or moved < stop or spread < stop:
        bin_ = N_BINS + abs(offset) + 2  # past every bin a copy can reach
        if kept < stop:
            bin_ = indices[kept]
        if moved < stop and indices[moved] + offset < bin_:
            bin_ = indices[moved] + offset
        if spread < stop and indices[spread] + offset + 1 < bin_:
            bin_ = indices[spread] + offset + 1
        intensity = np.float32(0)
        if kept < stop and indices[kept] == bin_:
            intensity += weights[0] * data[kept] * data[kept]
            kept += 1
        if moved < stop and indices[moved] + offset == bin_:
            intensity += weights[1] * data[moved] * data[moved]
            moved += 1
        if spread < stop and indices[spread] + offset + 1 == bin_:
            intensity += weights[2] * data[spread] * data[spread]
            spread += 1
        if 0 <= bin_ < N_BINS:
            if out + count < len(out_indices):
                out_indices[out + count] = bin_
                out_data[out + count] = intensity
            count += 1
    return count


@numba.njit(cache=True, nogil=True, parallel=True)
def _csr_transferred(indptr, indices, data, offset, weights):
    """_transferred on raw CSR arrays: each row's merged bins counted, then written and made a unit vector."""
    lengths = np.zeros(len(indptr) - 1, dtype=np.int64)
    no_indices, no_data = np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    for row in numba.prange(len(lengths)):
        lengths[row] = _transfer_row(
            indices, data, indptr[row], indptr[row + 1], offset, weights, no_indices, no_data, 0
        )
    out_indptr = np.zeros(len(lengths) + 1, dtype=np.int64)
    out_indptr[1:] = np.cumsum(lengths)
    out_indices = np.empty(out_indptr[-1], dtype=np.int32)
    out_data = np.empty(out_indptr[-1], dtype=np.float32)
    for row in numba.prange(len(lengths)):
        start, stop = out_indptr[row], out_indptr[row + 1]
        _transfer_row(indices, data, indptr[row], indptr[row + 1], offset, weights, out_indices, out_data, start)
        total = np.float32(0)
        for entry in range(start, stop):
            total += out_data[entry]
        for entry in range(start, stop):
            out_data[entry] = np.sqrt(out_data[entry] / total)
    return out_data, out_indices, out_indptr


def _transferred(vectors: sparse.csr_matrix, shift: float) -> sparse.csr_matrix:
    """Predicts _vectors of analogs from their parents' by fixed transfer, for analogs `shift` Da heavier.

    An analog keeps 1 - SHIFTED_SHARE of each of its parent's peaks in place,
    for the fragments without the modified site, and moves SHIFTED_SHARE by
    `shift`, for the fragments with it. A bin moved by a fraction of a bin is
    shared by the two bins it overlaps as much as it overlaps each.
    Intensities sharing a bin add up, and bins moved past either end drop.

    Args:
        vectors: _vectors of the parents' spectra.
        shift: Mass the analogs gain; with none, `vectors` are their spectra.

    Returns:
        A len(vectors) x N_BINS matrix, one row per spectrum.
    """
    if not shift:
        return vectors
    offset, fraction = divmod(shift / BIN_WIDTH, 1)
    weights = np.array([1 - SHIFTED_SHARE, SHIFTED_SHARE * (1 - fraction), SHIFTED_SHARE * fraction], dtype=np.float32)
    arrays = _csr_transferred(
        vectors.indptr.astype(np.int64, copy=False), vectors.indices, vectors.data, int(offset), weights
    )
    return sparse.csr_matrix(arrays, shape=vectors.shape)


def _row_vectors(row_groups: Iterable[pa.Table], rows: np.ndarray) -> sparse.csr_matrix:
    """_vectors of the given train rows, embedded a slice of train at a time.

    Args:
        row_groups: Train spectra with PEAK_COLUMNS, as consecutive tables in train order.
        rows: Train rows, ascending.

    Returns:
        A len(rows) x N_BINS matrix, one row per spectrum.
    """
    return sparse.vstack([
        _vectors(peaks.take(rows[np.searchsorted(rows, start):np.searchsorted(rows, start + len(peaks))] - start))
        for start, peaks in _train_slices(row_groups)
    ], format="csr")


RowVectors = Callable[[np.ndarray], sparse.csr_matrix]  # ascending train rows -> their _vectors, row for row


def _streamed_vectors(data_dir: Path, rows: np.ndarray) -> sparse.csr_matrix:
    """_row_vectors of the given train rows, read from data_dir's train.parquet in one pass."""
    return _row_vectors(_row_groups(data_dir, "Embedding"), rows)


# ---- Store ----

def _store_key(data_dir: Path) -> str:
    """What a store of train's _vectors depends on: train.parquet's size and modification time, and _vectors."""
    train = (data_dir / "train.parquet").stat()
    return hashlib.sha256(
        f"{train.st_size} {train.st_mtime_ns} {BIN_WIDTH} {N_BINS} {inspect.getsource(_vectors)}".encode()
    ).hexdigest()


def _build_store(data_dir: Path, directory: Path) -> None:
    """Writes _vectors of every train spectrum to `directory` as CSR arrays.

    indptr.npy holds each row's int64 offset; indices.int32 and data.float32
    hold every row's bins and values back to back, as raw binary.
    """
    directory.mkdir(parents=True, exist_ok=True)
    indptr, nnz = [np.zeros(1, dtype=np.int64)], 0
    with open(directory / "indices.int32", "wb") as indices, open(directory / "data.float32", "wb") as data:
        for _, peaks in _train_slices(_row_groups(data_dir, "Storing spectra")):
            vectors = _vectors(peaks)
            vectors.indices.astype(np.int32).tofile(indices)
            vectors.data.tofile(data)
            indptr.append(vectors.indptr[1:].astype(np.int64) + nnz)
            nnz += vectors.nnz
    np.save(directory / "indptr.npy", np.concatenate(indptr))


@numba.njit(cache=True, nogil=True)
def _gather_rows(indptr, indices, data, rows, out_indptr, out_indices, out_data):
    """Copies the given rows of a CSR matrix's arrays into another's, row for row."""
    for row in range(len(rows)):
        start, stop, out = indptr[rows[row]], indptr[rows[row] + 1], out_indptr[row]
        out_indices[out:out + stop - start] = indices[start:stop]
        out_data[out:out + stop - start] = data[start:stop]


def _stored_vectors(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, rows: np.ndarray) -> sparse.csr_matrix:
    """The given train rows of a store's CSR arrays, as _row_vectors embeds them."""
    out_indptr = np.concatenate([[0], np.cumsum(indptr[rows + 1] - indptr[rows])])
    out_indices = np.empty(out_indptr[-1], dtype=np.int32)
    out_data = np.empty(out_indptr[-1], dtype=np.float32)
    _gather_rows(indptr, indices, data, rows, out_indptr, out_indices, out_data)
    # The selected rows now own their arrays. Keep the file cache reusable without retaining
    # every previously visited mapped page in this process alongside later ranking batches.
    for array in (indices, data):
        mapping = getattr(getattr(array, "base", None), "_mmap", None)
        if mapping is not None and hasattr(mapping, "madvise"):
            try:
                mapping.madvise(mmap.MADV_DONTNEED)
            except OSError:
                pass  # an optional residency hint; array contents and disk caches are unchanged
    return sparse.csr_matrix((out_data, out_indices, out_indptr), shape=(len(rows), N_BINS))


def _train_vectors(data_dir: Path) -> RowVectors:
    """_row_vectors of train rows, read from a store of every train spectrum's _vectors.

    The store lives in data/cache/ next to data/raw/. It is built on first use
    and rebuilt whenever _store_key changes, and it is memory-mapped, so a
    run only reads the rows it asks for.
    """
    directory, key = data_dir.parent / "cache" / "train_vectors", _store_key(data_dir)
    if not (directory / "key").is_file() or (directory / "key").read_text() != key:
        (directory / "key").unlink(missing_ok=True)  # so an interrupted build never looks finished
        _build_store(data_dir, directory)
        (directory / "key").write_text(key)
    return partial(
        _stored_vectors,
        np.load(directory / "indptr.npy"),
        np.asarray(np.memmap(directory / "indices.int32", dtype=np.int32, mode="r")),
        np.asarray(np.memmap(directory / "data.float32", dtype=np.float32, mode="r")),
    )


# ---- Masses ----

@lru_cache(maxsize=65_536)
def _formula_mass(formula: str) -> float:
    """Monoisotopic mass of a molecular formula's atoms, e.g. 180.0634 for "C6H12O6".

    A trailing charge, as in "C5H14NO+", is ignored.
    """
    return sum(MONOISOTOPIC_MASSES[element] * int(count or 1) for element, count in ELEMENT.findall(formula))


def _molecule_mass(adduct: str, mz: float) -> float:
    """Total mass of the molecule an `adduct` ion of precursor m/z `mz` was made from.

    Undoes the adduct: an [M+Na]+ ion is the molecule plus a sodium atom,
    less an electron, and a [2M+Na]+ ion holds two molecules.

    Returns:
        The molecule's mass; NaN for an adduct not of the form [nM±parts]z±,
        like "[Cat]2+", which then matches nothing.
    """
    match = ADDUCT.fullmatch(adduct)
    if match is None:
        return np.nan
    molecules, parts, charges, sign = match.groups()
    charge = SIGNS[sign] * int(charges or 1)
    gained = sum(
        SIGNS[part_sign] * int(count or 1) * _formula_mass(formula)
        for part_sign, count, formula in ADDUCT_PART.findall(parts)
    )
    return (abs(charge) * mz + charge * ELECTRON_MASS - gained) / int(molecules or 1)


# ---- Analogs ----

Modification = tuple[str, int]  # a _groups() name, and +1 if an analog gains that group or -1 if it loses it


def _groups() -> dict[str, str]:
    """The groups analogs gain or lose, by name, as ANALOG_GROUPS says: SUBSTITUENTS, and MORE_SUBSTITUENTS too."""
    return SUBSTITUENTS if ANALOG_GROUPS == "base" else {**SUBSTITUENTS, **MORE_SUBSTITUENTS}


@lru_cache(maxsize=128)
def _substituent_mass(smiles: str) -> float:
    """Mass a molecule gains with the substituent `smiles` in place of a hydrogen, e.g. 14.0157 for a methyl, "C".

    The substituent is weighed capped with a hydrogen, as a bracket atom like
    nitro's "[N+]" holds no implicit one.
    """
    capped = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles("[H]" + smiles))
    return _formula_mass(capped) - 2 * MONOISOTOPIC_MASSES["H"]


def _mass_shift(modification: Modification | None) -> float:
    """Mass a molecule gains by a modification, e.g. -14.0157 for losing a methyl; 0 for none."""
    if modification is None:
        return 0.0
    name, sign = modification
    return sign * _substituent_mass(_groups()[name])


def _gained(parent: Chem.Mol, group: Chem.Mol) -> Iterator[tuple[Chem.RWMol, int]]:
    """`parent` with `group`, bonded through its first atom, in place of a hydrogen at each atom holding one.

    Yields each unsanitized analog and the attachment atom's index in the parent.
    """
    for atom in parent.GetAtoms():
        if not atom.GetTotalNumHs():
            continue
        analog = Chem.RWMol(Chem.CombineMols(parent, group))
        analog.AddBond(atom.GetIdx(), parent.GetNumAtoms(), Chem.BondType.SINGLE)
        site = analog.GetAtomWithIdx(atom.GetIdx())
        site.SetNumExplicitHs(max(site.GetNumExplicitHs() - 1, 0))  # the hydrogen of an [nH] or an [NH3+] goes
        yield analog, atom.GetIdx()


def _lost(parent: Chem.Mol, group: Chem.Mol) -> Iterator[tuple[Chem.RWMol, int]]:
    """`parent` with a hydrogen in place of `group`, at each place `group` hangs off it by its first atom.

    The group hangs when only its first atom is bonded to the rest of the
    parent, by one single bond. Yields the unsanitized analog and the attachment
    atom's original index in the parent.
    """
    for match in parent.GetSubstructMatches(group, uniquify=False):
        degrees = (parent.GetAtomWithIdx(atom).GetDegree() for atom in match)
        if any(degree != group.GetAtomWithIdx(i).GetDegree() + (i == 0) for i, degree in enumerate(degrees)):
            continue
        neighbors = parent.GetAtomWithIdx(match[0]).GetNeighbors()
        (site,) = (atom.GetIdx() for atom in neighbors if atom.GetIdx() not in match)
        if parent.GetBondBetweenAtoms(match[0], site).GetBondType() != Chem.BondType.SINGLE:
            continue
        analog = Chem.RWMol(parent)
        analog.GetAtomWithIdx(site).SetNumExplicitHs(analog.GetAtomWithIdx(site).GetNumExplicitHs() + 1)
        for atom in sorted(match, reverse=True):
            analog.RemoveAtom(atom)
        yield analog, site


def _analogs(smiles: str, modification: Modification) -> Iterator[tuple[str, str]]:
    """Every analog of a molecule that gains, or loses, a SUBSTITUENTS group in place of a hydrogen, wherever it can.

    Yields:
        Each distinct analog's canonical SMILES and InChIKey14, in the order of
        the atoms it is modified at; none for SMILES RDKit cannot parse.
    """
    name, sign = modification
    parent, group = Chem.MolFromSmiles(smiles), Chem.MolFromSmiles(_groups()[name])
    if parent is None:
        return
    seen = set()
    for analog, _ in (_gained if sign > 0 else _lost)(parent, group):
        try:
            Chem.SanitizeMol(analog)
        except Chem.rdchem.MolSanitizeException:  # like a group bonded to an aromatic atom it cannot kekulize with
            continue
        analog_smiles = Chem.MolToSmiles(analog)
        if analog_smiles not in seen:
            seen.add(analog_smiles)
            yield analog_smiles, Chem.MolToInchiKey(analog)[:14]


# ---- Shortlist ----

Matcher = Callable[[str, float], np.ndarray]  # a test spectrum's adduct and precursor m/z -> the train rows it matches


def _sorted(masses: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """`masses` ascending, and the train row of each, as arrays, which search faster than a Series."""
    masses = masses.sort_values()
    return masses.to_numpy(), masses.index.to_numpy()


def _within_tolerance(masses: np.ndarray, rows: np.ndarray, mass: float) -> np.ndarray:
    """The `rows` whose `masses`, ascending, are within MZ_TOLERANCE_PCT percent of `mass`."""
    tolerance = mass * MZ_TOLERANCE_PCT / 100
    lo = np.searchsorted(masses, mass - tolerance, side="left")
    hi = np.searchsorted(masses, mass + tolerance, side="right")
    return rows[lo:hi]


def _precursor_mz_matcher(train: pd.DataFrame) -> Matcher:
    """Matches a test spectrum to train spectra of its adduct within MZ_TOLERANCE_PCT percent of its precursor m/z."""
    by_adduct = {adduct: _sorted(mz) for adduct, mz in train.groupby("adduct", observed=True)["precursor_mz"]}
    unmatched = (np.empty(0), np.empty(0, dtype=np.int64))
    return lambda adduct, mz: _within_tolerance(*by_adduct.get(adduct, unmatched), mz)


def _molecule_masses(train: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The formula mass of each train spectrum's molecule, _sorted."""
    formulas = train["molecular_formula"]
    masses = formulas.cat.categories.map(_formula_mass).to_numpy()[formulas.cat.codes.to_numpy()]
    return _sorted(pd.Series(masses, index=train.index))


def _molecule_mass_matcher(masses: tuple[np.ndarray, np.ndarray], shift: float = 0.0) -> Matcher:
    """Matches a test spectrum to train spectra of any adduct by the total mass of their molecules, plus `shift`.

    A train molecule's mass is its formula's and the test molecule's is the
    one the spectrum's adduct and precursor m/z give; they match within
    MZ_TOLERANCE_PCT percent.

    Args:
        masses: _molecule_masses(train).
        shift: Mass added to each train molecule's before it is matched.
    """
    return lambda adduct, mz: _within_tolerance(*masses, _molecule_mass(adduct, mz) - shift)


def _matchers(train: pd.DataFrame) -> dict[Modification | None, list[Matcher]]:
    """Every shortlist condition, indexed on train, by the modification that makes a match the test molecule.

    A train molecule matches as it is (None) by its precursor m/z or its total
    mass, and, with ANALOGS, as the parent of analogs by its total mass
    shifted by the mass of the substituent they gain or lose.
    """
    masses = _molecule_masses(train)
    matchers = {None: [_precursor_mz_matcher(train), _molecule_mass_matcher(masses)]}
    for name in _groups() if ANALOGS else ():
        for sign in (1, -1):
            matchers[name, sign] = [_molecule_mass_matcher(masses, _mass_shift((name, sign)))]
    return matchers


def _shortlist(matchers: list[Matcher], spectra: pd.DataFrame) -> np.ndarray:
    """Shortlists a molecule's train spectra by each condition separately, then merges the lists.

    Args:
        matchers: The conditions of one modification in _matchers(train).
        spectra: The molecule's test spectra, with "adduct" and "precursor_mz".

    Returns:
        Every train row, ascending and once, that any condition matches to any
        of the spectra; empty if none does.
    """
    return np.unique(np.concatenate([
        matcher(adduct, mz) for matcher in matchers for adduct, mz in zip(spectra["adduct"], spectra["precursor_mz"])
    ]))


def _random_molecules(molecules: pd.Series, rng: np.random.Generator) -> list[str]:
    """Draws TOP_K distinct SMILES from `molecules`, the train SMILES one per InChIKey14."""
    return molecules.sample(TOP_K, random_state=rng).tolist()


# ---- Ranking ----

def _train_slices(row_groups: Iterable[pa.Table]) -> Iterator[tuple[int, pa.Table]]:
    """Cuts consecutive train row groups into slices of at most BATCH_ROWS spectra.

    Yields:
        The train row of a slice's first spectrum, and the slice.
    """
    start = 0
    for row_group in row_groups:
        for offset in range(0, len(row_group), BATCH_ROWS):
            yield start + offset, row_group.slice(offset, BATCH_ROWS)
        start += len(row_group)


@numba.njit(cache=True, nogil=True, parallel=True)
def _csr_dots(a_indptr, a_indices, a_data, b_indptr, b_indices, b_data, a_rows, b_rows):
    """_dots on raw CSR arrays: a merge of each pair's sorted bins, the pairs shared out over threads."""
    dots = np.zeros(len(a_rows), dtype=np.float32)
    for pair in numba.prange(len(a_rows)):
        i, i_end = a_indptr[a_rows[pair]], a_indptr[a_rows[pair] + 1]
        j, j_end = b_indptr[b_rows[pair]], b_indptr[b_rows[pair] + 1]
        dot = np.float32(0)
        while i < i_end and j < j_end:
            if a_indices[i] == b_indices[j]:
                dot += a_data[i] * b_data[j]
                i += 1
                j += 1
            elif a_indices[i] < b_indices[j]:
                i += 1
            else:
                j += 1
        dots[pair] = dot
    return dots


def _dots(a: sparse.csr_matrix, b: sparse.csr_matrix, a_rows: np.ndarray, b_rows: np.ndarray) -> np.ndarray:
    """The dot product of row a_rows[i] of `a` and row b_rows[i] of `b`, for each i.

    Rows must have sorted, distinct bins, as _vectors makes them. Products
    are summed in float32 in ascending bin order, exactly as scipy's sparse
    product sums them, so each dot is bit for bit that product's entry.
    """
    return _csr_dots(
        a.indptr.astype(np.int64, copy=False), a.indices, a.data,
        b.indptr.astype(np.int64, copy=False), b.indices, b.data, a_rows, b_rows
    )


def _similarities(
    vectors: sparse.csr_matrix,
    rows: np.ndarray,
    queries: sparse.csr_matrix,
    spectra: dict[str, np.ndarray],
    shortlists: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Scores each molecule's shortlisted train spectra by their best cosine similarity to any of its spectra.

    A shortlisted spectrum is only compared to the spectra of the molecules
    that shortlist it.

    Args:
        vectors: _vectors of `rows`, row for row.
        rows: Every shortlisted train row, ascending and once.
        queries: _vectors of the test spectra.
        spectra: Each molecule's rows in `queries`.
        shortlists: Each molecule's shortlisted train rows, ascending.

    Returns:
        Each molecule's scores, in the order of its shortlist.
    """
    scores = {}
    for molecule_id, shortlist in shortlists.items():
        own = spectra[molecule_id]
        selected = np.searchsorted(rows, shortlist)
        best = np.empty(len(selected), dtype=np.float32)
        block_size = max(1, SIMILARITY_PAIRS // max(1, len(own)))
        for start in range(0, len(selected), block_size):
            block = selected[start:start + block_size]
            dots = _dots(vectors, queries, np.repeat(block, len(own)), np.tile(own, len(block)))
            best[start:start + len(block)] = dots.reshape(len(block), len(own)).max(axis=1)
        scores[molecule_id] = best
    return scores


def _best(
    inchikey14: np.ndarray, rows: np.ndarray, scores: np.ndarray, limit: int = TOP_K
) -> tuple[np.ndarray, np.ndarray]:
    """Keeps the `limit` highest-scoring rows, one per InChIKey14.

    Args:
        inchikey14: InChIKey14 code of every train row.
        rows: Distinct train rows.
        scores: The score of each of `rows`.
        limit: Retrieval budget; defaults to the submission limit for the legacy ranker.

    Returns:
        The kept rows and their scores, best first and ties in train order.
    """
    order = np.lexsort((rows, -scores))
    _, first = np.unique(inchikey14[rows[order]], return_index=True)
    keep = order[np.sort(first)[:limit]]
    return rows[keep], scores[keep]


def _chunks(shortlists: dict[str, np.ndarray], size: int) -> Iterator[dict[str, np.ndarray]]:
    """Cuts the molecules' shortlists, in order, into chunks holding at most `size` rows, or one longer shortlist."""
    chunk, rows = {}, 0
    for molecule_id, shortlist in shortlists.items():
        if chunk and rows + len(shortlist) > size:
            yield chunk
            chunk, rows = {}, 0
        chunk[molecule_id] = shortlist
        rows += len(shortlist)
    if chunk:
        yield chunk


Ranking = list[tuple[int, Modification | None]]  # train rows, best first, and the modification shortlisting each


def _molecule_ranking(
    vectors: sparse.csr_matrix,
    rows: np.ndarray,
    inchikey14: np.ndarray,
    queries: sparse.csr_matrix,
    spectra: dict[str, np.ndarray],
    molecule_id: str,
    shortlists: dict[Modification | None, np.ndarray],
    scored: bool = False,
) -> Ranking:
    """Ranks one molecule's shortlisted train molecules, as they are and as parents of analogs, by spectral cosine.

    A train molecule scores the best cosine similarity between any of its
    shortlisted spectra, _transferred by the mass the modification
    shortlisting it shifts, and any of the molecule's spectra. Each
    modification keeps its TOP_K best train molecules, one per InChIKey14,
    and they all rank together, ties going in the order of `shortlists`.

    Args:
        vectors: _vectors of `rows`, row for row.
        rows: Every shortlisted train row ranked with the molecule, ascending and once.
        inchikey14: InChIKey14 code of every train row.
        queries: _vectors of the test spectra.
        spectra: Each molecule's rows in `queries`.
        molecule_id: The molecule ranked.
        shortlists: The molecule's shortlisted train rows, ascending, by modification.
        scored: Whether each row comes with its cosine, as (row, modification, cosine).
    """
    ranked = []
    for modification, shortlist in shortlists.items():
        candidates = _transferred(vectors[np.searchsorted(rows, shortlist)], _mass_shift(modification))
        scores = _similarities(candidates, shortlist, queries, spectra, {molecule_id: shortlist})[molecule_id]
        ranked += zip(*_best(inchikey14, shortlist, scores), repeat(modification))
    ranked.sort(key=lambda pair: -pair[1])
    if scored:
        return [(row, modification, float(score)) for row, score, modification in ranked]
    return [(row, modification) for row, _, modification in ranked]


def _rank(
    row_vectors: RowVectors,
    inchikey14: np.ndarray,
    queries: sparse.csr_matrix,
    spectra: dict[str, np.ndarray],
    shortlists: dict[str, dict[Modification | None, np.ndarray]],
    chunk_rows: int = RANK_ROWS,
    scored: bool = False,
) -> dict[str, Ranking]:
    """Ranks each molecule's shortlisted train molecules, as they are and as parents of analogs, by spectral cosine.

    Each molecule is ranked by _molecule_ranking. Molecules are ranked a
    chunk of at most `chunk_rows` shortlisted rows at a time, and each
    shortlisted train spectrum is embedded once per chunk, however many of
    its molecules shortlist it.

    Args:
        row_vectors: _vectors of train rows.
        inchikey14: InChIKey14 code of every train row.
        queries: _vectors of the test spectra.
        spectra: Each molecule's rows in `queries`.
        shortlists: Each molecule's shortlisted train rows, ascending, by modification.
        chunk_rows: Most shortlisted rows ranked at once.
        scored: Whether each ranked row comes with its cosine, as _molecule_ranking's.

    Returns:
        Each molecule's Ranking; empty for empty shortlists.
    """
    merged = {
        molecule_id: np.unique(np.concatenate([np.empty(0, dtype=np.int64), *lists.values()]))
        for molecule_id, lists in shortlists.items()
    }
    ranked = {}
    for chunk in _chunks(merged, chunk_rows):
        rows = np.unique(np.concatenate([np.empty(0, dtype=np.int64), *chunk.values()]))
        vectors = row_vectors(rows)
        for molecule_id in _progress(chunk, "Ranking"):  # once embedded, as Kaggle's rich cannot nest the bars
            ranked[molecule_id] = _molecule_ranking(
                vectors, rows, inchikey14, queries, spectra, molecule_id, shortlists[molecule_id], scored
            )
    return ranked


# ---- Guesses ----

def _candidates(smiles: str, inchikey14: str, modification: Modification | None) -> Iterator[tuple[str, str]]:
    """A shortlisted molecule as it is, for no modification, or else its analogs, as SMILES and InChIKey14."""
    if modification is None:
        yield smiles, inchikey14
    else:
        yield from _analogs(smiles, modification)


def _scored_distinct(train: pd.DataFrame, ranking: Ranking) -> list[tuple[str, str, float]]:
    """A molecule's first TOP_K candidates, one per InChIKey14, from its scored Ranking.

    Each ranked row is a candidate as it is, or its analogs as the
    modification with it says, in the order _analogs makes them; analogs
    are only made until TOP_K candidates are drawn. Only the first
    ANALOGS_MERGED analogs rank by their cosine, and none when a library
    molecule's reaches ANALOGS_BELOW; the others follow every library
    molecule, but for those that are ranked library molecules, which keep
    their own places.

    Returns:
        Each candidate's SMILES, InChIKey14 and the cosine its row ranked by, best first.
    """
    smiles, inchikey14 = train["normalized_smiles"], train["inchikey14"]
    guesses, later = {}, {}  # the first SMILES of each InChIKey14, and its row's cosine; analogs past the merged
    merged = 0  # analogs among guesses
    library = {inchikey14.iat[row] for row, modification, _ in ranking if modification is None}
    best = next((score for _, modification, score in ranking if modification is None), 0.0)
    limit = ANALOGS_MERGED if best < ANALOGS_BELOW else 0
    for row, modification, score in ranking:
        if modification is not None and len(later) == TOP_K:
            continue
        for guess, key in _candidates(smiles.iat[row], inchikey14.iat[row], modification):
            if key in guesses or key in later:
                continue
            if modification is not None and merged >= limit:
                if len(later) < TOP_K and key not in library:
                    later[key] = (guess, score)
                continue
            guesses[key] = (guess, score)
            merged += modification is not None
            if len(guesses) == TOP_K:
                return [(guess, key, score) for key, (guess, score) in guesses.items()]
    out = [(guess, key, score) for key, (guess, score) in guesses.items()]
    return (out + [(guess, key, score) for key, (guess, score) in later.items()])[:TOP_K]


@lru_cache(maxsize=65_536)
def _inchikey14(smiles: str) -> str | None:
    """The first block of a SMILES' InChIKey, as train's inchikey14 holds it; None if RDKit cannot read it."""
    molecule = Chem.MolFromSmiles(smiles)
    return Chem.MolToInchiKey(molecule)[:14] if molecule is not None else None


def _placed(guesses: list[str], scored: list[tuple[str, str, float]], novel: list[tuple[str, float]] | None,
            placement: str | None = None, first_below: float | None = None, after: int | None = None) -> list[str]:
    """A molecule's guesses with its de novo ones placed among them, at most TOP_K.

    Args:
        guesses: Its guesses: its library matches, or random library molecules when it has none.
        scored: Its library matches as _scored_distinct gives them.
        novel: Its de novo guesses, best first, and their cosines. One that a library match or an earlier de novo
            guess already is, by InChIKey14, is not placed. A molecule without library matches gets them first.
        placement: PLACEMENT's rule; PLACEMENT if None.
        first_below: NOVEL_FIRST_BELOW's cosine for the "confident", "copies", "after" and "below" rules;
            NOVEL_FIRST_BELOW if None.
        after: NOVEL_AFTER's library guesses for the "after" rule; NOVEL_AFTER if None.
    """
    keys, new = {key for _, key, _ in scored}, []
    for smiles, cosine in novel or []:
        key = _inchikey14(smiles)
        if key is not None and key not in keys:
            keys.add(key)
            new.append((smiles, cosine))
    if not new:
        return guesses
    placement = PLACEMENT if placement is None else placement
    first_below = NOVEL_FIRST_BELOW if first_below is None else first_below
    made = [smiles for smiles, _ in new]
    after = NOVEL_AFTER if after is None else after
    copies = sum(score >= COPY_COSINE for _, _, score in scored)  # the best first, so they lead
    if placement == "beaten":
        if copies == len(scored) or new[0][1] >= scored[copies][2]:
            placed = guesses[:copies] + made + guesses[copies:]
        else:
            placed = guesses + made
    elif placement == "beaten_free":  # only the best may displace, as "beaten"; the rest take free places
        beaten = copies == len(scored) or new[0][1] >= scored[copies][2]
        placed = guesses[:copies] + made[:beaten] + guesses[copies:] + made[beaten:]
    elif placement == "confident":
        if not scored or scored[0][2] < first_below:
            placed = made + guesses
        elif new[0][1] >= NOVEL_CONFIDENT:
            placed = guesses[:1] + made + guesses[1:]
        else:
            placed = guesses + made
    elif placement == "copies":
        if copies == len(scored) or scored[copies][2] < first_below:
            placed = guesses[:copies] + made + guesses[copies:]
        else:
            placed = guesses[:TOP_K - len(made)] + made
    elif not scored or placement in ("after", "below") and scored[0][2] < first_below:
        placed = made + guesses
    elif placement == "after":
        placed = guesses[:after] + made + guesses[after:]
    elif placement in ("cosine", "below"):  # merged by cosine, a library guess first on a tie
        placed, i = [], 0
        for smiles, cosine in sorted(new, key=lambda pair: -pair[1]):
            while i < len(scored) and scored[i][2] >= cosine:
                placed.append(guesses[i])
                i += 1
            placed.append(smiles)
        placed += guesses[i:]
    else:  # "last"
        placed = guesses[:TOP_K - len(made)] + made
    return placed[:TOP_K]


def _legacy_guesses(
    train: pd.DataFrame,
    library: pd.DataFrame,
    spectra: pd.DataFrame,
    queries: sparse.csr_matrix,
    row_vectors: RowVectors,
    novel: dict[str, list[tuple[str, float]]] | None = None,
    peaks: pd.DataFrame | None = None,
    models: dict[str, tuple[int, ...]] | None = None,
) -> dict[str, list[str]]:
    """Guesses each molecule's shortlisted library molecules and their analogs, ranked together by spectral cosine.

    A library molecule is shortlisted as it is, or, with ANALOGS, as the
    parent of analogs, gaining or losing one of the SUBSTITUENTS, that would
    match. Analogs rank among the molecules shortlisted as they are by their
    parents' spectra _transferred by the mass they gain. A molecule with no
    guess gets TOP_K random library molecules instead. A molecule's de novo
    guesses, if any, are then _placed among its guesses.

    Args:
        train: Every train spectrum, with TRAIN_COLUMNS.
        library: The train spectra guesses may come from, indexed by train row.
        spectra: The molecules' spectra, with "molecule_id", "adduct" and "precursor_mz".
        queries: _vectors of `spectra`, row for row.
        row_vectors: _vectors of train rows.
        novel: Each molecule's de novo guesses and their cosines, as denovo.guesses gives them; None guesses none.
        peaks: `spectra` with "molecule_id" and FPNET_COLUMNS, which FPNet reads; None guesses no FPNet ranking.
        models: The FPNet models reading each molecule (_fpnet_folds); None reads every molecule with all.

    Returns:
        Each molecule's TOP_K guessed SMILES, best first.
    """
    external = None
    if _EXTERNAL_FROM is not None and EXTERNAL_SEPARATE:  # matched apart, for EXTERNAL_FIRST's lead alone
        external, library = library[library.index >= _EXTERNAL_FROM], library[library.index < _EXTERNAL_FROM]
    made = _library_guesses(train, library, spectra, queries, row_vectors)
    made_external = _library_guesses(train, external, spectra, queries, row_vectors) \
        if external is not None and len(external) and EXTERNAL_FIRST is not None else {}
    if ANALOGS and ANALOG_TIES != "none":
        library_keys = set(library["inchikey14"].astype(str).unique())
        if ANALOG_TIES == "predicted":
            order = {molecule_id: dict(made_) for molecule_id, made_ in (novel or {}).items()}
            of = lambda molecule_id, smiles: order.get(molecule_id, {}).get(smiles, -1.0)
        else:
            prior = _environment_prior(train, library)
            of = lambda molecule_id, smiles: prior(smiles)
        for molecule_id, (smiles, scored) in made.items():
            if scored:
                scored = _broken_ties(scored, library_keys, partial(of, molecule_id))
                made[molecule_id] = ([guess for guess, _, _ in scored], scored)
    guesses = {molecule_id: _placed(smiles, scored, (novel or {}).get(molecule_id))
               for molecule_id, (smiles, scored) in made.items()}
    if PUBCHEM:
        own = library if _EXTERNAL_FROM is None or EXTERNAL_HELD else library[library.index < _EXTERNAL_FROM]  # held
        library_keys = set(own["inchikey14"].astype(str).unique())
        if CANDIDATES is not None:
            CANDIDATES.extend({"split": _CANDIDATE_SPLIT, "molecule_id": molecule_id, "source": "library", "key": key,
                               "cosine": float(score), "rank": rank, "held": key in library_keys}
                              for molecule_id, (_, scored) in made.items()
                              for rank, (_, key, score) in enumerate(scored, 1))
        matched = {molecule_id: _matched(scored, library_keys) for molecule_id, (_, scored) in made.items()}
        supporters = {molecule_id: [(smiles, score) for smiles, key, score in scored if key in library_keys]
                      [:PUBCHEM_SUPPORTERS] for molecule_id, (_, scored) in made.items()}
        fingerprinting = FPNET and peaks is not None
        if fingerprinting:  # the pool list before the documented list: its fragment scores stop at FPNET_FRAGMENT_UNTIL,
            # and reading the documented list, unguarded, took 45-315 s on Kaggle's machines; the tier, cut at
            # PUBCHEM_FPNET_UNTIL, still comes last, so a slow machine gives up the tier before the fragments
            logits = _fpnet_logits(peaks, models)
            spec2mol = _spec2mol_queries(peaks) if SPEC2MOL_POOL or SPEC2MOL_TIER else None
            analogs = _spectral_analogs(peaks, queries, library.index.to_numpy()) if FPNET_SUPPORT else None
            measured = {molecule_id: [(mz, intensity, adduct, mode) for mz, intensity, adduct, mode in zip(
                group["ms2_mzs"], group["ms2_normalized_intensities"], group["adduct"].astype(str),
                group["ionization_mode"].astype(str))][:FRAGMENT_SPECTRA]
                for molecule_id, group in peaks.groupby("molecule_id", sort=False)} \
                if FRAGMENT_RERANK or FPNET_FRAGMENT else {}
            fingerprinted = _fingerprinted(spectra, peaks, models, library_keys, matched,
                                           {molecule_id: scored for molecule_id, (_, scored) in made.items()}, logits,
                                           analogs, measured, spec2mol)
        documented = _documented(spectra, library_keys=library_keys, matched=matched, supporters=supporters)
        if fingerprinting:
            unmatched = {molecule_id for molecule_id, (_, scored) in made.items() if max(
                (cosine for _, _, cosine in scored), default=0.0) < POOL_DOC_MATCHED_COSINE} if UNMATCHED_DOCMIX else set()
            pubchem = _pubchem_fingerprinted(spectra, logits, library_keys, matched, spec2mol, unmatched) \
                if PUBCHEM_FPNET else {}
            if _V4B_PENDING:  # the v4b engine's lists, waited for only now that the windows need them
                _V4B_LISTS.update(_v4b_finished(_V4B_PENDING.pop()))
            if _V4B_LATER:  # the second run, the tier's structures beside the pool's; its list where its gap stands out
                data_dir_, molecules_ = _V4B_LATER.pop()
                extra = _v4b_extra()
                if extra is not None:
                    tiered = _v4b_finished(_v4b_started(data_dir_, molecules_, extra, "tier_lists.parquet"))
                    taken = [molecule_id for molecule_id, found in tiered.items()
                             if _V4B_GAPS.get(molecule_id, float("-inf")) >= ENGINE_V4B_TIER_GATE and found]
                    _V4B_LISTS.update({molecule_id: tiered[molecule_id] for molecule_id in taken})
                    _stage(f"The v4b run with the tier's structures gives the list of {len(taken):,} molecules "
                           f"(gap {ENGINE_V4B_TIER_GATE:g} or more)")
            windows = {molecule_id: _fused_scored(found, fingerprinted.get(molecule_id, []), pubchem.get(molecule_id),
                                                  FRAGMENT_WINDOW,
                                                  UNMATCHED_DOCUMENTED_WEIGHT if molecule_id in unmatched else None,
                                                  UNMATCHED_TIER_WEIGHT if molecule_id in unmatched
                                                  else MATCHED_TIER_WEIGHT, _V4B_LISTS.get(str(molecule_id)),
                                                  ENGINE_V4B_TIER_WEIGHT if ENGINE_V4B_TIER_WEIGHT is not None
                                                  and _V4B_GAPS.get(str(molecule_id), float("-inf"))
                                                  >= ENGINE_V4B_TIER_GATE else None)
                       for molecule_id, found in documented.items()}
            simulated = _simulated(windows, peaks) if SIMULATORS else {}
            adducts_of = {molecule_id: set(group["adduct"].astype(str))
                          for molecule_id, group in peaks.groupby("molecule_id", sort=False)}
            margins = {molecule_id: {} for molecule_id in windows}
            records = {molecule_id: {} for molecule_id in windows} if CANDIDATES is not None else {}  # the dump's
            documented = {molecule_id: _fragment_reranked(window, measured.get(molecule_id, []),
                                                          simulated.get(molecule_id), (_OUTSIDE or {}).get(molecule_id),
                                                          adducts_of.get(molecule_id), margins[molecule_id],
                                                          [_SPECTRAL_SIDE.get(number, {}).get(molecule_id, {})
                                                           for number in range(len(SIMULATORS))],
                                                          records.get(molecule_id))
                          for molecule_id, window in windows.items()}
            stages = {"reranked": documented}  # each step's lists, which the dump records places in
            if NEIGHBOUR_YIELDS:
                documented = _neighbours_yielded(documented, margins)
            stages["yielded"] = documented
            if FRAGMENT_RERANK:
                _stage(f"Reranked {len(documented):,} molecules' formula groups by fragments")
            documented = {molecule_id: _metric_distinct(found) if METRIC_DISTINCT else found[:TOP_K]
                          for molecule_id, found in documented.items()}
            stages["kept"] = documented
            if METRIC_DISTINCT:
                _stage(f"Kept {len(documented):,} molecules' guesses of distinct metric identities")
            if MASS_BAND and peaks is not None:
                documented = _mass_banded(documented, peaks)
                _stage(f"Moved guesses outside their instrument's mass band below the rest for {len(documented):,} molecules")
            stages["banded"] = documented
        best = {molecule_id: max((score for _, _, score in found), default=0.0) for molecule_id, (_, found) in made.items()}
        lead = {molecule_id: [(smiles, key) for smiles, key, score in found if score >= EXTERNAL_FIRST
                              and key not in library_keys  # a structure no train spectrum of this library holds,
                              and (EXTERNAL_OVER_TRAIN is None  # matched better than train's best
                                   or score >= best.get(molecule_id, 0.0) + EXTERNAL_OVER_TRAIN)]
                for molecule_id, (_, found) in made_external.items()}
        placements = {molecule_id: {} for molecule_id in guesses} if CANDIDATES is not None else {}  # the dump's
        guesses = {molecule_id: _documented_placed([] if POOL_ONLY == "unlisted" else smiles,
                                                   [] if POOL_ONLY == "unlisted" else made[molecule_id][1],
                                                   documented.get(molecule_id, []), library_keys,
                                                   lead.get(molecule_id, []), placements.get(molecule_id))
                   for molecule_id, smiles in guesses.items()}
        if POOL_ONLY:  # the metric refuses an empty list, and ethanol is no test molecule's answer
            guesses = {molecule_id: found or ["CCO"] for molecule_id, found in guesses.items()}
        if CANDIDATES is not None and fingerprinting:
            _dump_windows(windows, records, stages, _mass_bands(peaks) if MASS_BAND and peaks is not None else {},
                          placements)
        led = sum(bool(found) and guesses[molecule_id][0] == found[0][0] for molecule_id, found in documented.items())
        console.log(f"A PubChem structure leads the guesses of {led:,} molecules")
    fallbacks = sum(not scored for _, scored in made.values())
    library_smiles = set(library["normalized_smiles"].unique())
    analogs = sum(guess not in library_smiles for _, scored in made.values() for guess, _, _ in scored)
    placed = sum(smiles in guesses[molecule_id] for molecule_id, made_ in (novel or {}).items() for smiles, _ in made_)
    console.log(
        f"Ranked {len(guesses):,} molecules, {fallbacks:,} of them by random fallback; {analogs:,} guesses are analogs"
        + (f"; {placed:,} de novo guesses placed for {len(novel):,} molecules" if novel is not None else "")
    )
    return guesses


def _broken_ties(scored: list[tuple[str, str, float]], library_keys: set, of: Callable[[str], float]
                 ) -> list[tuple[str, str, float]]:
    """_scored_distinct's guesses with each run of analogs tied on their cosine ordered by `of` their SMILES,
    highest first, in place otherwise; a library molecule (by InChIKey14) never moves."""
    out, start = list(scored), 0
    while start < len(out):
        stop = start + 1
        while (stop < len(out) and out[stop][2] == out[start][2] and out[start][1] not in library_keys
               and out[stop][1] not in library_keys):
            stop += 1
        if stop - start > 1:
            out[start:stop] = sorted(out[start:stop], key=lambda guess: -of(guess[0]))
        start = stop
    return out


_MORGAN = None  # (the train read, its molecules' Morgan environments as a molecules x environments matrix, their columns)


def _morgan_ids(smiles: str) -> list[int]:
    """The ids of a molecule's Morgan environments of radius MORGAN_RADIUS; none if RDKit cannot read it."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return []
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS)
    return list(generator.GetSparseCountFingerprint(molecule).GetNonzeroElements())


def _morgan_chunk(smiles: list[str]) -> list[list[int]]:
    return [_morgan_ids(text) for text in smiles]


def _train_morgan(train: pd.DataFrame) -> tuple[sparse.csr_matrix, dict]:
    """_MORGAN's matrix and columns, made once per train: each InChIKey14's environments, from its first train
    SMILES, on N_JOBS processes. _MORGAN holds the train it was made of, so its id cannot be another's."""
    global _MORGAN
    if _MORGAN is None or _MORGAN[0] is not train:
        first = pd.Series(np.arange(len(train))).groupby(train["inchikey14"].cat.codes.to_numpy()).first()
        first = first[first.index >= 0]
        texts = train["normalized_smiles"].astype(str).to_numpy()[first.to_numpy()].tolist()
        chunks = [texts[start:start + 2_000] for start in range(0, len(texts), 2_000)]
        with multiprocessing.get_context("fork").Pool(N_JOBS) as pool:
            found = [ids for chunk in pool.map(_morgan_chunk, chunks) for ids in chunk]
        by_code = [[] for _ in train["inchikey14"].cat.categories]  # a molecule without a row holds none
        for code, ids in zip(first.index, found):
            by_code[code] = ids
        columns = {}
        indices = [columns.setdefault(i, len(columns)) for ids in by_code for i in ids]
        indptr = np.concatenate([[0], np.cumsum([len(ids) for ids in by_code])])
        _MORGAN = (train, sparse.csr_matrix((np.ones(len(indices), np.float32), indices, indptr),
                                            shape=(len(by_code), len(columns))), columns)
        console.log(f"Read {len(columns):,} Morgan environments of {len(first):,} train molecules")
    return _MORGAN[1:]


def _environment_prior(train: pd.DataFrame, library: pd.DataFrame) -> Callable[[str], float]:
    """How likely a molecule's Morgan environments are among the library's molecules: the sum over its
    environments of the log share of library molecules holding each, one added to every count."""
    matrix, columns = _train_morgan(train)
    held = np.unique(library["inchikey14"].cat.codes.to_numpy())
    held = held[held >= 0]
    counts = np.asarray(matrix[held].sum(axis=0)).ravel()
    logs = np.log((counts + 1) / (len(held) + 1))
    unseen = float(np.log(1 / (len(held) + 1)))

    @lru_cache(maxsize=None)
    def prior(smiles: str) -> float:
        return float(sum(logs[columns[i]] if i in columns else unseen for i in _morgan_ids(smiles)))
    return prior


def _library_guesses(
    train: pd.DataFrame, library: pd.DataFrame, spectra: pd.DataFrame, queries: sparse.csr_matrix,
    row_vectors: RowVectors,
) -> dict[str, tuple[list[str], list[tuple[str, str, float]]]]:
    """_legacy_guesses' guesses of each molecule before its de novo one, and its library matches.

    Returns:
        Per molecule: its TOP_K guessed SMILES, best first, its library
        matches' or else random library molecules'; and its library matches
        as _scored_distinct gives them.
    """
    matchers = {None: _matchers(library)[None]}  # the analogs' parents come ranked from _analog_rankings
    by_molecule = spectra.groupby("molecule_id", sort=False)
    shortlists = {
        molecule_id: {
            modification: _shortlist(conditions, molecule_spectra) for modification, conditions in matchers.items()
        }
        for molecule_id, molecule_spectra in _progress(by_molecule, "Shortlisting")
    }
    inchikey14 = train["inchikey14"].cat.codes.to_numpy()
    ranked = _rank(row_vectors, inchikey14, queries, by_molecule.indices, shortlists, scored=True)
    if ANALOGS:  # as _molecule_ranking ranks them together: by cosine, a library molecule first on a tie
        parents = _analog_rankings(library, spectra, queries, row_vectors, train)
        ranked = {molecule_id: sorted(ranking + parents[molecule_id], key=lambda item: -item[2])
                  for molecule_id, ranking in ranked.items()}
    expanded = {
        molecule_id: _scored_distinct(train, ranking)
        for molecule_id, ranking in _progress(ranked.items(), "Expanding")
    }
    molecules = library.drop_duplicates("inchikey14")["normalized_smiles"]
    rng = np.random.default_rng(SEED)
    return {molecule_id: ([guess for guess, _, _ in scored] or _random_molecules(molecules, rng), scored)
            for molecule_id, scored in expanded.items()}


ANALOG_CODE = ("_analog_rankings", "_groups", "_molecule_masses", "_molecule_mass_matcher", "_within_tolerance",
               "_sorted", "_molecule_mass", "_formula_mass", "_substituent_mass", "_mass_shift", "_shortlist", "_rank",
               "_molecule_ranking", "_transferred", "_csr_transferred", "_transfer_row", "_similarities", "_best",
               "_dots", "_csr_dots", "_chunks", "_vectors")  # what _analog_rankings' rankings depend on


def _analog_rankings(
    library: pd.DataFrame, spectra: pd.DataFrame, queries: sparse.csr_matrix, row_vectors: RowVectors,
    train: pd.DataFrame,
) -> dict[str, Ranking]:
    """Each molecule's scored Ranking of its library molecules a SUBSTITUENTS group from its mass, as parents.

    The rankings are _rank's of the modifications _matchers makes with
    ANALOGS. With ANALOG_CACHE, they are kept there by a key of the library
    and query rows, the code of ANALOG_CODE and the constants it reads, so
    a run whose analog parents cannot have changed reads them instead.
    """
    modifications = [(name, sign) for name in _groups() for sign in (1, -1)]
    path = None
    if ANALOG_CACHE is not None:
        digest = hashlib.sha256()
        for name in ANALOG_CODE:
            digest.update(inspect.getsource(getattr(globals()[name], "py_func", globals()[name])).encode())
        digest.update(repr((MZ_TOLERANCE_PCT, SHIFTED_SHARE, BIN_WIDTH, N_BINS, _groups(), TOP_K, RANK_ROWS,
                            MONOISOTOPIC_MASSES, ELECTRON_MASS, SIMILARITY_PAIRS, len(train))).encode())
        for array in (library.index.to_numpy(np.int64), spectra.index.to_numpy(np.int64),
                      spectra["molecule_id"].to_numpy().astype(str)):
            digest.update(np.ascontiguousarray(array).tobytes())
        path = ANALOG_CACHE / f"{digest.hexdigest()}.pickle"
        if path.is_file():
            stored = pickle.loads(path.read_bytes())
            console.log(f"Read the analog parents of {len(stored):,} molecules from {ANALOG_CACHE}")
            return {molecule_id: [(int(row), modifications[kind], float(score))
                                  for row, kind, score in zip(rows, kinds, scores)]
                    for molecule_id, (rows, kinds, scores) in stored.items()}
    masses = _molecule_masses(library)
    matchers = {modification: [_molecule_mass_matcher(masses, _mass_shift(modification))]
                for modification in modifications}
    by_molecule = spectra.groupby("molecule_id", sort=False)
    shortlists = {
        molecule_id: {modification: _shortlist(conditions, molecule_spectra)
                      for modification, conditions in matchers.items()}
        for molecule_id, molecule_spectra in _progress(by_molecule, "Shortlisting parents")
    }
    inchikey14 = train["inchikey14"].cat.codes.to_numpy()
    ranked = _rank(row_vectors, inchikey14, queries, by_molecule.indices, shortlists, scored=True)
    if path is not None:
        kind = {modification: k for k, modification in enumerate(modifications)}
        stored = {molecule_id: (np.array([row for row, _, _ in ranking], np.int64),
                                np.array([kind[modification] for _, modification, _ in ranking], np.int16),
                                np.array([score for _, _, score in ranking], np.float64))
                  for molecule_id, ranking in ranked.items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_bytes(pickle.dumps(stored, protocol=pickle.HIGHEST_PROTOCOL))
        temporary.replace(path)
    return ranked


def _analog_candidates(
    library: pd.DataFrame, spectra: pd.DataFrame, queries: sparse.csr_matrix, row_vectors: RowVectors,
    train: pd.DataFrame,
) -> dict[str, list[str]]:
    """Each molecule's first TOP_K analogs, as _library_guesses would rank them with ANALOGS: library molecules
    a SUBSTITUENTS group from its mass, best by their spectra _transferred, made into their analogs.

    Returns:
        Each molecule's analogs' SMILES, best first; none for a molecule without a parent.
    """
    ranked = _analog_rankings(library, spectra, queries, row_vectors, train)
    out = {molecule_id: [guess for guess, _, _ in _scored_distinct(train, ranking)]
           for molecule_id, ranking in _progress(ranked.items(), "Making analogs")}
    console.log(f"Made {sum(map(len, out.values())):,} analogs of {sum(map(bool, out.values())):,} molecules")
    return out


def _canonical_identity(smiles: str, cache: ChemistryCache | None = None) -> str | None:
    """The scorer's tautomer-canonical identity, optionally persisted between runs."""
    stored = cache.get("identity", smiles) if cache is not None else None
    if stored is not None:
        return stored or None
    key = canonical_key(smiles)
    if cache is not None:
        cache.put("identity", smiles, key or "")
    return key


@lru_cache(maxsize=1)
def _analog_code_key() -> str:
    """Invalidate cached products and site descriptors when their generation changes."""
    return hashlib.sha256((inspect.getsource(_gained) + inspect.getsource(_lost)
                           + inspect.getsource(_analog_records)).encode()).hexdigest()


def _analog_records(smiles: str, modification: Modification, cache: ChemistryCache | None = None) -> list:
    """Distinct scoring identities and their edit environments, cached by parent and transformation.

    Each record is (SMILES, key, site element, aromaticity, degree, hetero-neighbor count).
    Equivalent products use a deterministic representative, independent of atom enumeration.
    """
    token = json.dumps([smiles, *modification, _groups()[modification[0]], _analog_code_key()])
    stored = cache.get("analogs-v1", token) if cache is not None else None
    if stored is not None:
        return stored
    name, sign = modification
    parent, group = Chem.MolFromSmiles(smiles), Chem.MolFromSmiles(_groups()[name])
    if parent is None:
        return []
    products = {}
    for analog, site in (_gained if sign > 0 else _lost)(parent, group):
        try:
            Chem.SanitizeMol(analog)
        except Chem.rdchem.MolSanitizeException:
            continue
        product = Chem.MolToSmiles(analog)
        key = _canonical_identity(product, cache)
        if key is None:
            continue
        atom = parent.GetAtomWithIdx(site)
        record = [product, key, atom.GetAtomicNum(), atom.GetIsAromatic(), atom.GetDegree(),
                  sum(neighbor.GetAtomicNum() not in (1, 6) for neighbor in atom.GetNeighbors())]
        if key not in products or tuple(record) < tuple(products[key]):
            products[key] = record
    records = [products[key] for key in sorted(products)]
    if cache is not None:
        cache.put("analogs-v1", token, records)
    return records


def _parent_paths(
    train: pd.DataFrame, merged: np.ndarray, scores: np.ndarray,
    shortlists: dict[Modification | None, np.ndarray], parent_limit: int, direct_limit: int,
) -> list[tuple[int, float, Modification | None]]:
    """Separate direct and analog retrieval budgets; no candidate consumes an output slot yet."""
    codes = train["inchikey14"].cat.codes.to_numpy()
    direct, analog = [], []
    for modification, rows in shortlists.items():
        kept, values = _best(codes, rows, scores[np.searchsorted(merged, rows)],
                             direct_limit if modification is None else parent_limit)
        paths = [(int(row), float(value), modification) for row, value in zip(kept, values)]
        (direct if modification is None else analog).extend(paths)
    keys = train["inchikey14"]
    analog.sort(key=lambda path: (-path[1], keys.iat[path[0]], path[2], path[0]))
    return direct + analog[:parent_limit]


@lru_cache(maxsize=128)
def _shift_adduct(adduct: str) -> bool:
    """Precursor differences describe singly charged fragment shifts only for monomer ions here."""
    match = ADDUCT.fullmatch(adduct)
    return bool(match and int(match.group(1) or 1) == 1 and int(match.group(3) or 1) == 1)


def _pool_for_molecule(
    train: pd.DataFrame, spectra: pd.DataFrame, query_rows: np.ndarray, queries: sparse.csr_matrix,
    vectors: sparse.csr_matrix, vector_rows: np.ndarray, paths: list[tuple[int, float, Modification | None]],
    chemistry_cache: ChemistryCache | None, modified: bool,
) -> list[Candidate]:
    """Expand retrieved paths and merge their evidence by the competition's molecular identity."""
    if not paths:
        return []
    selected = np.unique([row for row, _, _ in paths])
    local = np.searchsorted(vector_rows, selected)
    reference_rows = np.repeat(local, len(query_rows))
    compared = np.tile(query_rows, len(selected))
    dots = _dots(vectors, queries, reference_rows, compared).reshape(len(selected), -1)
    train_adducts = train["adduct"].iloc[selected].astype(str).to_numpy()
    query_adducts = spectra["adduct"].iloc[query_rows].astype(str).to_numpy()
    compatible = train_adducts[:, None] == query_adducts[None, :]
    modified_values = np.zeros_like(dots)
    if modified:
        # The store holds 0.01-Da bins, so this is a binned approximation, not raw-peak modified cosine.
        query_mz = spectra["precursor_mz"].iloc[query_rows].to_numpy()
        train_mz = train["precursor_mz"].iloc[selected].to_numpy()
        shifts = (query_mz[None, :] - train_mz[:, None]).ravel()
        shift_compatible = compatible & np.array([_shift_adduct(adduct) for adduct in train_adducts])[:, None]
        allowed = shift_compatible.ravel()
        modified_values.ravel()[allowed] = modified_cosines(
            vectors, queries, reference_rows[allowed], compared[allowed], shifts[allowed], BIN_WIDTH,
        )
    target_masses = np.array([
        _molecule_mass(adduct, mz) for adduct, mz in
        zip(query_adducts, spectra["precursor_mz"].iloc[query_rows])
    ])
    target_masses = target_masses[np.isfinite(target_masses) & (target_masses > 0)]
    candidates = {}
    for row, score, modification in paths:
        position = np.searchsorted(selected, row)
        parent_smiles = str(train["normalized_smiles"].iat[row])
        parent_key = _canonical_identity(parent_smiles, chemistry_cache)
        if parent_key is None:
            continue
        direct = modification is None
        records = ([[parent_smiles, parent_key, 0, False, 0, 0]] if direct else
                   _analog_records(parent_smiles, modification, chemistry_cache))
        if not records:
            continue
        mass = _formula_mass(str(train["molecular_formula"].iat[row]))
        if not direct:
            mass += modification[1] * _substituent_mass(_groups()[modification[0]])
        error = float(np.min(np.abs(mass - target_masses) / target_masses) * 1e6) if len(target_masses) else np.nan
        best_query = int(np.argmax(dots[position]))
        for smiles, key, element, aromatic, degree, hetero in records:
            evidence = Evidence(
                parent_key=parent_key, score=score, direct=direct,
                modification="none" if direct else modification[0], sign=0 if direct else modification[1],
                sibling_count=len(records), site_atomic_num=element, site_aromatic=aromatic,
                site_degree=degree, site_hetero_neighbors=hetero, mass_error_ppm=error,
                adduct_match=bool(compatible[position, best_query]), mean_score=float(dots[position].mean()),
                modified_score=float(modified_values[position].max()),
                modified_available=bool(modified and _shift_adduct(train_adducts[position])
                                        and compatible[position].any()),
            )
            if key not in candidates:
                candidates[key] = Candidate(smiles=smiles, key=key, evidence=[])
            candidate = candidates[key]
            candidate.evidence.append(evidence)
            candidate.smiles = min(candidate.smiles, smiles)
    return [candidates[key] for key in sorted(candidates)]


def _candidate_pools(
    train: pd.DataFrame, library: pd.DataFrame, spectra: pd.DataFrame,
    queries: sparse.csr_matrix, row_vectors: RowVectors, *, parent_limit: int = PARENT_LIMIT,
    direct_limit: int = TOP_K, chemistry_cache: ChemistryCache | None = None, modified: bool = False,
    chunk_rows: int = RANK_ROWS,
) -> dict[str, list[Candidate]]:
    """Retrieve a bounded set of parents, then expose all their unique products to the reranker.

    Query rows refer only to spectra/queries; reference rows retain the original train indexing.
    The library is the sole source of parent structures and spectral evidence.
    """
    if parent_limit < 0 or direct_limit < 0:
        raise ValueError("Retrieval budgets must be nonnegative")
    matchers = _matchers(library)
    by_molecule = spectra.groupby("molecule_id", sort=False)
    shortlists = {
        molecule_id: {modification: _shortlist(conditions, molecule_spectra)
                      for modification, conditions in matchers.items()}
        for molecule_id, molecule_spectra in _progress(by_molecule, "Shortlisting")
    }
    merged = {molecule_id: np.unique(np.concatenate(list(lists.values())))
              for molecule_id, lists in shortlists.items()}
    pools = {}
    for chunk in _chunks(merged, chunk_rows):  # no progress bar: streamed row_vectors show their own
        rows = np.unique(np.concatenate([np.empty(0, dtype=np.int64), *chunk.values()]))
        if not len(rows):
            pools.update({molecule_id: [] for molecule_id in chunk})
            continue
        vectors = row_vectors(rows)
        scores = _similarities(vectors, rows, queries, by_molecule.indices, chunk)
        for molecule_id, shortlist in chunk.items():
            paths = _parent_paths(train, shortlist, scores[molecule_id], shortlists[molecule_id],
                                  parent_limit, direct_limit)
            pools[molecule_id] = _pool_for_molecule(
                train, spectra, by_molecule.indices[molecule_id], queries, vectors, rows, paths,
                chemistry_cache, modified,
            )
    return pools


def _guesses(
    train: pd.DataFrame, library: pd.DataFrame, spectra: pd.DataFrame, queries: sparse.csr_matrix,
    row_vectors: RowVectors, *, model: CandidateRanker | None = None, parent_limit: int = PARENT_LIMIT,
    chemistry_cache: ChemistryCache | None = None, modified: bool = False,
    analog_penalty: float = 0.1, sibling_penalty: float = 0.05,
    model_tiebreak: bool = False,
) -> dict[str, list[str]]:
    """Rank final structures globally, retaining all independent supporting parent evidence."""
    pools = _candidate_pools(train, library, spectra, queries, row_vectors, parent_limit=parent_limit,
                             chemistry_cache=chemistry_cache, modified=modified)
    guesses = {}
    for molecule_id, candidates in pools.items():
        ranked = rank_candidates(candidates, model=model, limit=TOP_K, analog_penalty=analog_penalty,
                                 sibling_penalty=sibling_penalty, modified=modified, model_tiebreak=model_tiebreak)
        if ranked:
            guesses[molecule_id] = [candidate.smiles for candidate in ranked]
    guesses.update(_fallback_guesses(library, [key for key, pool in pools.items() if not pool], chemistry_cache))
    console.log(f"Ranked {len(guesses):,} molecules from {sum(map(len, pools.values())):,} unique candidates")
    return guesses


def _fallback_guesses(
    library: pd.DataFrame, molecule_ids: Iterable, chemistry_cache: ChemistryCache | None = None,
) -> dict[str, list[str]]:
    """Seeded random fallback, counting only distinct scoring identities toward 25 slots."""
    rng = np.random.default_rng(SEED)
    molecules = library.drop_duplicates("inchikey14")["normalized_smiles"]
    guesses = {}
    for molecule_id in molecule_ids:
        fallback = {}
        for smiles in molecules.sample(frac=1, random_state=rng):
            key = _canonical_identity(smiles, chemistry_cache)
            if key:
                fallback.setdefault(key, str(smiles))
            if len(fallback) == TOP_K:
                break
        guesses[molecule_id] = list(fallback.values())
    return guesses


def _ranking_code_key() -> str:
    """Portable provenance shared by local training and the staged offline notebook."""
    directory = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in ("pipeline.py", "reranker.py", "spectral_features.py"):
        digest.update((directory / name).read_bytes())
    return digest.hexdigest()


def _ranking_policy(data_dir: Path) -> tuple[dict, CandidateRanker | None]:
    """Load the policy selected out of fold, or use the explicit heuristic baseline."""
    directory = Path("data/cache/reranker") if KAGGLE_INPUT.is_dir() else data_dir.parent / "cache/reranker"
    path = Path(os.environ.get("RERANKER_POLICY", directory / "policy.json"))
    if not path.is_file():
        if "RERANKER_POLICY" in os.environ:
            raise FileNotFoundError(f"Requested ranking policy does not exist: {path}")
        return {}, None
    policy = json.loads(path.read_text())
    if policy.get("schema_version") != 1 or policy.get("method") not in ("legacy", "heuristic", "model", "model_tiebreak"):
        raise ValueError(f"Unsupported ranking policy: {path}; run scripts/build/train_ranker.py again")
    if policy.get("code_key") != _ranking_code_key() or policy.get("rdkit_version") != rdkit.__version__:
        raise ValueError("Ranking policy belongs to another implementation or RDKit release; fit it again")
    if not KAGGLE_INPUT.is_dir() and policy.get("data_key") != _store_key(data_dir):
        raise ValueError("Ranking policy belongs to another training data/vector store; fit it again")
    model = None
    if policy["method"] in ("model", "model_tiebreak"):
        model_path = path.parent / policy.get("model_path", "model.json")
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != policy.get("model_sha256"):
            raise ValueError("Ranking model does not match the selected policy; fit it again")
        model = CandidateRanker.load(model_path)
        retrieval = {name: policy[name] for name in ("parent_limit", "direct_limit", "modified")}
        if (any(model.metadata.get(name) != policy[name] for name in ("code_key", "data_key"))
                or model.metadata.get("retrieval") != retrieval):
            raise ValueError("Ranking model provenance does not match the selected policy; fit it again")
    console.log(f"Loaded {policy['method']} ranking policy from {path}")
    return policy, model


def _configured_guesses(
    train: pd.DataFrame, library: pd.DataFrame, spectra: pd.DataFrame, queries: sparse.csr_matrix,
    row_vectors: RowVectors, policy: dict, model: CandidateRanker | None, chemistry_cache: ChemistryCache,
) -> dict[str, list[str]]:
    """Use the frozen configuration evaluated offline, including its retrieval budget."""
    if policy.get("method") == "legacy":
        return _legacy_guesses(train, library, spectra, queries, row_vectors)
    return _guesses(
        train, library, spectra, queries, row_vectors, model=model,
        parent_limit=int(policy.get("parent_limit", PARENT_LIMIT)), chemistry_cache=chemistry_cache,
        modified=bool(policy.get("modified", False)), analog_penalty=float(policy.get("analog_penalty", 0.1)),
        sibling_penalty=float(policy.get("sibling_penalty", 0.05)), model_tiebreak=policy.get("method") == "model_tiebreak",
    )


# ---- PubChem ----

def _dataset_dir(owner: str, slug: str) -> Path:
    """Finds a Kaggle dataset's directory: where Kaggle mounts it, under /kaggle/input/datasets/<owner>/ in new
    notebooks and /kaggle/input/ in old ones, else data/external/ in the working directory or a parent.

    Raises:
        FileNotFoundError: If no such directory exists.
    """
    candidates = [KAGGLE_INPUT / "datasets" / owner / slug, KAGGLE_INPUT / slug]
    candidates += [base / "data" / "external" / slug for base in (Path.cwd(), *Path.cwd().parents)]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"No directory holds {owner}/{slug}; attach it to the notebook")


def _pubchem_dir() -> Path:
    """PUBCHEM_DATASET's directory, which locally holds its supplements and pool arrays alone."""
    return _dataset_dir(PUBCHEM_OWNER, PUBCHEM_DATASET)


_PUBCHEM = None  # (the directory read, its _pubchem_parts), read once per process; _validate reads them before forking
_PUBCHEM_LOCK = threading.Lock()  # held while they are read, so a caller waits for _prefetched_pubchem's read


def _pubchem_parts(directory: Path) -> list[dict[str, np.ndarray]]:
    """PUBCHEM_PARTS' arrays found in `directory`: "mass" (sorted), "off" and "smiles" (each row's SMILES is
    smiles[off[row]:off[row + 1]]), "ik14", "lsid" and "lpmid" (ln(1 + substance records) and ln(1 + PubMed
    articles)), and "np" (bits of membership in COCONUT, LOTUS and NPAtlas).

    Those read for every structure of a window, PUBCHEM_LOADED, are read
    into memory once, in one pass: Kaggle mounts the dataset over the
    network, where each of a binary search's scattered reads of a
    memory-mapped file is a round trip (a cold validation split took 5 min
    for 250 molecules). The others are memory-mapped.

    Raises:
        FileNotFoundError: If a part is missing on Kaggle, where every one must be mounted.
    """
    global _PUBCHEM
    with _PUBCHEM_LOCK:
        if _PUBCHEM is None or _PUBCHEM[0] != directory:
            parts = []
            for structures, annotations in PUBCHEM_PARTS:
                files = {name: directory / f"{structures}{name}.npy" for name in ("mass", "off", "smiles")}
                files |= {name: directory / f"{annotations}{name}.npy" for name in ("ik14", "lsid", "lpmid", "np")}
                if all(path.is_file() for path in files.values()):
                    parts.append({name: np.load(path, mmap_mode=None if name in PUBCHEM_LOADED else "r")
                                  for name, path in files.items()})
                elif KAGGLE_INPUT.is_dir():
                    raise FileNotFoundError(f"{directory} lacks the PubChem part {structures}*")
            _PUBCHEM = (directory, parts)
            console.log(f"Read {sum(len(part['mass']) for part in parts):,} PubChem structures from {directory}")
        return _PUBCHEM[1]


def _prefetched_pubchem() -> threading.Thread | None:
    """Starts _pubchem_parts' read of _pubchem_dir() in a daemon thread (PUBCHEM_PREFETCH), whose lock makes the next
    caller wait for it; None, starting nothing, without PUBCHEM_PREFETCH or PUBCHEM. A read that fails leaves the cache
    empty, so that caller reads again and raises."""
    if not (PUBCHEM_PREFETCH and PUBCHEM):
        return None
    thread = threading.Thread(target=_pubchem_parts, args=(_pubchem_dir(),), name="pubchem-prefetch", daemon=True)
    thread.start()
    return thread


def _matched(scored: list[tuple[str, str, float]], library_keys: set) -> set:
    """A molecule's library matches, of those _scored_distinct gives, that keep their documentation under
    PUBCHEM_SEEN_PENALTY: those whose cosine reaches PUBCHEM_SEEN_BELOW, or PUBCHEM_BELOW if lower, by InChIKey14."""
    below = min(PUBCHEM_SEEN_BELOW, PUBCHEM_BELOW)
    return {key for _, key, score in scored if key in library_keys and score >= below}


@lru_cache(maxsize=500_000)
def _fingerprint(smiles: str):
    """A molecule's Morgan fingerprint (radius 2, 2,048 bits); None if RDKit cannot read it."""
    molecule = Chem.MolFromSmiles(smiles)
    return None if molecule is None else rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048).GetFingerprint(molecule)


def _support(candidates: list[str], supporters: list[tuple[str, float]]) -> np.ndarray:
    """Each candidate SMILES' greatest Morgan Tanimoto similarity to one of the supporters, times its cosine."""
    support = np.zeros(len(candidates))
    supporting = [(_fingerprint(smiles), cosine) for smiles, cosine in supporters]
    supporting = [(fingerprint, cosine) for fingerprint, cosine in supporting if fingerprint is not None]
    for index, smiles in enumerate(candidates):
        fingerprint = _fingerprint(smiles)
        if fingerprint is not None and supporting:
            similarities = DataStructs.BulkTanimotoSimilarity(fingerprint, [held for held, _ in supporting])
            support[index] = max(similarity * cosine for similarity, (_, cosine) in zip(similarities, supporting))
    return support


def _masses(spectra: pd.DataFrame) -> pd.Series:
    """Each molecule's mass: the median of those its spectra's adducts and precursor m/z give (_molecule_mass)."""
    masses = pd.Series([_molecule_mass(str(adduct), float(mz)) for adduct, mz in
                        zip(spectra["adduct"], spectra["precursor_mz"])], dtype=float)
    return masses.groupby(spectra["molecule_id"].to_numpy(), sort=False).median()


def _documented(spectra: pd.DataFrame, directory: Path | None = None, library_keys: set | None = None,
                matched: dict[str, set] | None = None, supporters: dict[str, list[tuple[str, float]]] | None = None
                ) -> dict[str, list[tuple[str, str]]]:
    """Each molecule's TOP_K best-documented PubChem structures within PUBCHEM_PPM of its mass, one per InChIKey14.

    A molecule's mass is _masses'. A structure is as documented as
    ln(1 + its substance records) + ln(1 + its PubMed articles), the
    dataset's prior, plus PUBCHEM_NP_BONUS when it is a known natural
    product, less PUBCHEM_SEEN_PENALTY when the library holds it but it is
    not one of the molecule's `matched` library matches; ties keep the order
    of mass. With PUBCHEM_SUPPORT, the PUBCHEM_POOL best documented are
    reranked by that plus PUBCHEM_SUPPORT times their _support from the
    molecule's `supporters`.

    Args:
        spectra: The molecules' spectra, with "molecule_id", "adduct" and "precursor_mz".
        directory: PUBCHEM_DATASET's directory; _pubchem_dir() if None.
        library_keys: The library's InChIKey14s; none if None.
        matched: Each molecule's library matches that keep their documentation, as _matched gives them.
        supporters: Each molecule's best library matches as SMILES and cosine; no support if None.

    Returns:
        Each molecule's guesses as SMILES and InChIKey14, best documented first; none for a molecule without a mass.
    """
    medians = _masses(spectra)
    if PUBCHEM_DOCUMENTED_UNTIL is not None and time.time() - _STARTED > PUBCHEM_DOCUMENTED_UNTIL:
        _stage(f"Out of time for the documented list: {len(medians):,} molecules left without it")
        return {molecule_id: [] for molecule_id in medians.sort_values().index}
    parts = _pubchem_parts(directory or _pubchem_dir())
    held = np.unique(np.array([key.encode() for key in library_keys or ()], dtype="S14"))  # sorted, to search
    guesses = {}
    for molecule_id, mass in medians.sort_values().items():  # in the files' order, so mapped reads stay close
        if PUBCHEM_DOCUMENTED_UNTIL is not None and time.time() - _STARTED > PUBCHEM_DOCUMENTED_UNTIL:
            left = [molecule for molecule in medians.index if molecule not in guesses]
            _stage(f"Out of time for the documented list: {len(left):,} molecules left without it")
            guesses |= {molecule: [] for molecule in left}
            break
        windows = []  # each part's index, first row and rows past the last within PUBCHEM_PPM of the mass
        if np.isfinite(mass):
            for index, part in enumerate(parts):
                start = np.searchsorted(part["mass"], mass * (1 - PUBCHEM_PPM * 1e-6), side="left")
                stop = np.searchsorted(part["mass"], mass * (1 + PUBCHEM_PPM * 1e-6), side="right")
                if stop > start:
                    windows.append((index, start, stop))
        # Each window's keys and offsets in one read each, its SMILES once one of them is guessed: on Kaggle's
        # network mount a read is a round trip, which reading rows one by one makes for every row.
        found = np.concatenate([np.full(stop - start, number) for number, (_, start, stop) in enumerate(windows)]
                               or [np.empty(0, int)])
        rows = np.concatenate([np.arange(stop - start) for _, start, stop in windows] or [np.empty(0, int)])
        keys = np.concatenate([np.asarray(parts[index]["ik14"][start:stop]) for index, start, stop in windows]
                              or [np.empty(0, "S14")])
        offsets = [np.asarray(parts[index]["off"][start:stop + 1]) for index, start, stop in windows]
        texts = [None] * len(windows)
        cited = np.concatenate([
            parts[index]["lsid"][start:stop].astype(np.float32) + parts[index]["lpmid"][start:stop].astype(np.float32)
            for index, start, stop in windows] or [np.empty(0, np.float32)])
        natural = np.concatenate([parts[index]["np"][start:stop] > 0 for index, start, stop in windows]
                                 or [np.empty(0, bool)])
        if _OUTSIDE and molecule_id in _OUTSIDE:  # TEST_LIKE_OUTSIDE_SPLIT: its answer poorly documented, no NP
            answer = keys == _OUTSIDE[molecule_id].encode()
            cited[answer], natural[answer] = OUTSIDE_CITED, False
        if _LOWDOC and molecule_id in _LOWDOC:  # TEST_LIKE_LOWDOC_SPLIT: its answer poorly documented
            cited[keys == _LOWDOC[molecule_id].encode()] = OUTSIDE_CITED
        documentation = cited + np.float32(PUBCHEM_NP_BONUS) * natural
        seen = np.zeros(len(keys), bool)
        if PUBCHEM_SEEN_PENALTY and len(held):
            kept = np.array([key.encode() for key in (matched or {}).get(molecule_id, ())], dtype="S14")
            seen = (held[np.minimum(np.searchsorted(held, keys), len(held) - 1)] == keys) & ~np.isin(keys, kept)
            documentation -= np.float32(PUBCHEM_SEEN_PENALTY) * seen
        if CANDIDATES is not None:
            _dump_documented(molecule_id, keys, documentation, cited, natural, seen)
        guessed, scores = {}, []  # the best documented's SMILES by InChIKey14, and their documentation
        pool = PUBCHEM_POOL if PUBCHEM_SUPPORT and supporters is not None else TOP_K
        for best in np.argsort(-documentation, kind="stable"):
            key = keys[best].decode()
            if key not in guessed:
                window, row = found[best], rows[best]
                start = offsets[window][0]
                if texts[window] is None:
                    index, first, stop = windows[window]
                    texts[window] = np.asarray(parts[index]["smiles"][start:offsets[window][-1]]).tobytes()
                guessed[key] = texts[window][offsets[window][row] - start:offsets[window][row + 1] - start].decode()
                scores.append(documentation[best])
                if len(guessed) == pool:
                    break
        ranked = list(guessed.items())
        if pool > TOP_K and ranked:
            support = _support([smiles for _, smiles in ranked], supporters.get(molecule_id, []))
            order = np.argsort(-(np.array(scores, dtype=float) + PUBCHEM_SUPPORT * support), kind="stable")
            ranked = [ranked[index] for index in order]
        guesses[molecule_id] = [(smiles, key) for key, smiles in ranked[:TOP_K]]
    console.log(f"Found PubChem structures within {PUBCHEM_PPM:g} ppm for "
                f"{sum(map(bool, guesses.values())):,} of {len(guesses):,} molecules")
    _stage(f"Found PubChem structures for {len(guesses):,} molecules")
    return guesses


def _documented_placed(guesses: list[str], scored: list[tuple[str, str, float]], documented: list[tuple[str, str]],
                       library_keys: set, external: list[tuple[str, str]] = (), record: dict | None = None) -> list[str]:
    """A molecule's guesses with its PubChem ones placed among them by PUBCHEM_PLACEMENT, at most TOP_K.

    Args:
        guesses: Its guesses, de novo ones placed.
        scored: Its library matches and analogs as _scored_distinct gives them.
        documented: Its PubChem guesses as _documented gives them.
        library_keys: The library's InChIKey14s, which tell its matches from analogs.
        external: External matches that lead every other guess (EXTERNAL_FIRST), as SMILES and InChIKey14, best first.
        record: Filled, if given (CANDIDATE_DUMP), with what the placement reads besides `documented`: "external",
            "guesses" (each with the key it is told apart by, and whether its library match is confident) and "gate"
            (whether any match is).

    Returns:
        Its guesses, each InChIKey14 once, in the first of its places.
    """
    keys = {smiles: key for smiles, key, _ in scored}
    confident = {key for _, key, score in scored if key in library_keys and score >= PUBCHEM_BELOW}
    if record is not None:
        record.update(external=list(external), gate=bool(confident), guesses=[
            (smiles, keys.get(smiles) or _inchikey14(smiles), keys.get(smiles) in confident) for smiles in guesses])
    if PUBCHEM_PLACEMENT == "gate":
        lead = guesses if confident else []
    else:  # "confident"
        lead = [smiles for smiles in guesses if keys.get(smiles) in confident]
    led = set(lead)
    ordered = list(external) + [(smiles, keys.get(smiles) or _inchikey14(smiles)) for smiles in lead] + documented
    ordered += [(smiles, keys.get(smiles) or _inchikey14(smiles)) for smiles in guesses if smiles not in led]
    placed, seen = [], set()
    for smiles, key in ordered:
        key = key or smiles  # RDKit cannot read it: its own identity
        if key not in seen:
            seen.add(key)
            placed.append(smiles)
    return placed[:TOP_K]


# ---- FPNet ----

_FPNET = None  # (the checkpoints read, FPNET_CHECKPOINTS' and FPNET_EXTRA's FPNets), loaded once per process
_OUTSIDE: dict[str, str] | None = None  # each molecule's answer InChIKey14 while TEST_LIKE_OUTSIDE_SPLIT is guessed
_LOWDOC: dict[str, str] | None = None  # and while TEST_LIKE_LOWDOC_SPLIT is
_FOLDS = None  # FPNET_FOLDS' identity fold of each InChIKey14, and the panel's InChIKey14s, read once per process
_UNTRAINED: set = set()  # answers of registered external spectra no train structure is: no model saw them
_POOL = None  # FPNET_POOL's masses, InChIKey14s, SMILES, documentation and packed fingerprints, read once per process
_POOL_LOCK = threading.Lock()  # held while they are read, so a caller waits for _prefetched_pool's read
_POOL_KEYS = None  # _pool's InChIKey14s as sorted unique bytes, for UNMATCHED_TIER_OUTSIDE, built once per process
_NP_PRIOR = None  # NP_PRIOR's weights over FPNet's bits, read once per process


_LOTUS = None  # NP_KNOWLEDGE's ln(1 + references) by InChIKey14, read once per process


def _lotus_references() -> dict[str, float]:
    """ln(1 + LOTUS references) of each NP_KNOWLEDGE natural product, by InChIKey14"""
    global _LOTUS
    if _LOTUS is None:
        table = pd.read_parquet(_dataset_dir(*NP_KNOWLEDGE[:2]) / NP_KNOWLEDGE[2], columns=["ik14", "n_references"])
        table = table.drop_duplicates("ik14")
        _LOTUS = dict(zip(table["ik14"].astype(str), np.log1p(table["n_references"].fillna(0).astype(float))))
    return _LOTUS


def _np_prior() -> np.ndarray:
    """NP_PRIOR's weights over FPNet's bits (its bias, which ranks nothing, left off), read once per process"""
    global _NP_PRIOR
    if _NP_PRIOR is None:
        _NP_PRIOR = np.load(_dataset_dir(*NP_PRIOR[:2]) / NP_PRIOR[2])[:-1].astype(np.float32)
    return _NP_PRIOR


def _pool_keys() -> np.ndarray:
    """_pool's InChIKey14s, sorted unique, as 14-byte strings (a tier window's keys are), made once per process"""
    global _POOL_KEYS
    if _POOL_KEYS is None:
        _POOL_KEYS = np.unique(np.array([str(key).encode() for key in _pool()[1]], dtype="S14"))
    return _POOL_KEYS
_QUERY_PEAKS: pd.DataFrame | None = None  # FPNET_COLUMNS of the train rows _validate guesses, read before it forks
FPNET_ADDUCTS = (  # the adducts FPNet embeds, by index: the test's ten, the others it was trained on, then unknown
    "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-",
    "[M+Cl]-", "[M+Li]+", "[M-H2O]+", "[M]+", "[M+2H]2+", "[M+3H]3+", "[M+H+Na]2+", "[M+HNa]2+", "[M+2Na]2+",
    "[M+2Na-H]+", "[M+Ca]2+", "[M+CH3OH+H]+", "[M+CH3CN+H]+", "[M+CH3CN+Na]+", "[M+C2H4N]+", "[M+CH5O]+",
    "[M-H2N]+", "[M-NH3+H]+", "[M-H5O3]+", "[M-CH3]+", "[M+H-CH3]+", "[M-2H]-", "[M-2H]2-", "[M-H2]2-", "[M]-",
    "[M+HCOO]-", "[M+C2H4O2-H]-", "[M+CH3COO]-", "[M+Br]-", "[M+Na-2H]-", "[M+K-2H]-", "[M+Na-H2]-", "[M+K-H2]-",
    "[M-CH3]-", "[M-C3H6NO2]-", "[M+C2F3O2]-", "[M+CF3COO]-", "[2M+H]+", "[2M+Na]+", "[2M+K]+", "[2M+NH4]+",
    "[2M+Ca]2+", "[2M-H]-", "[2M+CH2O2-H]-", "[2M+C2H4O2-H]-", "[2M+Na-2H]-", "[2M+Cl]-", "[3M+H]+", "[3M+Na]+",
    "[3M-H]-", "<unk>",
)
FPNET_PEAKS = 160  # most intense peaks of a query FPNet reads


def _fpnet_peaks(mz, intensities, precursor: float) -> tuple[np.ndarray, np.ndarray]:
    """A query's peaks as FPNet reads them: those at m/z up to 2 past the precursor's and at least 0.1% of the
    base peak, the FPNET_PEAKS most intense, by m/z, with square-rooted intensities relative to the base peak."""
    mz, intensities = np.asarray(mz, np.float64), np.asarray(intensities, np.float64)
    keep = (mz <= precursor + 2.0) & (mz > 0)
    mz, intensities = mz[keep], intensities[keep]
    if len(mz) == 0 or intensities.max() <= 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    intensities = intensities / intensities.max()
    keep = intensities >= 1e-3
    mz, intensities = mz[keep], intensities[keep]
    if len(mz) > FPNET_PEAKS:
        top = np.argsort(-intensities)[:FPNET_PEAKS]
        mz, intensities = mz[top], intensities[top]
    order = np.argsort(mz)
    return mz[order].astype(np.float32), np.sqrt(intensities[order]).astype(np.float32)


def _fpnet_merged(pairs: list) -> tuple[np.ndarray, np.ndarray]:
    """Several spectra of a molecule as one, as FPNet was evaluated: each relative to its base peak, and of peaks
    under 0.005 apart in m/z the most intense, a run of them compared with its latest kept peak."""
    mzs, levels = [], []
    for mz, intensities in pairs:
        mz, intensities = np.asarray(mz, np.float64), np.asarray(intensities, np.float64)
        if len(mz) and intensities.max() > 0:
            mzs.append(mz)
            levels.append(intensities / intensities.max())
    if not mzs:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    mz, intensities = np.concatenate(mzs), np.concatenate(levels)
    order = np.argsort(mz)
    mz, intensities = mz[order], intensities[order]
    keep, last = np.ones(len(mz), bool), 0
    for index in range(1, len(mz)):
        if mz[index] - mz[last] < 0.005:
            if intensities[index] >= intensities[last]:
                keep[last], last = False, index
            else:
                keep[index] = False
        else:
            last = index
    return mz[keep].astype(np.float32), intensities[keep].astype(np.float32)


def _fpnet_network(checkpoint: dict):
    """FPNet, as Ahmed Berat Özer built it (casmi26-v3-models' casmi/fpnet.py), with a checkpoint's weights.

    A transformer over a query's peaks (each embedded by its m/z, its loss
    from the precursor and its intensity) and one token of the query (its
    precursor m/z, collision energy, adduct, merged spectra and polarity),
    read out as the logits of each fingerprint bit being set.
    """
    import torch
    from torch import nn
    from torch.nn import functional

    class Sinusoids(nn.Module):  # a scalar embedded at wavelengths from 10^low to 10^high
        def __init__(self, dim, low=-2.0, high=3.3):
            super().__init__()
            waves = torch.pow(10.0, (high - low) * torch.linspace(0, 1, dim // 2) + low)
            self.register_buffer("inv", (2 * np.pi) / waves)

        def forward(self, x):
            angles = x.unsqueeze(-1) * self.inv
            return torch.cat([torch.sin(angles), torch.cos(angles)], -1)

    class Block(nn.Module):  # pre-norm self-attention and feed-forward
        def __init__(self, d, heads):
            super().__init__()
            self.h = heads
            self.n1, self.qkv, self.o = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.n2 = nn.LayerNorm(d)
            self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(0.0), nn.Linear(4 * d, d))

        def forward(self, x, pad):
            batch, tokens, d = x.shape
            q, k, v = self.qkv(self.n1(x)).view(batch, tokens, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
            attended = functional.scaled_dot_product_attention(q, k, v, attn_mask=(~pad)[:, None, None, :])
            x = x + self.o(attended.transpose(1, 2).reshape(batch, tokens, d))
            return x + self.ff(self.n2(x))

    class Network(nn.Module):
        def __init__(self, nbits, d, layers, heads):
            super().__init__()
            self.nbits = nbits
            self.mz_emb, self.nl_emb, self.prec_emb = Sinusoids(d), Sinusoids(d), Sinusoids(d)
            self.int_emb, self.pk = nn.Linear(2, d), nn.Linear(3 * d, d)
            self.ad = nn.Embedding(len(FPNET_ADDUCTS), d)
            self.ce_emb = Sinusoids(d // 4, low=0.0, high=2.2)
            self.gl = nn.Linear(d + d // 4 + 4, d)
            self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
            self.norm = nn.LayerNorm(d)
            self.head = nn.Sequential(nn.Linear(2 * d, 2048), nn.GELU(), nn.Dropout(0.0), nn.Linear(2048, nbits))
            self.elem_head = nn.Sequential(nn.Linear(2 * d, 256), nn.GELU(), nn.Linear(256, 10))  # unused here

        def forward(self, mz, intensities, pad, precursor, adduct, energy, energy_known, merged, mode):
            losses = (precursor[:, None] - mz).clamp(min=0)
            peaks = self.pk(torch.cat([self.mz_emb(mz), self.nl_emb(losses),
                                       self.int_emb(torch.stack([intensities, intensities * intensities], -1))], -1))
            query = self.gl(torch.cat([self.prec_emb(precursor), self.ce_emb(energy / 10.0 + 1.0),
                                       energy_known.unsqueeze(-1), merged.unsqueeze(-1), mode.unsqueeze(-1),
                                       torch.log1p(precursor).unsqueeze(-1) / 10.0], -1)) + self.ad(adduct)
            x = torch.cat([query.unsqueeze(1), peaks], 1)
            pad = torch.cat([torch.zeros(len(pad), 1, dtype=torch.bool, device=pad.device), pad], 1)
            for block in self.blocks:
                x = block(x, pad)
            x = self.norm(x)
            held = (~pad[:, 1:]).float().unsqueeze(-1)
            mean = (x[:, 1:] * held).sum(1) / held.sum(1).clamp(min=1)
            return self.head(torch.cat([x[:, 0], mean], -1))

    network = Network(checkpoint["nbits"], checkpoint["d"], checkpoint["layers"], checkpoint.get("heads", 8))
    network.load_state_dict(checkpoint["model"])
    return network.eval()


def _fpnet() -> list:
    """FPNET_CHECKPOINTS' FPNets, then FPNET_EXTRA's, on a GPU if there is one, else the CPU, loaded once per process
    (again when FPNET_EXTRA changes).

    Their weights are read as tensors only (torch.load's weights_only), so
    the checkpoints can run no code. Loaded only where they run: one loaded
    before _validate forks would start threads its forked splits deadlock
    on. The VALIDATION_PROCESSES splits scored at once share N_JOBS threads.
    """
    global _FPNET
    paths = [_dataset_dir(*FPNET_MODELS) / name for name in FPNET_CHECKPOINTS]
    paths += [_dataset_dir(owner, slug) / name for owner, slug, name in FPNET_EXTRA]
    if _FPNET is None or _FPNET[0] != paths:
        import torch
        torch.set_num_threads(max(1, N_JOBS // VALIDATION_PROCESSES))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _stage(f"Loading {len(paths)} FPNets on the {device}")
        _FPNET = (paths, [_fpnet_network(torch.load(path, map_location="cpu", weights_only=True)).to(device)
                          for path in paths])
    return _FPNET[1]


def _fpnet_mean(rows: list[tuple[int, np.ndarray]]) -> np.ndarray:
    """A query's logits from those of the models reading it, as (index in _fpnet(), logits): the mean of the
    FPNET_CHECKPOINTS models', or, when FPNET_EXTRA models read it too, that mean and theirs weighed
    1 - FPNET_EXTRA_WEIGHT and FPNET_EXTRA_WEIGHT."""
    own = [logits for index, logits in rows if index < len(FPNET_CHECKPOINTS)]
    extra = [logits for index, logits in rows if index >= len(FPNET_CHECKPOINTS)]
    if not own or not extra:
        return np.mean(own or extra, axis=0)
    return (1 - FPNET_EXTRA_WEIGHT) * np.mean(own, axis=0) + FPNET_EXTRA_WEIGHT * np.mean(extra, axis=0)


_SPEC2MOL = None  # SPEC2MOL's network, loaded once per process


def _spec2mol_network(checkpoint: dict):
    """SPEC2MOL's network as its TRAINING.md and spec2mol_model.py describe it, with a checkpoint's weights.

    A spectrum's peaks (m/z / 1000, square-rooted relative intensity,
    precursor less m/z / 1000, and sinusoids of m/z and loss at wavelengths
    0.01 to 1,000) are embedded, a token of its precursor, collision energy
    and polarity plus its adduct leads them through a transformer, and the
    lead token is projected to a unit vector (and to fingerprint logits,
    unused here); a structure's fingerprint bits pass a two-layer network to
    a unit vector; a pair scores their cosine.
    """
    import torch
    from torch import nn
    from torch.nn import functional

    settings = checkpoint["cfg"]

    class Network(nn.Module):
        def __init__(self, d, layers, heads, emb, dropout, nfreq):
            super().__init__()
            self.nfreq = nfreq
            self.peak = nn.Linear(3 + 4 * nfreq, d)
            self.meta = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
            self.adduct = nn.Embedding(16, d)
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.spec_proj = nn.Linear(d, emb)
            self.fp_head = nn.Linear(d, SPEC2MOL_BITS)
            self.mol = nn.Sequential(nn.Linear(SPEC2MOL_BITS, 1024), nn.GELU(), nn.Dropout(dropout), nn.Linear(1024, emb))
            self.log_scale = nn.Parameter(torch.tensor(0.0))

        def encode_spectra(self, peaks, counts, meta, adduct):
            waves = torch.logspace(np.log10(0.01), np.log10(1000.0), self.nfreq, device=peaks.device)
            angles = 2 * np.pi * torch.cat([peaks[..., 0:1] * 1000.0 / waves, peaks[..., 2:3] * 1000.0 / waves], -1)
            x = self.peak(torch.cat([peaks, angles.sin(), angles.cos()], -1))
            lead = self.cls.expand(len(x), -1, -1) + self.meta(meta)[:, None] + self.adduct(adduct)[:, None]
            x = torch.cat([lead, x], 1)
            pad = torch.arange(x.shape[1], device=x.device)[None] > counts[:, None]
            return functional.normalize(self.spec_proj(self.norm(self.encoder(x, src_key_padding_mask=pad)[:, 0])), dim=-1)

        def encode_molecules(self, bits):
            return functional.normalize(self.mol(bits), dim=-1)

    network = Network(**settings)
    network.load_state_dict(checkpoint["model"])
    return network.eval()


def _spec2mol():
    """SPEC2MOL's network on a GPU if there is one, else the CPU, loaded once per process (weights only)."""
    global _SPEC2MOL
    if _SPEC2MOL is None:
        import torch
        owner, slug, name = SPEC2MOL
        device = "cuda" if torch.cuda.is_available() else "cpu"
        checkpoint = torch.load(_dataset_dir(owner, slug) / name, map_location="cpu", weights_only=True)
        _SPEC2MOL = _spec2mol_network(checkpoint).to(device)
        _stage(f"Loaded {name} of {owner}/{slug} on the {device}")
    return _SPEC2MOL


def _spec2mol_spectrum(mz, intensities, precursor: float, adduct: str, mode: str, energy):
    """One spectrum as SPEC2MOL reads it (its spec2mol_features.spectrum): its SPEC2MOL_PEAKS most intense usable peaks by
    m/z, then its precursor, mean collision energy, whether it is known and its polarity, and its adduct's number;
    None with fewer than 3 usable peaks."""
    mz, intensities = np.asarray(mz, np.float64), np.asarray(intensities, np.float64)
    keep = np.isfinite(mz) & np.isfinite(intensities) & (mz > 0) & (intensities > 0)
    mz, intensities = mz[keep], intensities[keep]
    if len(mz) < 3:
        return None
    top = np.argsort(-intensities, kind="stable")[:SPEC2MOL_PEAKS]
    top = top[np.argsort(mz[top], kind="stable")]
    mz, intensities = mz[top], intensities[top] / intensities[top].max()
    peaks = np.zeros((SPEC2MOL_PEAKS, 3), np.float32)
    peaks[:len(mz)] = np.stack([mz / 1000.0, np.sqrt(intensities), (float(precursor) - mz) / 1000.0], 1).astype(
        np.float16)  # as it was trained, from float16 arrays
    energies = np.atleast_1d(np.asarray(energy, dtype=float)) if energy is not None else np.zeros(0)
    energies = energies[np.isfinite(energies)]
    meta = np.array((float(precursor) / 1000.0, np.clip(energies.mean(), 0, 500) / 100.0 if len(energies) else 0.0,
                     float(len(energies) > 0), 1.0 if str(mode).lower().startswith("pos") else -1.0), np.float32)
    return peaks, len(mz), meta, SPEC2MOL_ADDUCTS.index(adduct) + 1 if adduct in SPEC2MOL_ADDUCTS else 0


def _spec2mol_queries(peaks: pd.DataFrame) -> dict[str, np.ndarray]:
    """Each molecule's SPEC2MOL query: the mean of its read spectra's unit embeddings (`peaks`, with "molecule_id" and
    FPNET_COLUMNS); a molecule with no spectrum read has none."""
    import torch
    network = _spec2mol()
    device = next(network.parameters()).device
    read = [(molecule_id, _spec2mol_spectrum(*row)) for molecule_id, *row in zip(
        peaks["molecule_id"], peaks["ms2_mzs"], peaks["ms2_normalized_intensities"], peaks["precursor_mz"],
        peaks["adduct"].astype(str), peaks["ionization_mode"].astype(str), peaks["collision_energy_ev"])]
    read = [(molecule_id, spectrum) for molecule_id, spectrum in read if spectrum is not None]
    embedded = []
    with torch.inference_mode():
        for first in range(0, len(read), 256):
            batch = [spectrum for _, spectrum in read[first:first + 256]]
            columns = [torch.as_tensor(np.stack([spectrum[column] for spectrum in batch]), device=device)
                       for column in range(4)]
            embedded.append(network.encode_spectra(columns[0].float(), columns[1].long(), columns[2].float(),
                                                   columns[3].long()).float().cpu().numpy())
    embedded = np.concatenate(embedded) if embedded else np.zeros((0, 0), np.float32)
    queries = {}  # keyed as `peaks` names its molecules: strings on Kaggle, train sources in validation
    for (molecule_id, _), row in zip(read, embedded):
        queries.setdefault(molecule_id, []).append(row)
    return {molecule_id: np.mean(rows, axis=0) for molecule_id, rows in queries.items()}


def _spec2mol_scores(query: np.ndarray, bits: np.ndarray) -> np.ndarray:
    """SPEC2MOL's score of each structure for a molecule's query: the cosine of the structure's embedding, from its
    unpacked fingerprint bits, with the query (whose norm is the same for every structure)."""
    import torch
    network = _spec2mol()
    device = next(network.parameters()).device
    scores = []
    with torch.inference_mode():
        for first in range(0, len(bits), 4096):
            embedded = network.encode_molecules(torch.as_tensor(bits[first:first + 4096], device=device).float())
            scores.append((embedded @ torch.as_tensor(query, device=device).float()).double().cpu().numpy())
    return np.concatenate(scores) if scores else np.zeros(0)


def _fpnet_folds(spectra: pd.DataFrame) -> dict[str, tuple[int, ...]]:
    """The FPNET_CHECKPOINTS models that never saw each molecule's answer, by molecule: the one trained without its
    identity fold, or every model for the panel's natural products, which none was trained on.

    Args:
        spectra: Validation spectra, with "molecule_id" and their answer's "inchikey14".

    Raises:
        KeyError: If a molecule's answer has no identity fold, so that any model may have seen it.
    """
    global _FOLDS
    if _FOLDS is None:
        structures = pd.read_parquet(_dataset_dir(*FPNET_FOLDS[:2]) / FPNET_FOLDS[2],
                                     columns=["inchikey14", "scorer_key", "fold_identity"])
        folds = dict(zip(structures["scorer_key"], structures["fold_identity"]))
        folds.update(zip(structures["inchikey14"], structures["fold_identity"]))
        split = pd.read_parquet(_dataset_dir(*FPNET_MODELS) / "split.parquet", columns=["inchikey14", "fold"])
        _FOLDS = (folds, set(split.loc[split["fold"] == "np", "inchikey14"]))
    folds, panel = _FOLDS
    every = tuple(range(len(FPNET_CHECKPOINTS) + (len(FPNET_EXTRA) if VALIDATION_ALL_MODELS else 0)))
    answers = spectra.groupby("molecule_id", sort=False)["inchikey14"].first().astype(str)
    return {molecule_id: every if VALIDATION_ALL_MODELS or key in panel or key in _UNTRAINED else (int(folds[key]),)
            for molecule_id, key in answers.items()}


_FPNET_KEYED_FROM: int | None = None  # the first row past train's own: registered sets' and the external library's
# rows are numbered by what a run appends, so the same rows can name other molecules in another run; _fpnet_logits keys
# such molecules' logits by molecule too (train's rows stay keyed as before, so their cached logits stay valid)


def _fpnet_logits(peaks: pd.DataFrame, models: dict[str, tuple[int, ...]] | None = None) -> dict[str, np.ndarray]:
    """_fpnet_computed's logits of each molecule, those FPNET_CACHE holds read from it and the rest kept there.

    The cache keeps a molecule's logits by its train rows (`peaks`' index)
    and models, in a file named by the code and constants that compute them,
    so a validation run whose FPNet queries cannot have changed reads them.
    """
    compute = _fpnet_viewed if FPNET_SINGLE_VIEWS else _fpnet_computed
    if FPNET_CACHE is None:
        return compute(peaks, models)
    digest = hashlib.sha256()
    for function in (_fpnet_peaks, _fpnet_merged, _fpnet_network, _fpnet_mean, compute):
        digest.update(inspect.getsource(function).encode())
    digest.update(repr((FPNET_MODELS, FPNET_CHECKPOINTS, FPNET_EXTRA, FPNET_EXTRA_WEIGHT, FPNET_SPECTRA, FPNET_PEAKS,
                        FPNET_ADDUCTS)).encode())
    path = FPNET_CACHE / f"{digest.hexdigest()}.pickle"
    stored = pickle.loads(path.read_bytes()) if path.is_file() else {}
    every = tuple(range(len(FPNET_CHECKPOINTS)))
    keys = {molecule_id: (np.asarray(rows, np.int64).tobytes(), (models or {}).get(molecule_id, every))
            + ((str(molecule_id),) if _FPNET_KEYED_FROM is not None and np.max(np.asarray(rows)) >= _FPNET_KEYED_FROM
               else ())
            for molecule_id, rows in peaks.groupby("molecule_id", sort=False).groups.items()}
    missing = [molecule_id for molecule_id, key in keys.items() if key not in stored]
    if missing:
        computed = compute(peaks[peaks["molecule_id"].isin(missing)], models)
        stored.update((keys[molecule_id], computed[molecule_id]) for molecule_id in missing if molecule_id in computed)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(stored))
    console.log(f"Read the FPNet logits of {len(keys) - len(missing):,} of {len(keys):,} molecules from {FPNET_CACHE}")
    return {molecule_id: stored[key] for molecule_id, key in keys.items() if key in stored}


def _fpnet_computed(peaks: pd.DataFrame, models: dict[str, tuple[int, ...]] | None = None) -> dict[str, np.ndarray]:
    """Each molecule's FPNet logits: the mean over its polarities of the mean of its models'.

    Each polarity's first FPNET_SPECTRA spectra make one query as FPNet was
    evaluated: _fpnet_merged, then _fpnet_peaks at the first's precursor
    m/z and adduct, with their mean known collision energy and the
    acquisitions they merge.

    Args:
        peaks: The molecules' spectra, with "molecule_id" and FPNET_COLUMNS.
        models: The FPNET_CHECKPOINTS models reading each molecule, as _fpnet_folds gives them; every model reads
            a molecule it does not name, and every molecule when None.
    """
    import torch
    networks = _fpnet()
    adducts = {adduct: index for index, adduct in enumerate(FPNET_ADDUCTS)}
    queries, owners = [], []
    positive = (peaks["ionization_mode"].astype(str) == "positive").to_numpy()
    for (molecule_id, mode), group in peaks.groupby([peaks["molecule_id"].to_numpy(), positive], sort=False):
        group = group.iloc[:FPNET_SPECTRA]
        pairs = list(zip(group["ms2_mzs"], group["ms2_normalized_intensities"]))
        mz, intensities = pairs[0] if len(pairs) == 1 else _fpnet_merged(pairs)
        energies = [energy if energy is not None else [] for energy in group["collision_energy_ev"]]
        known = [mean for mean in (float(np.mean(energy)) for energy in energies if len(energy)) if np.isfinite(mean)]
        precursor = float(group["precursor_mz"].iat[0])
        queries.append((*_fpnet_peaks(mz, intensities, precursor), precursor,
                        adducts.get(str(group["adduct"].iat[0]), adducts["<unk>"]),
                        float(np.mean(known)) if known else 0.0, 1.0 if known else 0.0,
                        min(sum(max(1, len(energy)) for energy in energies), 8) / 4.0, 1.0 if mode else -1.0))
        owners.append(molecule_id)
    every = tuple(range(len(networks)))
    read_by = [(models or {}).get(owner, every) for owner in owners]
    outputs = [[] for _ in queries]  # each query's (model, logits) from each model reading it
    with torch.no_grad():
        for index, network in enumerate(networks):
            chosen = [query for query, chosen_models in enumerate(read_by) if index in chosen_models]
            for start in range(0, len(chosen), 64):
                batch = [queries[query] for query in chosen[start:start + 64]]
                width = max(1, max(len(query[0]) for query in batch))
                mz, intensities = np.zeros((len(batch), width), np.float32), np.zeros((len(batch), width), np.float32)
                pad = np.ones((len(batch), width), bool)
                for row, query in enumerate(batch):
                    mz[row, :len(query[0])], intensities[row, :len(query[1])] = query[0], query[1]
                    pad[row, :max(1, len(query[0]))] = False  # an empty query keeps one token, as FPNet was trained
                columns = list(zip(*(query[2:] for query in batch)))
                inputs = [torch.as_tensor(mz), torch.as_tensor(intensities), torch.as_tensor(pad),
                          torch.as_tensor(np.array(columns[0], np.float32)),
                          torch.as_tensor(np.array(columns[1], np.int64)),
                          *(torch.as_tensor(np.array(column, np.float32)) for column in columns[2:])]
                device = next(network.parameters()).device
                predicted = network(*(tensor.to(device) for tensor in inputs)).float().cpu().numpy()
                for query, row in zip(chosen[start:start + 64], predicted):
                    outputs[query].append((index, row))
    logits = {}
    for molecule_id, rows in zip(owners, outputs):
        logits.setdefault(molecule_id, []).append(_fpnet_mean(rows))
    return {molecule_id: np.mean(rows, axis=0) for molecule_id, rows in logits.items()}


def _fpnet_viewed(peaks: pd.DataFrame, models: dict[str, tuple[int, ...]] | None = None) -> dict[str, np.ndarray]:
    """_fpnet_computed's logits with FPNET_SINGLE_VIEWS: each polarity's merged query and, when it has several
    spectra, each spectrum read alone, its logits half the merged query's and half the mean of the single ones'.

    Each polarity's first FPNET_SPECTRA spectra make one query as FPNet was
    evaluated: _fpnet_merged, then _fpnet_peaks at the first's precursor
    m/z and adduct, with their mean known collision energy and the
    acquisitions they merge.

    Args:
        peaks: The molecules' spectra, with "molecule_id" and FPNET_COLUMNS.
        models: The FPNET_CHECKPOINTS models reading each molecule, as _fpnet_folds gives them; every model reads
            a molecule it does not name, and every molecule when None.
    """
    import torch
    networks = _fpnet()
    adducts = {adduct: index for index, adduct in enumerate(FPNET_ADDUCTS)}
    queries, owners = [], []  # each query, and its molecule, polarity group and whether it reads one spectrum alone
    positive = (peaks["ionization_mode"].astype(str) == "positive").to_numpy()
    groups = peaks.groupby([peaks["molecule_id"].to_numpy(), positive], sort=False)
    for number, ((molecule_id, mode), group) in enumerate(groups):
        group = group.iloc[:FPNET_SPECTRA]
        pairs = list(zip(group["ms2_mzs"], group["ms2_normalized_intensities"]))
        energies = [energy if energy is not None else [] for energy in group["collision_energy_ev"]]
        views = [(pairs, energies, group, False)]
        if FPNET_SINGLE_VIEWS and len(pairs) > 1:
            views += [([pair], [energy], group.iloc[[row]], True) for row, (pair, energy) in
                      enumerate(zip(pairs, energies))]
        for view_pairs, view_energies, view, single in views:
            mz, intensities = view_pairs[0] if len(view_pairs) == 1 else _fpnet_merged(view_pairs)
            known = [mean for mean in (float(np.mean(energy)) for energy in view_energies if len(energy))
                     if np.isfinite(mean)]
            precursor = float(view["precursor_mz"].iat[0])
            queries.append((*_fpnet_peaks(mz, intensities, precursor), precursor,
                            adducts.get(str(view["adduct"].iat[0]), adducts["<unk>"]),
                            float(np.mean(known)) if known else 0.0, 1.0 if known else 0.0,
                            min(sum(max(1, len(energy)) for energy in view_energies), 8) / 4.0,
                            1.0 if mode else -1.0))
            owners.append((molecule_id, number, single))
    every = tuple(range(len(networks)))
    read_by = [(models or {}).get(molecule_id, every) for molecule_id, _, _ in owners]
    outputs = [[] for _ in queries]  # each query's (model, logits) from each model reading it
    with torch.no_grad():
        for index, network in enumerate(networks):
            chosen = [query for query, chosen_models in enumerate(read_by) if index in chosen_models]
            for start in range(0, len(chosen), 64):
                batch = [queries[query] for query in chosen[start:start + 64]]
                width = max(1, max(len(query[0]) for query in batch))
                mz, intensities = np.zeros((len(batch), width), np.float32), np.zeros((len(batch), width), np.float32)
                pad = np.ones((len(batch), width), bool)
                for row, query in enumerate(batch):
                    mz[row, :len(query[0])], intensities[row, :len(query[1])] = query[0], query[1]
                    pad[row, :max(1, len(query[0]))] = False  # an empty query keeps one token, as FPNet was trained
                columns = list(zip(*(query[2:] for query in batch)))
                inputs = [torch.as_tensor(mz), torch.as_tensor(intensities), torch.as_tensor(pad),
                          torch.as_tensor(np.array(columns[0], np.float32)),
                          torch.as_tensor(np.array(columns[1], np.int64)),
                          *(torch.as_tensor(np.array(column, np.float32)) for column in columns[2:])]
                device = next(network.parameters()).device
                predicted = network(*(tensor.to(device) for tensor in inputs)).float().cpu().numpy()
                for query, row in zip(chosen[start:start + 64], predicted):
                    outputs[query].append((index, row))
    views = {}  # each polarity group's merged and single views' logits, each the mean of its models'
    for (molecule_id, number, single), rows in zip(owners, outputs):
        views.setdefault((molecule_id, number), ([], []))[single].append(_fpnet_mean(rows))
    logits = {}
    for (molecule_id, _), (merged, singles) in views.items():
        logits.setdefault(molecule_id, []).append(
            (np.mean(merged, axis=0) + np.mean(singles, axis=0)) / 2 if singles else np.mean(merged, axis=0))
    return {molecule_id: np.mean(rows, axis=0) for molecule_id, rows in logits.items()}


def _pool(loaded: bool = False) -> tuple[np.ndarray, ...]:
    """FPNET_POOL's masses (sorted), InChIKey14s, SMILES, documentation (ln(1 + substance records) + ln(1 + PubMed
    articles), PUBCHEM_DATASET's pool_* arrays) and packed fingerprints (memory-mapped, or `loaded` into memory),
    read once per process, by the first caller.

    Raises:
        ValueError: If they are not row for row.
    """
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            directory = _dataset_dir(*FPNET_POOL)
            meta = pd.read_parquet(directory / "pool_meta.parquet", columns=["key", "smiles", "mass"])
            prior = _pubchem_dir()
            documentation = (np.load(prior / "pool_lsid.npy").astype(np.float32)
                             + np.load(prior / "pool_lpmid.npy").astype(np.float32))
            fingerprints = np.load(directory / "pool_fp.npy", mmap_mode=None if loaded else "r")
            if not len(meta) == len(documentation) == len(fingerprints):
                raise ValueError(f"{directory}'s pool and {prior}'s pool_* arrays are not row for row")
            _POOL = (meta["mass"].to_numpy(), meta["key"].to_numpy(), meta["smiles"].to_numpy(), documentation,
                     fingerprints)
        return _POOL


def _prefetched_pool() -> threading.Thread | None:
    """Starts _pool's read, its fingerprints into memory, in a daemon thread (POOL_PREFETCH), whose lock makes the next
    caller wait for it; None, starting nothing, without POOL_PREFETCH or FPNET."""
    if not (POOL_PREFETCH and FPNET):
        return None
    thread = threading.Thread(target=_pool, kwargs={"loaded": True}, name="pool-prefetch", daemon=True)
    thread.start()
    return thread


def _fingerprinted(spectra: pd.DataFrame, peaks: pd.DataFrame, models: dict[str, tuple[int, ...]] | None = None,
                   library_keys: set | None = None, matched: dict[str, set] | None = None,
                   scored: dict[str, list[tuple[str, str, float]]] | None = None,
                   logits: dict[str, np.ndarray] | None = None,
                   analogs: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
                   measured: dict[str, list] | None = None, spec2mol: dict[str, np.ndarray] | None = None
                   ) -> dict[str, list[tuple[str, str]]]:
    """Each molecule's TOP_K candidate-pool structures within PUBCHEM_PPM of its mass, ranked by FPNet.

    A structure scores its fingerprint dotted with the FPNet logits of the
    molecule's spectra (f.z, FPNet's log-likelihood up to a constant),
    standardized over the window's best FPNET_STANDARDIZED if set, plus
    FPNET_POP times its documentation, less FPNET_SEEN_PENALTY when the
    library holds it but it is not one of the molecule's `matched` library
    matches; ties keep the order of mass. With FPNET_LEARNED, the structures
    _pool_rows keeps score their _pool_features weighted by it instead, and
    with FPNET_RANKER that ranker's score of them.

    Args:
        spectra: The molecules' spectra, with "molecule_id", "adduct" and "precursor_mz".
        peaks: The same spectra with "molecule_id" and FPNET_COLUMNS.
        models: The models reading each molecule, as _fpnet_logits takes them.
        library_keys: The library's InChIKey14s; none if None.
        matched: Each molecule's library matches that escape FPNET_SEEN_PENALTY, as _matched gives them.
        scored: Each molecule's library matches as _scored_distinct gives them, which FPNET_LEARNED's features read.
        logits: The molecules' _fpnet_logits, if already read.
        analogs: Each molecule's _spectral_analogs, whose _analog_support FPNET_SUPPORT weighs; none if None.
        measured: Each molecule's spectra as _fragment_scores reads them, which FPNET_FRAGMENT weighs; none if None.
        spec2mol: Each molecule's _spec2mol_queries, whose _spec2mol_scores SPEC2MOL_POOL weighs; none if None.

    Returns:
        Each molecule's guesses as SMILES and InChIKey14, best first; none without a mass or a spectrum.
    """
    logits = _fpnet_logits(peaks, models) if logits is None else logits
    masses, keys, smiles, documentation, fingerprints = _pool()
    nbits = _fpnet()[0].nbits
    held = np.sort(np.array(list(library_keys or ()), dtype=object))  # to search
    guesses = {}
    for molecule_id, mass in _masses(spectra).sort_values().items():  # in the file's order
        guesses[molecule_id] = []
        if molecule_id not in logits or not np.isfinite(mass):
            continue
        start = np.searchsorted(masses, mass * (1 - PUBCHEM_PPM * 1e-6), side="left")
        stop = np.searchsorted(masses, mass * (1 + PUBCHEM_PPM * 1e-6), side="right")
        bits = np.unpackbits(np.asarray(fingerprints[start:stop]), axis=1)[:, :nbits].astype(np.float32)
        fz = scores = bits @ logits[molecule_id].astype(np.float32)
        if FPNET_STANDARDIZED and len(scores) > 1:
            best = np.sort(scores)[-FPNET_STANDARDIZED:]
            scores = (scores - best.mean()) / max(float(best.std()), 1e-6)
        window_documentation = documentation[start:stop]
        if _LOWDOC and molecule_id in _LOWDOC:  # TEST_LIKE_LOWDOC_SPLIT: its answer poorly documented
            window_documentation = np.where(keys[start:stop].astype(str) == _LOWDOC[molecule_id],
                                            np.float32(OUTSIDE_CITED), window_documentation)
        scores = scores + np.float32(FPNET_POP) * window_documentation
        seen = np.zeros(stop - start, bool)
        if len(held):
            window = keys[start:stop].astype(object)
            seen = (held[np.minimum(np.searchsorted(held, window), len(held) - 1)] == window) \
                & ~np.isin(window, list((matched or {}).get(molecule_id, ())))
            scores = scores - np.float32(FPNET_SEEN_PENALTY) * seen
        if CANDIDATES is not None:
            _dump_pooled(molecule_id, keys[start:stop], fz, scores, window_documentation, seen, start, stop)
        if FPNET_RANKER is not None or FPNET_LEARNED is not None:
            rows = _pool_rows(keys[start:stop], fz, scores, window_documentation)
            if _OUTSIDE and molecule_id in _OUTSIDE:  # TEST_LIKE_OUTSIDE_SPLIT: its answer is no pool structure
                rows = rows[keys[start:stop][rows].astype(str) != _OUTSIDE[molecule_id]]
            features = _pool_features(keys[start:stop][rows], fz[rows], window_documentation[rows], seen[rows],
                                      (scored or {}).get(molecule_id, []), library_keys or set())
            scores = np.full(stop - start, -np.inf)
            learned, support_weight, fragment_weight = _pool_weights()
            unmatched = max((cosine for _, _, cosine in (scored or {}).get(molecule_id, [])),
                            default=0.0) < POOL_DOC_MATCHED_COSINE
            if POOL_DOC_UNMATCHED_SCALE != 1.0 and learned is not None and unmatched:
                learned = (*learned[:2], learned[2] * POOL_DOC_UNMATCHED_SCALE, *learned[3:])
            scores[rows] = _pool_ranker().predict(features) if FPNET_RANKER is not None \
                else features[:, :len(learned)] @ np.asarray(learned, np.float64)
            if POOL_LOTUS:
                references = _lotus_references()
                hidden = _LOWDOC.get(molecule_id) if _LOWDOC else None  # TEST_LIKE_LOWDOC_SPLIT: its answer poorly
                scores[rows] = scores[rows] + POOL_LOTUS * np.array(  # documented, so no LOTUS references either
                    [0.0 if key == hidden else references.get(key, 0.0) for key in keys[start:stop][rows].astype(str)])
            if support_weight and analogs is not None and molecule_id in analogs:
                support = _analog_support(bits[rows], *analogs[molecule_id][1:])
                if support.std() > 0:
                    scores[rows] = scores[rows] + support_weight * (support - support.mean()) / support.std()
            if fragment_weight and measured and measured.get(molecule_id) and (
                    FPNET_FRAGMENT_UNTIL is None or time.time() - _STARTED <= FPNET_FRAGMENT_UNTIL):
                found = _fragment_scores(measured[molecule_id], [str(smiles[start + row]) for row in rows])
                fragment = np.array([np.nan if score is None else score for score in found], dtype=float)
                fragment = np.where(np.isfinite(fragment), fragment,
                                    np.nanmin(fragment) if np.isfinite(fragment).any() else 0.0)
                if fragment.std() > 0:
                    scores[rows] = scores[rows] + fragment_weight * (fragment - fragment.mean()) / fragment.std()
            if SPEC2MOL_POOL and spec2mol and molecule_id in spec2mol and len(rows) > 1:
                found = _spec2mol_scores(spec2mol[molecule_id], bits[rows])
                if found.std() > 0:
                    scores[rows] = scores[rows] + SPEC2MOL_POOL * (found - found.mean()) / found.std()
        if POOL_ONLY:
            window = keys[start:stop].astype(object)
            listed = held[np.minimum(np.searchsorted(held, window), len(held) - 1)] == window if len(held) \
                else np.zeros(stop - start, bool)
            scores = np.where(listed if POOL_ONLY == "library" else ~listed, scores, -np.inf)
        guessed = {}
        for best in np.argsort(-scores, kind="stable"):
            if not np.isfinite(scores[best]):
                break
            key = str(keys[start + best])
            if key not in guessed:
                guessed[key] = str(smiles[start + best])
                if len(guessed) == TOP_K:
                    break
        guesses[molecule_id] = [(text, key) for key, text in guessed.items()]
    console.log(f"Ranked pool structures by FPNet for {sum(map(bool, guesses.values())):,} of {len(guesses):,} "
                f"molecules")
    _stage(f"Ranked pool structures for {len(guesses):,} molecules")
    return guesses


def _pool_rows(keys: np.ndarray, fz: np.ndarray, scores: np.ndarray, documentation: np.ndarray) -> np.ndarray:
    """A pool window's rows the CANDIDATES dump keeps and FPNET_LEARNED scores: each InChIKey14's best-scored row,
    of the CANDIDATE_DEPTH best by f.z and the 50 best documented, in the order of their keys."""
    order = np.argsort(-scores, kind="stable")
    rows = order[np.unique(keys[order].astype(str), return_index=True)[1]]  # each key's best-scored row
    return rows[np.isin(rows, np.union1d(rows[np.argsort(-fz[rows], kind="stable")[:CANDIDATE_DEPTH]],
                                          rows[np.argsort(-documentation[rows], kind="stable")[:50]]))]


def _pool_features(keys: np.ndarray, fz: np.ndarray, documentation: np.ndarray, seen: np.ndarray,
                   scored: list[tuple[str, str, float]], library_keys: set) -> np.ndarray:
    """The features FPNET_LEARNED weighs, a row per pool structure, as scripts/validation/learn_pool.py learns them: f.z
    standardized over the best 60, the log of its rank by f.z, its documentation, whether the library holds it
    unmatched, and, if it is one of the molecule's `scored` library matches, that match's cosine, whether the
    library holds it, the log of its rank (else 0, 0 and ln 26), whether it is held at a cosine of 0.7 or more, of
    0.9 or more, and as the first library match, the log of its rank by documentation and the log of how many
    structures are scored."""
    best = np.sort(fz)[-60:]
    rank = np.empty(len(fz))
    rank[np.argsort(-fz, kind="stable")] = np.arange(1, len(fz) + 1)
    where = {key: (rank_, cosine) for rank_, (_, key, cosine) in enumerate(scored, 1)}
    cosine, held, library_rank = np.zeros(len(fz)), np.zeros(len(fz)), np.full(len(fz), np.log(26))
    for row, key in enumerate(keys):
        found = where.get(str(key))
        if found is not None:
            cosine[row], held[row], library_rank[row] = found[1], str(key) in library_keys, np.log(found[0])
    cited = np.empty(len(fz))
    cited[np.argsort(-documentation, kind="stable")] = np.arange(1, len(fz) + 1)
    return np.column_stack([(fz - best.mean()) / max(float(best.std()), 1e-6), np.log(rank), documentation, seen,
                            cosine, held, library_rank, held * (cosine >= 0.7), held * (cosine >= 0.9),
                            held * (library_rank == 0), np.log(cited), np.full(len(fz), np.log(len(fz)))])


_RANKER = None  # FPNET_RANKER's LightGBM booster, read once per process


def _pool_ranker():
    """FPNET_RANKER's ranker, read once per process (a LightGBM text model: data, no code)"""
    global _RANKER
    if _RANKER is None:
        import lightgbm
        owner, dataset, name = FPNET_RANKER.split("/")
        _RANKER = lightgbm.Booster(model_file=str(_dataset_dir(owner, dataset) / name))
    return _RANKER


@numba.njit(cache=True)
def _top_bins(indptr, indices, data, keep, out_indptr, out_indices, out_data):
    """Each CSR row's `keep` largest entries, renormalized to unit length, into the out arrays"""
    for row in range(len(indptr) - 1):
        start, stop = indptr[row], indptr[row + 1]
        values = data[start:stop]
        order = np.argsort(-values)[:keep]
        norm = 0.0
        for i in order:
            norm += values[i] * values[i]
        norm = np.sqrt(norm) if norm > 0 else 1.0
        out = out_indptr[row]
        for j, i in enumerate(order):
            out_indices[out + j] = indices[start + i]
            out_data[out + j] = values[i] / norm


def _topped(matrix: sparse.csr_matrix, keep: int) -> sparse.csr_matrix:
    """The matrix's rows cut to their `keep` largest entries, each renormalized to unit length"""
    counts = np.minimum(np.diff(matrix.indptr), keep)
    out_indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    out_indices = np.empty(out_indptr[-1], np.int32)
    out_data = np.empty(out_indptr[-1], np.float32)
    _top_bins(matrix.indptr.astype(np.int64), matrix.indices.astype(np.int32), matrix.data.astype(np.float32), keep,
              out_indptr, out_indices, out_data)
    return sparse.csr_matrix((out_data, out_indices, out_indptr), shape=matrix.shape)


_ANALOG_LIBRARY = None  # ANALOG_LIBRARY's matrix and row facts, read once per process


def _analog_library() -> tuple:
    """ANALOG_LIBRARY's cut spectra as a CSR matrix, row for row with train, and each row's polarity (True if
    positive), molecule mass, InChIKey14 code and pool row (-1 for a structure outside the pool), read once"""
    global _ANALOG_LIBRARY
    if _ANALOG_LIBRARY is None:
        directory = _dataset_dir(*ANALOG_LIBRARY)
        indptr = np.load(directory / "analog_indptr.npy")
        matrix = sparse.csr_matrix((np.load(directory / "analog_data.npy"), np.load(directory / "analog_indices.npy"),
                                    indptr), shape=(len(indptr) - 1, N_BINS))
        matrix.sort_indices()  # each row's bins in order, as modified_cosines reads them
        _ANALOG_LIBRARY = (matrix, *(np.load(directory / f"analog_{name}.npy")
                                     for name in ("positive", "mass", "key", "pool_row")))
    return _ANALOG_LIBRARY


def _spectral_analogs(spectra: pd.DataFrame, queries: sparse.csr_matrix, allowed: np.ndarray
                      ) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Each molecule's analogs: the pool rows of the ANALOG_STRUCTURES library structures whose spectra are most
    similar (_analog_similarities) to its merged query of a polarity, at least ANALOG_COSINE, of that polarity and a
    molecule mass ANALOG_SHIFT off its own, with their similarities and packed pool fingerprints, best first (fewer
    where some are outside the pool). The fingerprints are read in one sorted pass: one by one, on a slow machine's
    dataset mount, they took 287 s for 400 molecules.

    A merged query is the sum of a polarity's spectra's _vectors, cut to its ANALOG_QUERY_PEAKS largest bins.

    Args:
        spectra: The molecules' spectra, with "molecule_id", "adduct", "precursor_mz" and "ionization_mode".
        queries: _vectors of `spectra`, row for row.
        allowed: The train rows analogs may come from: the library's.
    """
    matrix, positive, masses, keys, pool_rows = _analog_library()
    molecule_masses = _masses(spectra)
    mode = (spectra["ionization_mode"].astype(str) == "positive").to_numpy()
    merged, owners = [], []
    for (molecule_id, polarity), rows in pd.Series(np.arange(len(spectra))).groupby(
            [spectra["molecule_id"].to_numpy(), mode], sort=False):
        summed = sparse.csr_matrix(queries[rows.to_numpy()].sum(axis=0))
        norm = float(np.sqrt(summed.multiply(summed).sum()))
        if norm > 0:
            merged.append(summed / norm)
            owners.append((molecule_id, polarity, float(molecule_masses.get(molecule_id, np.nan))))
    allowed = np.sort(np.asarray(allowed, np.int64))
    allowed = allowed[allowed < len(masses)]  # train's rows: an EXTERNAL_LIBRARY spectrum is no analog parent
    allowed = allowed[np.isfinite(masses[allowed])]
    if not merged or not len(allowed):
        return dict.fromkeys(spectra["molecule_id"].unique(), _no_analogs())
    topped = _topped(sparse.vstack(merged).tocsr().astype(np.float32), ANALOG_QUERY_PEAKS)
    topped.sort_indices()
    query = topped.T.tocsr()
    query_mode = np.array([polarity for _, polarity, _ in owners])
    query_mass = np.array([mass for _, _, mass in owners])
    least = ANALOG_PAIR_COSINE if ANALOG_SIMILARITY == "modified" else ANALOG_COSINE
    hits = []
    for start in range(0, len(allowed), ANALOG_ROWS):
        if ANALOG_SEARCH_UNTIL is not None and time.time() - _STARTED > ANALOG_SEARCH_UNTIL:
            _stage(f"Out of time for the analog search: {len(allowed) - start:,} library rows left uncompared")
            break
        rows = allowed[start:start + ANALOG_ROWS]
        product = (matrix[rows] @ query).tocoo()
        kept = product.data >= least
        row, column, cosine = rows[product.row[kept]], product.col[kept], product.data[kept]
        shift = np.abs(masses[row] - query_mass[column])
        kept = (positive[row] == query_mode[column]) & (shift >= ANALOG_SHIFT[0]) & (shift <= ANALOG_SHIFT[1])
        hits.append((column[kept], row[kept], cosine[kept]))
    global _ANALOGS_PLAIN
    _ANALOGS_PLAIN = ANALOG_SIMILARITY == "modified" and ANALOG_MODIFIED_UNTIL is not None \
        and time.time() - _STARTED > ANALOG_MODIFIED_UNTIL
    if not hits:
        return dict.fromkeys(spectra["molecule_id"].unique(), _no_analogs())
    column, row, cosine = (np.concatenate(parts) for parts in zip(*hits))
    if _ANALOGS_PLAIN:
        _stage("Out of time for the modified similarity: analogs by their plain cosine, the pool list by L6's weights")
    else:
        cosine = _analog_similarities(matrix, topped, row, column, cosine, query_mass[column] - masses[row])
    kept = cosine >= ANALOG_COSINE
    column, row, cosine = column[kept], row[kept], cosine[kept]
    fingerprints = _pool()[4]  # only now, so that a prefetch of the pool overlaps the search
    found = dict.fromkeys(spectra["molecule_id"].unique(), _no_analogs())
    frame = pd.DataFrame({"molecule": np.array([owners[i][0] for i in column], dtype=object), "key": keys[row],
                          "pool_row": pool_rows[row], "cosine": cosine})
    best = frame.sort_values("cosine", ascending=False).drop_duplicates(["molecule", "key"]) \
        .groupby("molecule", sort=False).head(ANALOG_STRUCTURES)
    best = best[best["pool_row"] >= 0]
    held = np.unique(best["pool_row"].to_numpy(np.int64))
    packed = np.asarray(fingerprints[held])
    for molecule_id, group in best.groupby("molecule", sort=False):
        rows = group["pool_row"].to_numpy(np.int64)
        found[molecule_id] = (rows, group["cosine"].to_numpy(np.float32), packed[np.searchsorted(held, rows)])
    _stage(f"Found {sum(len(rows) > 0 for rows, _, _ in found.values()):,} molecules' spectral analogs")
    return found


_ANALOGS_PLAIN = False  # whether the last _spectral_analogs fell back to the plain cosine (ANALOG_MODIFIED_UNTIL)


def _no_analogs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """_spectral_analogs' triple of a molecule without analogs: no rows, no similarities, no packed fingerprints"""
    return np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros((0, _pool()[4].shape[1]), np.uint8)


def _pool_weights() -> tuple:
    """FPNET_LEARNED, FPNET_SUPPORT and FPNET_FRAGMENT, or PLAIN_WEIGHTS where the last analog search kept the plain
    cosine for want of time: the weights learned with the support the pool list is given"""
    learned, support, fragment = PLAIN_WEIGHTS if _ANALOGS_PLAIN else (FPNET_LEARNED, FPNET_SUPPORT, FPNET_FRAGMENT)
    if POOL_DOCUMENTATION_SCALE != 1.0 and learned is not None:
        learned = (*learned[:2], learned[2] * POOL_DOCUMENTATION_SCALE, *learned[3:])
    return learned, support, fragment


def _analog_similarities(matrix: sparse.csr_matrix, queries: sparse.csr_matrix, rows: np.ndarray,
                         columns: np.ndarray, plain: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """ANALOG_SIMILARITY of each pair of a library spectrum and a merged query: its plain cosine as given, or its
    modified cosine, the library spectrum's fragments shifted by the query's molecule mass less its own.

    Args:
        matrix: The library's cut spectra, rows of sorted bins at unit length.
        queries: The merged queries, likewise.
        rows: Each pair's row of `matrix`.
        columns: Each pair's row of `queries`.
        plain: Each pair's plain cosine.
        shifts: Each pair's query molecule mass less its library molecule's, in Da.
    """
    if ANALOG_SIMILARITY == "cosine" or not len(rows):
        return np.asarray(plain, np.float32)
    return modified_cosines(matrix, queries, np.asarray(rows, np.int64), np.asarray(columns, np.int64),
                            np.asarray(shifts, np.float64), BIN_WIDTH)


def _analog_support(bits: np.ndarray, cosines: np.ndarray, analogs: np.ndarray) -> np.ndarray:
    """Each structure's analog support: its greatest Tanimoto similarity to one of a molecule's analog structures
    times that analog's cosine cubed, as the public Engine 2's analog propagation scores it; 0 without analogs.

    Args:
        bits: The structures' unpacked pool fingerprints (as many leading bits as FPNet predicts; the packing's
            padding bits are never set).
        cosines: The analogs' cosines.
        analogs: The analogs' packed pool fingerprints, row for row with `cosines`.
    """
    if not len(cosines) or not len(bits):
        return np.zeros(len(bits))
    analog_bits = np.unpackbits(analogs, axis=1)[:, :bits.shape[1]].astype(np.float32)
    shared = bits @ analog_bits.T
    tanimoto = shared / np.maximum(bits.sum(1)[:, None] + analog_bits.sum(1)[None, :] - shared, 1)
    return (tanimoto * np.asarray(cosines, np.float64)[None, :] ** 3).max(axis=1)


_BYTE_BITS = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).astype(np.float32)  # each byte's bits
_TIER = None  # PUBCHEM_DATASET's fingerprint index of its tier: the collection's layout, its parts' first rows and the
# public view's bit order (None if the stored order), read once per process


def _byte_scores(logits: np.ndarray, packed: np.ndarray) -> np.ndarray:
    """Packed fingerprints' bits dotted with logits: each byte position's sum of the logits of a value's bits, looked
    up for every byte and summed, without unpacking them (14,000 tier rows would take 0.6 GB as floats)."""
    padded = np.zeros(packed.shape[1] * 8, np.float32)
    padded[:min(len(logits), len(padded))] = logits[:len(padded)]
    table = padded.reshape(-1, 8) @ _BYTE_BITS.T  # (byte position, byte value)
    return table[np.arange(packed.shape[1]), packed].sum(axis=1, dtype=np.float64)


def _tier_fingerprints(start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
    """The packed FPNet fingerprints of PUBCHEM_DATASET's tier rows start to stop (PUBCHEM_PARTS' first part), and
    whether each is valid, as its INDEX.json lays them out: per part of the tier, a bit mask of each row's nonzero
    bytes, offsets into them and the bytes, each read as one slice of its fingerprints-*.bin.

    Raises:
        ValueError: If the layout is not the one read here (one-byte words).
    """
    global _TIER
    directory = _pubchem_dir()
    if _TIER is None:
        spec = json.loads((directory / "INDEX.json").read_text())["collections"]["pubchem"]
        if spec["unit_bytes"] != 1 or spec["bitorder"] != "big":
            raise ValueError(f"{directory}/INDEX.json lays fingerprints out otherwise than _tier_fingerprints reads")
        view = spec["views"]["public"]["native_positions"]
        positions = np.fromfile(directory / view["file"], dtype=view["dtype"], count=int(np.prod(view["shape"])),
                                offset=int(view["offset"])).astype(np.int64)
        _TIER = (spec, np.array([part["start"] for part in spec["parts"]]),
                 None if np.array_equal(positions, np.arange(len(positions))) else positions)
    spec, starts, positions = _TIER
    width = spec["packed_bytes"]
    packed, valid = np.zeros((stop - start, width), np.uint8), np.zeros(stop - start, bool)
    for part in spec["parts"][np.searchsorted(starts, start, side="right") - 1:np.searchsorted(starts, stop)]:
        first, last = max(start, part["start"]), min(stop, part["start"] + part["rows"])
        if first >= last:
            continue
        rows = slice(first - part["start"], last - part["start"])
        layout = part["arrays"]

        def read(name, count, skip):
            return np.fromfile(directory / layout[name]["file"], dtype=layout[name]["dtype"], count=count,
                               offset=int(layout[name]["offset"]) + skip)

        mask_bytes = layout["word_mask"]["shape"][1]
        mask = read("word_mask", (last - first) * mask_bytes, rows.start * mask_bytes).reshape(last - first, -1)
        offsets = read("word_off", last - first + 1, 4 * rows.start).astype(np.int64)
        present = np.unpackbits(mask, axis=1, count=width, bitorder="little").astype(bool)
        block = np.zeros((last - first, width), np.uint8)
        block[present] = read("words", int(offsets[-1] - offsets[0]), int(offsets[0]))
        packed[first - start:last - start] = block
        valid[first - start:last - start] = read("status", last - first, rows.start) == 0
    if positions is not None:
        packed = np.packbits(np.unpackbits(packed, axis=1, count=spec["bits"])[:, positions], axis=1)
    return packed, valid


def _pubchem_fingerprinted(spectra: pd.DataFrame, logits: dict[str, np.ndarray], library_keys: set | None = None,
                           matched: dict[str, set] | None = None, spec2mol: dict[str, np.ndarray] | None = None,
                           unmatched: set | None = None
                           ) -> dict[str, list[tuple[str, str]]]:
    """Each molecule's TOP_K PubChem tier structures within PUBCHEM_PPM of its mass, ranked by FPNet and documentation.

    A structure scores its f.z (_byte_scores of its stored fingerprint and
    the molecule's FPNet logits) standardized over the window's best 60,
    plus PUBCHEM_FPNET_POP times its documentation as _documented counts it
    (NP bonus, seen penalty); structures RDKit could not read are left out.

    Args:
        spectra: The molecules' spectra, with "molecule_id", "adduct" and "precursor_mz".
        logits: Their _fpnet_logits.
        library_keys: The library's InChIKey14s; none if None.
        matched: Each molecule's library matches that keep their documentation, as _matched gives them.
        spec2mol: Each molecule's _spec2mol_queries, whose _spec2mol_scores SPEC2MOL_TIER weighs; none if None.

    Returns:
        Each molecule's guesses as SMILES and InChIKey14, best first; none at all where the tier is not mounted.
    """
    directory = _pubchem_dir()
    if not (directory / f"{PUBCHEM_PARTS[0][0]}mass.npy").is_file() or not (directory / "INDEX.json").is_file():
        console.log(f"{directory} holds no PubChem tier fingerprints: no list of FPNet-ranked PubChem structures")
        return {}  # the tier is mounted on Kaggle; a local copy of its 69 GB is optional
    if PUBCHEM_FPNET_UNTIL is not None and time.time() - _STARTED > PUBCHEM_FPNET_UNTIL:  # before waiting on a read
        _stage(f"Out of time for the PubChem tier: {spectra['molecule_id'].nunique():,} molecules left without its list")
        return {molecule_id: [] for molecule_id in spectra["molecule_id"].unique()}
    tier = _pubchem_parts(directory)[0]
    held = np.unique(np.array([key.encode() for key in library_keys or ()], dtype="S14"))
    guesses, windows = {}, []
    for molecule_id, mass in _masses(spectra).sort_values().items():  # in the files' order
        guesses[molecule_id] = []
        start = np.searchsorted(tier["mass"], mass * (1 - PUBCHEM_PPM * 1e-6), side="left")
        stop = np.searchsorted(tier["mass"], mass * (1 + PUBCHEM_PPM * 1e-6), side="right")
        if molecule_id in logits and np.isfinite(mass) and stop > start:
            windows.append((molecule_id, int(start), int(stop)))
    def read(window):
        """A window's fingerprints, validity, SMILES offsets, SMILES bytes and InChIKey14s: its reads, in a thread"""
        _, start, stop = window
        offsets = np.asarray(tier["off"][start:stop + 1])
        return (*_tier_fingerprints(start, stop), offsets, np.asarray(tier["smiles"][offsets[0]:offsets[-1]]).tobytes(),
                np.asarray(tier["ik14"][start:stop]))

    with ThreadPoolExecutor(PUBCHEM_FPNET_THREADS) as threads:
        for first in range(0, len(windows), 4 * PUBCHEM_FPNET_THREADS):  # a bounded batch of windows in memory
            if PUBCHEM_FPNET_UNTIL is not None and time.time() - _STARTED > PUBCHEM_FPNET_UNTIL:
                _stage(f"Out of time for the PubChem tier: {len(windows) - first:,} molecules left without its list")
                break
            if first == 0:
                _tier_fingerprints(0, 0)  # the index, read once before the threads
            batch = windows[first:first + 4 * PUBCHEM_FPNET_THREADS]
            for (molecule_id, start, stop), read_window in zip(batch, threads.map(read, batch)):
                guesses[molecule_id] = _tier_guesses(molecule_id, start, stop, *read_window, tier, logits, held,
                                                     matched, (spec2mol or {}).get(molecule_id),
                                                     0.0 if molecule_id in (unmatched or ()) else None,
                                                     UNMATCHED_TIER_OUTSIDE and molecule_id in (unmatched or ())
                                                     or MATCHED_TIER_OUTSIDE and molecule_id not in (unmatched or ()))
    _stage(f"Ranked PubChem structures by FPNet for {len(guesses):,} molecules")
    return guesses


def _tier_guesses(molecule_id: str, start: int, stop: int, packed: np.ndarray, valid: np.ndarray,
                  offsets: np.ndarray, text: bytes, keys: np.ndarray, tier: dict, logits: dict, held: np.ndarray,
                  matched: dict | None, query: np.ndarray | None = None, pop: float | None = None,
                  outside: bool = False) -> list[tuple[str, str]]:
    """_pubchem_fingerprinted's guesses for one molecule, from its tier window start to stop as read; with its SPEC2MOL
    `query` and SPEC2MOL_TIER, its SPEC2MOL_TIER_ROWS best structures are rescored and the rest left out; `outside`
    leaves out the pool's structures (UNMATCHED_TIER_OUTSIDE)"""
    if not valid.any():
        return []
    fz = _byte_scores(logits[molecule_id], packed)
    cited = tier["lsid"][start:stop].astype(np.float32) + tier["lpmid"][start:stop].astype(np.float32)
    natural = tier["np"][start:stop] > 0
    if _OUTSIDE and molecule_id in _OUTSIDE:  # TEST_LIKE_OUTSIDE_SPLIT: its answer poorly documented, no NP
        answer = keys == _OUTSIDE[molecule_id].encode()
        cited[answer], natural[answer] = OUTSIDE_CITED, False
    if _LOWDOC and molecule_id in _LOWDOC:  # TEST_LIKE_LOWDOC_SPLIT: its answer poorly documented
        cited[keys == _LOWDOC[molecule_id].encode()] = OUTSIDE_CITED
    seen = np.zeros(len(keys), bool)
    if PUBCHEM_SEEN_PENALTY and len(held):
        kept = np.array([key.encode() for key in (matched or {}).get(molecule_id, ())], dtype="S14")
        seen = (held[np.minimum(np.searchsorted(held, keys), len(held) - 1)] == keys) & ~np.isin(keys, kept)
    documentation = cited + np.float32(PUBCHEM_NP_BONUS) * natural - np.float32(PUBCHEM_SEEN_PENALTY) * seen
    best = np.sort(fz[valid])[-60:]
    pop = PUBCHEM_FPNET_POP if pop is None else pop
    scores = np.where(valid, (fz - best.mean()) / max(float(best.std()), 1e-6) + pop * documentation, -np.inf)
    if outside:
        pooled = _pool_keys()
        in_pool = pooled[np.minimum(np.searchsorted(pooled, keys), len(pooled) - 1)] == keys
        if _OUTSIDE and molecule_id in _OUTSIDE:  # TEST_LIKE_OUTSIDE_SPLIT: its answer is no pool structure
            in_pool &= keys != _OUTSIDE[molecule_id].encode()
        scores = np.where(in_pool, -np.inf, scores)
        kept = np.isfinite(scores)
        if TIER_NP_PRIOR and kept.sum() > 1:
            prior = _byte_scores(_np_prior(), packed)
            spread = float(prior[kept].std())
            if spread > 0:
                scores = np.where(kept, scores + TIER_NP_PRIOR * (prior - prior[kept].mean()) / spread, scores)
    if SPEC2MOL_TIER and query is not None:
        top = np.argsort(-scores, kind="stable")[:SPEC2MOL_TIER_ROWS]
        top = top[np.isfinite(scores[top])]
        if len(top) > 1:
            bits = np.unpackbits(packed[top], axis=1)[:, :SPEC2MOL_BITS].astype(np.float32)
            found = _spec2mol_scores(query, bits)
            rescored = np.full(len(scores), -np.inf)
            rescored[top] = scores[top] + (SPEC2MOL_TIER * (found - found.mean()) / found.std() if found.std() > 0
                                           else 0.0)
            scores = rescored
    order = np.argsort(-scores, kind="stable")
    rows = order[np.sort(np.unique(keys[order], return_index=True)[1])]  # each key's best row, best first
    rows = rows[np.isfinite(scores[rows])]
    if CANDIDATES is not None:
        CANDIDATES.extend({"split": _CANDIDATE_SPLIT, "molecule_id": molecule_id, "source": "pubchem_fp",
                           "key": keys[row].decode(), "fz": float(fz[row]), "cited": float(cited[row]),
                           "natural": bool(natural[row]), "seen": bool(seen[row])} for row in rows[:CANDIDATE_DEPTH])
    if ENGINE_V4B_TIER:
        _TIER_DEEP[str(molecule_id)] = [(text[offsets[row] - offsets[0]:offsets[row + 1] - offsets[0]].decode(),
                                         keys[row].decode()) for row in rows[:ENGINE_V4B_TIER]]
    return [(text[offsets[row] - offsets[0]:offsets[row + 1] - offsets[0]].decode(), keys[row].decode())
            for row in rows[:TOP_K]]


_POOL_NATURAL = None  # PUBCHEM_DATASET's pool_np flags, read once per process for the CANDIDATES dump


def _dump_pooled(molecule_id: str, keys: np.ndarray, fz: np.ndarray, scores: np.ndarray, documentation: np.ndarray,
                 seen: np.ndarray, start: int, stop: int) -> None:
    """Adds a molecule's pool window to CANDIDATES: per InChIKey14 its best-scored row's f.z, documentation,
    natural-product flag and whether the library holds it unmatched, of the CANDIDATE_DEPTH best by f.z and the 50
    best documented."""
    global _POOL_NATURAL
    if _POOL_NATURAL is None:
        _POOL_NATURAL = np.load(_pubchem_dir() / "pool_np.npy") > 0
    rows = _pool_rows(keys, fz, scores, documentation)
    CANDIDATES.extend({"split": _CANDIDATE_SPLIT, "molecule_id": molecule_id, "source": "pool", "key": str(keys[row]),
                       "fz": float(fz[row]), "documentation": float(documentation[row]),
                       "natural": bool(_POOL_NATURAL[start + row]), "seen": bool(seen[row])} for row in rows)


RERANK_COLUMNS = ("weight", "fragment", "chain", "spectral_missing", "spectral_ll", "score", "rounded", "margin")  # the
# float terms _rerank_record keeps, dumped by those names; "sim<n>", "missing<n>" and "ll<n>" are per SIMULATORS model
VETO_COLUMNS = ("isomer_veto", "adduct_veto", "spectral_veto")  # and the vetoes it keeps, each rule's own


def _dump_windows(windows: dict[str, list[tuple[str, str, float]]], records: dict[str, dict],
                  stages: dict[str, dict[str, list[tuple[str, str]]]], bands: dict, placements: dict[str, dict]) -> None:
    """Adds to CANDIDATES what scripts/validation/replay_final.py replays each molecule's final guesses from: a "window" row per
    member of its fused window, a "placed" row per guess _documented_placed puts around it, and a "molecule" row.

    A window row holds the member's place in the window (from 1), SMILES, key, formula and fused score, the re-rank's
    record of it (_rerank_record: "weight", "fragment", "sim<n>", "chain", the vetoes, "score", "rounded", "margin",
    "position"), its place after each later step ("reranked", "yielded", "kept", "banded"; NaN where the step left it
    out), and its exact mass and ppm error from the molecule's band mass (NaN where RDKit cannot read it or the
    molecule has no band) with whether MASS_BAND moves it ("out_of_band"). A placed row is an external lead
    ("part" "external") or one of the molecule's own guesses ("part" "library", with the key _documented_placed tells
    it apart by, None where RDKit cannot read it, and whether its library match is "confident"), each with its "rank" in
    its part. The molecule row holds its place among the split's molecules ("order", which NEIGHBOUR_YIELDS breaks ties
    by), its window's size ("members"), its band ("band_mass", "band_low", "band_high"; NaN without one), "gate"
    (whether any library match of it is confident), how many of its members the re-rank recorded ("recorded") and how
    many have side readings ("readings").

    Args:
        windows: Each molecule's fused window, as _fused_scored gives it.
        records: Each molecule's _fragment_reranked record.
        stages: Each step's lists by molecule: "reranked", "yielded", "kept" and "banded".
        bands: _mass_bands of the molecules, empty when MASS_BAND does not run.
        placements: Each molecule's _documented_placed record.
    """
    def number(value) -> float:
        return np.nan if value is None else float(value)

    models = range(len(SIMULATORS))
    for order, (molecule_id, window) in enumerate(windows.items()):
        record = records.get(molecule_id) or {}
        places = {name: {key: place for place, (_, key) in enumerate(found.get(molecule_id, []), 1)}
                  for name, found in stages.items()}
        mass, (low, high) = bands.get(molecule_id, (np.nan, (np.nan, np.nan)))
        floats = [*RERANK_COLUMNS, *(f"{name}{model}" for model in models for name in ("sim", "missing", "ll"))]
        for index, (smiles, key, score) in enumerate(window):
            exact = _exact_mass(smiles)
            error = None if exact is None or molecule_id not in bands else (exact - mass) / mass * 1e6
            CANDIDATES.append({
                "split": _CANDIDATE_SPLIT, "molecule_id": molecule_id, "source": "window", "place": index + 1,
                "smiles": smiles, "key": key, "formula": _formula(smiles), "fused": float(score),
                **{name: float(record[name][index]) if name in record else np.nan for name in floats},
                **{name: bool(record[name][index]) if name in record else False for name in VETO_COLUMNS},
                "position": int(record["position"][index]) if "position" in record else index + 1,
                **{name: places[name].get(key, np.nan) for name in ("reranked", "yielded", "kept", "banded")},
                "exact_mass": number(exact), "band_error": number(error),
                "out_of_band": error is not None and not low <= error <= high})
        placement = placements.get(molecule_id) or {}
        CANDIDATES.extend({"split": _CANDIDATE_SPLIT, "molecule_id": molecule_id, "source": "placed", "part": "external",
                           "rank": rank, "smiles": smiles, "key": key}
                          for rank, (smiles, key) in enumerate(placement.get("external", []), 1))
        CANDIDATES.extend({"split": _CANDIDATE_SPLIT, "molecule_id": molecule_id, "source": "placed", "part": "library",
                           "rank": rank, "smiles": smiles, "key": key, "confident": bool(confident)}
                          for rank, (smiles, key, confident) in enumerate(placement.get("guesses", []), 1))
        readings = sum(any(np.isfinite(record.get(f"{name}{model}", [np.nan] * len(window))[index])
                           for model in models for name in ("missing", "ll")) for index in range(len(window)))
        CANDIDATES.append({"split": _CANDIDATE_SPLIT, "molecule_id": molecule_id, "source": "molecule", "order": order,
                           "members": len(window), "band_mass": float(mass), "band_low": float(low),
                           "band_high": float(high), "gate": bool(placement.get("gate", False)),
                           "recorded": len(record.get("position", [])), "readings": int(readings)})


def _dump_settings() -> str:
    """What scripts/validation/replay_final.py replays a split by, as JSON: the constants of the steps after the windows, as the
    split runs them (a registered set may set some for its own splits), and each SIMULATORS model's weight"""
    names = ("TOP_K", "FRAGMENT_WINDOW", "FRAGMENT_RERANK", "CHAIN_RERANK", "SPECTRAL_LL_RERANK", "SPECTRAL_VETO",
             "SPECTRAL_VETO_LIMIT", "ISOMER_VETOES", "ISOMER_VETO_ADDUCTS", "NEIGHBOUR_YIELDS", "METRIC_DISTINCT",
             "MASS_BAND", "PUBCHEM", "FPNET", "PUBCHEM_PLACEMENT", "PUBCHEM_BELOW", "POOL_ONLY", "ISOMER_RANKER",
             "EXTERNAL_FIRST", "EXTERNAL_OVER_TRAIN", "VALIDATION_SIMULATORS", "SIMULATOR_CACHED_ONLY", "SIMULATOR_SCALE")
    return json.dumps({**{name: globals()[name] for name in names},
                       "SIMULATOR_WEIGHTS": [model[3] * SIMULATOR_SCALE for model in SIMULATORS]})


def _metric_values(name: str, smiles: list[str]) -> dict:
    """metric.py's `name`, one of METRIC_MEMOS, of each SMILES (in a process of _metric_memos_filled's)"""
    from casmi26 import metric  # local only, as in _memoized_score

    metric.install_dependencies()
    function = getattr(metric, name)
    return {text: function(text) for text in smiles}


def _metric_memos_filled(memos: dict[str, dict], smiles: set[str]) -> None:
    """Adds to `memos` each METRIC_MEMOS function's result for every SMILES it lacks: here for a few, else on N_JOBS
    spawned processes, as _score does (the metric canonicalizes ~50 SMILES/s)"""
    for name in METRIC_MEMOS:
        missing = sorted(text for text in smiles if text not in memos[name])
        if len(missing) < 200 or N_JOBS < 2:
            memos[name].update(_metric_values(name, missing) if missing else {})
            continue
        with ProcessPoolExecutor(N_JOBS, mp_context=multiprocessing.get_context("spawn")) as pool:
            for found in pool.map(_metric_values, repeat(name), [missing[start::N_JOBS] for start in range(N_JOBS)]):
                memos[name].update(found)


def _dump_final(start: int, guesses: dict[str, list[str]], answers: dict[str, str], answer_keys: dict[str, str],
                memos: dict[str, dict]) -> None:
    """Adds each molecule's final guesses to CANDIDATES ("final" rows, by "rank"), and to every row of the split (those
    from `start` on) of a window member, a placed guess or a final guess the metric's reading of it: its
    tautomer-canonical InChIKey14 ("metric_key") and whether metric.score reads it as the molecule's answer
    ("correct": the same heavy atoms and the same metric key, the guess stripped as the metric strips it); and to each
    molecule's row its answer ("answer_smiles", "answer_key", "answer_metric_key") and whether the metric reads its
    final guesses as they are joined ("parsed": none holds a semicolon or is blank)."""
    CANDIDATES.extend({"split": _CANDIDATE_SPLIT, "molecule_id": molecule_id, "source": "final", "rank": rank,
                       "smiles": smiles} for molecule_id, found in guesses.items() for rank, smiles in enumerate(found, 1))
    read = [row for row in CANDIDATES[start:] if row["source"] in ("window", "placed", "final")]
    accepted = {molecule_id: [text for text in answer.split(",") if text]  # as metric.score reads a solution
                for molecule_id, answer in answers.items()}
    _metric_memos_filled(memos, {row["smiles"].strip() for row in read} | {text for found in accepted.values()
                                                                          for text in found})
    canonical, heavy = memos["canonicalize_smiles_to_ik14"], memos["heavy_atom_composition"]
    acceptable = {molecule_id: ({canonical[text] for text in found if canonical[text]},
                                {heavy[text] for text in found if heavy[text]})
                  for molecule_id, found in accepted.items()}
    for row in read:
        text = row["smiles"].strip()
        keys, compositions = acceptable.get(row["molecule_id"], (set(), set()))
        row["metric_key"] = canonical[text]
        row["correct"] = heavy[text] in compositions and canonical[text] in keys
    for row in CANDIDATES[start:]:
        if row["source"] == "molecule" and row["molecule_id"] in answers:
            molecule_id = row["molecule_id"]
            row.update(answer_smiles=answers[molecule_id], answer_key=answer_keys.get(molecule_id),
                       answer_metric_key=canonical[accepted[molecule_id][0]] if accepted[molecule_id] else None,
                       parsed=all(";" not in smiles and smiles.strip() for smiles in guesses.get(molecule_id, [])))


def _dump_documented(molecule_id: str, keys: np.ndarray, documentation: np.ndarray, cited: np.ndarray,
                     natural: np.ndarray, seen: np.ndarray) -> None:
    """Adds a molecule's CANDIDATE_DEPTH best-documented PubChem structures to CANDIDATES, one per InChIKey14 (its
    best-documented row), with their documentation, its parts and their rank by it."""
    order = np.argsort(-documentation, kind="stable")
    first = np.sort(np.unique(keys[order], return_index=True)[1])[:CANDIDATE_DEPTH]
    CANDIDATES.extend({"split": _CANDIDATE_SPLIT, "molecule_id": molecule_id, "source": "pubchem",
                       "key": keys[row].decode(), "documentation": float(documentation[row]),
                       "cited": float(cited[row]), "natural": bool(natural[row]), "seen": bool(seen[row]), "rank": rank}
                      for rank, row in enumerate(order[first], 1))


def _fused(documented: list[tuple[str, str]], fingerprinted: list[tuple[str, str]],
           pubchem: list[tuple[str, str]] | None = None) -> list[tuple[str, str]]:
    """A molecule's PubChem and FPNet guesses, as SMILES and InChIKey14, fused into its TOP_K best by reciprocal rank.

    A guess scores 1 / (FPNET_OFFSET + its rank among the PubChem guesses)
    + FPNET_WEIGHT / (FPNET_OFFSET + its rank among FPNet's) and, given
    them, + PUBCHEM_FPNET_WEIGHT / (FPNET_OFFSET + its rank among FPNet's
    PubChem guesses), ranks from 1, a list it is not in adding nothing; ties
    keep the PubChem order, then FPNet's.
    """
    return [(text, key) for text, key, _ in _fused_scored(documented, fingerprinted, pubchem)]


def _fused_scored(documented: list[tuple[str, str]], fingerprinted: list[tuple[str, str]],
                  pubchem: list[tuple[str, str]] | None = None, depth: int = TOP_K,
                  documented_weight: float | None = None, tier_weight: float | None = None,
                  engine: list[tuple[str, str]] | None = None,
                  engine_weight: float | None = None) -> list[tuple[str, str, float]]:
    """_fused's guesses with their fused scores, the best `depth`; ENGINE_V4B's `engine` list a fourth, at
    `engine_weight` (ENGINE_V4B_WEIGHT when None)"""
    scores, smiles = {}, {}
    documented_weight = DOCUMENTED_WEIGHT if documented_weight is None else documented_weight
    tier_weight = PUBCHEM_FPNET_WEIGHT if tier_weight is None else tier_weight
    for weight, guesses in ((documented_weight, documented), (FPNET_WEIGHT, fingerprinted),
                            (tier_weight, pubchem or []), ((ENGINE_V4B_WEIGHT if engine_weight is None else engine_weight) if engine else 0.0,
                             engine or [])):
        if POOL_ONLY and not weight:  # a composition probe's list holds its one kind of structure, nothing to fill it
            continue
        for rank, (text, key) in enumerate(guesses, 1):
            scores[key] = scores.get(key, 0.0) + weight / (FPNET_OFFSET + rank)
            smiles.setdefault(key, text)
    return [(smiles[key], key, scores[key]) for key in sorted(scores, key=lambda key: -scores[key])][:depth]


def _query_peaks(path: Path, rows: np.ndarray, columns: list[str] | None = None) -> pd.DataFrame:
    """`columns` (FPNET_COLUMNS by default) of the given rows (ascending) of the parquet file at `path`, indexed by
    row, read a row group at a time."""
    file = pq.ParquetFile(path)
    tables, start = [], 0
    for group in range(file.num_row_groups):
        stop = start + file.metadata.row_group(group).num_rows
        wanted = rows[np.searchsorted(rows, start):np.searchsorted(rows, stop)] - start
        if len(wanted):
            tables.append(file.read_row_group(group, columns=columns or FPNET_COLUMNS).take(wanted))
        start = stop
    frame = pa.concat_tables(tables).to_pandas()
    frame.index = rows
    return frame


# ---- Fragments ----

@numba.njit(cache=True, nogil=True)
def _piece_root(parent, atom):
    """The atom naming `atom`'s piece in the union-find forest `parent`, halving the path to it on the way."""
    while parent[atom] != atom:
        parent[atom] = parent[parent[atom]]
        atom = parent[atom]
    return atom


@numba.njit(cache=True, nogil=True)
def _join_pieces(atom_masses, begins, ends, kept, parent, sums):
    """Joins the atoms of the `kept` bonds into pieces, by union-find.

    Afterwards `parent` is the forest of the pieces, and sums[root] the mass
    of the piece `root` names.
    """
    for atom in range(len(atom_masses)):
        parent[atom], sums[atom] = atom, 0.0
    for bond in range(len(begins)):
        if kept[bond]:
            begin, end = _piece_root(parent, begins[bond]), _piece_root(parent, ends[bond])
            if begin != end:
                parent[begin] = end
    for atom in range(len(atom_masses)):
        sums[_piece_root(parent, atom)] += atom_masses[atom]


@numba.njit(cache=True, nogil=True)
def _record_pieces(parent, sums, atoms, masses, cuts, count):
    """Records each distinct piece holding one of the `atoms` of the bonds just cut, from masses[count] on.

    Returns:
        The count of pieces recorded, these included.
    """
    for index in range(len(atoms)):
        root = _piece_root(parent, atoms[index])
        new = True
        for earlier in range(index):
            new = new and _piece_root(parent, atoms[earlier]) != root
        if new:
            masses[count], cuts[count] = sums[root], len(atoms) // 2
            count += 1
    return count


@numba.njit(cache=True, nogil=True)
def _cut_masses(atom_masses, begins, ends, pairs):
    """Masses of the pieces a molecule falls into with no bond, any one bond or, with `pairs`, any two bonds cut.

    Each cut joins the atoms of the bonds it keeps into pieces afresh. Only
    the pieces holding an atom of a cut bond are new; the others are parts
    of the uncut molecule. A pair is skipped when it can make no piece that
    a single cut does not: a bridge (a bond whose cut splits its part) cut
    with a ring bond leaves the bridge's two pieces, and ring bonds of two
    ring systems (atoms joined by ring bonds) leave every part whole.

    Args:
        atom_masses: Mass of each atom of the molecule's graph, with its hydrogens.
        begins: First atom of each bond.
        ends: Second atom of each bond.
        pairs: Whether pairs of bonds are cut too, not single ones only.

    Returns:
        The pieces' masses, repeats included, and how many bonds were cut to
        make each (int8): the whole molecule and its disconnected parts with
        none cut, then each cut's new pieces.
    """
    n_atoms, n_bonds = len(atom_masses), len(begins)
    # Room for the whole molecule, its parts, 2 new pieces per bond cut and 4 per pair of bonds cut.
    masses = np.empty(1 + n_atoms + 2 * n_bonds + (2 * n_bonds * (n_bonds - 1) if pairs else 0))
    cuts = np.empty(len(masses), dtype=np.int8)
    parent = np.empty(n_atoms, dtype=np.int64)
    sums = np.empty(n_atoms)
    kept = np.ones(n_bonds, dtype=np.bool_)
    bridges = np.zeros(n_bonds, dtype=np.bool_)
    bond_atoms, pair_atoms = np.empty(2, dtype=np.int64), np.empty(4, dtype=np.int64)
    masses[0], cuts[0] = 0.0, 0
    for atom in range(n_atoms):
        masses[0] += atom_masses[atom]
    count = np.int64(1)  # int64 from the start: a literal 1 would compile _record_pieces a second time
    _join_pieces(atom_masses, begins, ends, kept, parent, sums)
    for atom in range(n_atoms):
        if parent[atom] == atom:
            masses[count], cuts[count] = sums[atom], 0
            count += 1
    for bond in range(n_bonds):
        kept[bond] = False
        _join_pieces(atom_masses, begins, ends, kept, parent, sums)
        kept[bond] = True
        bond_atoms[0], bond_atoms[1] = begins[bond], ends[bond]
        bridges[bond] = _piece_root(parent, begins[bond]) != _piece_root(parent, ends[bond])
        count = _record_pieces(parent, sums, bond_atoms, masses, cuts, count)
    if not pairs:
        return masses[:count], cuts[:count]
    _join_pieces(atom_masses, begins, ends, ~bridges, parent, sums)
    systems = np.empty(n_atoms, dtype=np.int64)  # the ring system of each atom, by its root atom
    for atom in range(n_atoms):
        systems[atom] = _piece_root(parent, atom)
    for first in range(n_bonds):
        for second in range(first + 1, n_bonds):
            if bridges[first] != bridges[second]:
                continue
            if not bridges[first] and systems[begins[first]] != systems[begins[second]]:
                continue
            kept[first] = kept[second] = False
            _join_pieces(atom_masses, begins, ends, kept, parent, sums)
            kept[first] = kept[second] = True
            pair_atoms[0], pair_atoms[1], pair_atoms[2], pair_atoms[3] = (
                begins[first], ends[first], begins[second], ends[second])
            count = _record_pieces(parent, sums, pair_atoms, masses, cuts, count)
    return masses[:count], cuts[:count]


@lru_cache(maxsize=200_000)
def _fragment_masses(smiles: str) -> tuple[np.ndarray, np.ndarray] | None:
    """The distinct masses of a SMILES' fragments, ascending, and the fewest bonds cut to make each (int8).

    Fragments are the pieces its heavy atoms, each weighed with its
    hydrogens (FRAGMENT_ELEMENT_MASSES, isotope labels ignored), fall into
    with no bond cut, the whole molecule, with one bond cut, and with two
    when it has at most FRAGMENT_PAIR_BONDS bonds between heavy atoms.
    Masses are rounded to FRAGMENT_DECIMALS decimals, equal ones merging.
    Both arrays are read-only, every caller sharing the cached ones.

    Returns:
        The masses and cuts; None if RDKit cannot read the SMILES.
    """
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    # Atoms and bonds by index: twice as fast as iterating GetAtoms() and GetBonds().
    atoms = [molecule.GetAtomWithIdx(index) for index in range(molecule.GetNumAtoms())]
    bonds = [molecule.GetBondWithIdx(index) for index in range(molecule.GetNumBonds())]
    numbers = np.array([atom.GetAtomicNum() for atom in atoms], dtype=np.int64)
    hydrogens = np.array([atom.GetTotalNumHs(includeNeighbors=True) for atom in atoms], dtype=np.int64)
    bonds = np.array([(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in bonds], dtype=np.int64).reshape(-1, 2)
    heavy = numbers != 1  # hydrogen atoms the SMILES keeps, like [2H], count on their heavy neighbors instead
    bonds = (np.cumsum(heavy) - 1)[bonds[heavy[bonds].all(axis=1)]]  # in heavy atoms' indices
    atom_masses = FRAGMENT_ELEMENT_MASSES[numbers[heavy]] + FRAGMENT_ATOM_MASSES["H"] * hydrogens[heavy]
    begins, ends = np.ascontiguousarray(bonds.T)
    masses, cuts = _cut_masses(atom_masses, begins, ends, len(bonds) <= FRAGMENT_PAIR_BONDS)
    keys = np.rint(masses * 10.0 ** FRAGMENT_DECIMALS).astype(np.int64)
    order = np.lexsort((cuts, keys))  # by mass, the fewest cuts first
    keys, cuts = keys[order], cuts[order]
    first = np.ones(len(keys), dtype=bool)
    first[1:] = keys[1:] != keys[:-1]
    masses, cuts = keys[first] / 10.0 ** FRAGMENT_DECIMALS, cuts[first]
    masses.flags.writeable = cuts.flags.writeable = False
    return masses, cuts


def _fragment_carriers(adduct: str, mode: str) -> tuple[float, ...]:
    """Masses a fragment ion of a spectrum of precursor `adduct` may add to its fragment's, carrying its charge.

    They are the adduct's FRAGMENT_CARRIERS; for another adduct, a proton
    gained or lost as its charge is positive or negative; for one that shows
    no charge (not a string ending in "+" or "-", like a missing NaN), as
    the ionization `mode` is "positive" or "negative", and both if neither.
    """
    adduct = adduct.strip() if isinstance(adduct, str) else ""
    if adduct in FRAGMENT_CARRIERS:
        return FRAGMENT_CARRIERS[adduct]
    sign = adduct[-1:] if adduct[-1:] in ("+", "-") else {"positive": "+", "negative": "-"}.get(mode, "")
    if sign == "+":
        return (FRAGMENT_PROTON_MASS,)
    if sign == "-":
        return (-FRAGMENT_PROTON_MASS,)
    return FRAGMENT_PROTON_MASS, -FRAGMENT_PROTON_MASS


def _fragment_scores(spectra: list[tuple[np.ndarray, np.ndarray, str, str]],
                     candidates: list[str]) -> list[float | None]:
    """How much of a molecule's spectra each candidate SMILES' fragments explain, from 0 to 1: MetFrag-lite.

    A peak is explained when its m/z, less a carrier its spectrum's adduct
    allows (_fragment_carriers) and FRAGMENT_H_SHIFTS hydrogens, is within
    FRAGMENT_TOLERANCE of one of the candidate's _fragment_masses, and earns
    the FRAGMENT_CREDITS of the fewest bonds cut to explain it, else nothing.
    A spectrum scores its peaks' credits weighted by their intensities, as
    given, over its peaks of positive, finite intensity; a candidate scores
    the mean of its molecule's spectra that have such peaks.

    Args:
        spectra: The molecule's spectra, as m/z and intensity arrays, precursor
            adduct and ionization mode ("positive" or "negative").
        candidates: SMILES of the structures to score.

    Returns:
        Each candidate's score; None if RDKit cannot read it, 0.0 if no
        spectrum has a peak.
    """
    shifts = FRAGMENT_ATOM_MASSES["H"] * np.array(FRAGMENT_H_SHIFTS)
    targets, weights, peak_starts, spectrum_starts, totals = [], [], [], [], []
    n_targets = n_peaks = 0
    for mzs, intensities, adduct, mode in spectra:
        intensities = np.asarray(intensities, dtype=np.float64)
        kept = np.isfinite(intensities) & (intensities > 0)
        if not kept.any():
            continue
        offsets = np.add.outer(_fragment_carriers(adduct, mode), shifts).ravel()  # every carrier with every shift
        targets.append((np.asarray(mzs, dtype=np.float64)[kept, None] - offsets).ravel())  # each peak's in a run
        weights.append(intensities[kept])
        peak_starts.append(n_targets + len(offsets) * np.arange(kept.sum()))
        spectrum_starts.append(n_peaks)
        totals.append(intensities[kept].sum())
        n_targets += len(targets[-1])
        n_peaks += int(kept.sum())
    if not targets:
        return [None if _fragment_masses(smiles) is None else 0.0 for smiles in candidates]
    targets = np.concatenate(targets)
    lows, highs = targets - FRAGMENT_TOLERANCE, targets + FRAGMENT_TOLERANCE
    weights, peak_starts, totals = np.concatenate(weights), np.concatenate(peak_starts), np.array(totals)
    scores = []
    for smiles in candidates:
        fragments = _fragment_masses(smiles)
        if fragments is None:
            scores.append(None)
            continue
        masses, cuts = fragments
        first, last = np.searchsorted(masses, lows, side="left"), np.searchsorted(masses, highs, side="right")
        credits = np.zeros(len(targets))
        for fewest in reversed(range(len(FRAGMENT_CREDITS))):  # ending with the fewest cuts that explain a target
            made = np.concatenate(([0], np.cumsum(cuts <= fewest)))  # fragments of at most `fewest` cuts below each
            credits = np.where(made[last] > made[first], FRAGMENT_CREDITS[fewest], credits)
        peak_credits = np.maximum.reduceat(credits, peak_starts)
        scores.append(float(np.mean(np.add.reduceat(weights * peak_credits, spectrum_starts) / totals)))
    return scores


_VETO_PATTERNS: dict = {}  # ISOMER_VETOES' SMARTS, compiled once per process


def _veto_pattern(name: str):
    """ISOMER_VETOES' SMARTS by name: an aryl methoxy, and a flavonol's core with C3's oxygen as its 10th atom"""
    if not _VETO_PATTERNS:
        _VETO_PATTERNS["aryl_methoxy"] = Chem.MolFromSmarts("[c][OX2][CH3]")
        _VETO_PATTERNS["flavonol_3o"] = Chem.MolFromSmarts(
            "[#8;R]1~[#6;R](-[#6;R]2~[#6;R]~[#6;R]~[#6;R]~[#6;R]~[#6;R]~2)=,:[#6;R](-[OX2])~[#6;R](=O)~[#6;R]2~[#6;R]~"
            "[#6;R]~[#6;R]~[#6;R]~[#6;R]~2~1")
    return _VETO_PATTERNS[name]


def _sugar_units(molecule) -> list[dict]:
    """A structure's sugar units (scripts/studies/isomer_taxonomy.py's sugar_units): rings of 5 or 6 atoms, one an oxygen and
    the rest sp3 carbons, an oxygen on at least 3 (pyranose) or 2 (furanose) ring carbons; each as its atoms (the ring,
    the oxygens on its non-anomeric carbons, its C5 group, and its anomeric oxygen where that links two sugars) and how
    its anomeric carbon is attached: "O" to the aglycone, "link" to another sugar, "acyl", "C", "N" or "free"."""
    units = []
    for ring in molecule.GetRingInfo().AtomRings():
        if len(ring) not in (5, 6):
            continue
        atoms = [molecule.GetAtomWithIdx(i) for i in ring]
        oxygens = [a for a in atoms if a.GetAtomicNum() == 8]
        carbons = [a for a in atoms if a.GetAtomicNum() == 6]
        if len(oxygens) != 1 or len(carbons) != len(ring) - 1 or \
                any(a.GetHybridization() != Chem.HybridizationType.SP3 for a in carbons):
            continue
        ring_set = set(ring)
        exo = lambda atom: [n for n in atom.GetNeighbors() if n.GetIdx() not in ring_set]
        exo_oxygen = {a.GetIdx(): [n for n in exo(a) if n.GetAtomicNum() == 8] for a in carbons}
        if sum(1 for found in exo_oxygen.values() if found) < (3 if len(ring) == 6 else 2):
            continue
        flank = [n for n in oxygens[0].GetNeighbors() if n.GetIdx() in ring_set]
        if len(flank) != 2:
            continue
        anomeric, c5 = sorted(flank, key=lambda atom: 2 if any(n.GetAtomicNum() in (7, 8) for n in exo(atom))
                              else 1 if any(n.GetIsAromatic() for n in exo(atom)) else 0, reverse=True)
        members = set(ring)
        for carbon in carbons:
            if carbon.GetIdx() != anomeric.GetIdx():
                members.update(o.GetIdx() for o in exo_oxygen[carbon.GetIdx()])
        if len(ring) == 6:
            for n in exo(c5):
                if n.GetAtomicNum() != 6:
                    continue
                if n.GetTotalNumHs() == 3 or any(b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(n).GetAtomicNum() == 8
                                                 for b in n.GetBonds()) or \
                        (n.GetTotalNumHs() == 2 and any(o.GetAtomicNum() == 8 for o in n.GetNeighbors())):
                    members.add(n.GetIdx())
                    members.update(o.GetIdx() for o in n.GetNeighbors() if o.GetAtomicNum() == 8 and
                                   n.GetTotalNumHs() != 3)
        attachment, anomeric_oxygen = "free", None
        for n in exo(anomeric):
            if n.GetAtomicNum() == 8:
                anomeric_oxygen = n
                others = [m for m in n.GetNeighbors() if m.GetIdx() != anomeric.GetIdx()]
                acyl = others and others[0].GetAtomicNum() == 6 and any(
                    b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(others[0]).GetAtomicNum() == 8
                    for b in others[0].GetBonds())
                attachment = "free" if not others else "acyl" if acyl else "O"
            elif n.GetAtomicNum() == 7:
                attachment = "N"
            elif n.GetAtomicNum() == 6 and attachment == "free":
                attachment = "C"
        units.append({"atoms": members, "attachment": attachment, "anomeric": anomeric.GetIdx(),
                      "anomeric_oxygen": None if anomeric_oxygen is None else anomeric_oxygen.GetIdx()})
    sugar_atoms = set().union(*(unit["atoms"] for unit in units)) if units else set()
    for unit in units:  # a glycosidic oxygen between two sugars is a link, and goes with the sugars
        if unit["attachment"] == "O" and unit["anomeric_oxygen"] is not None and any(
                m.GetIdx() in sugar_atoms and m.GetIdx() != unit["anomeric"]
                for m in molecule.GetAtomWithIdx(unit["anomeric_oxygen"]).GetNeighbors()):
            unit["attachment"] = "link"
            unit["atoms"].add(unit["anomeric_oxygen"])
    return units


def _aglycone_mass(molecule, units: list[dict]) -> float | None:
    """The monoisotopic mass of what is left when `units` are removed, their glycosidic oxygens kept on the aglycone
    as hydroxyls (the largest piece left), or None if RDKit cannot make it"""
    remove = set().union(*(unit["atoms"] for unit in units))
    editable = Chem.RWMol(molecule)
    for index in remove:
        for n in editable.GetAtomWithIdx(index).GetNeighbors():
            if n.GetIdx() not in remove:
                n.SetNoImplicit(False)
                n.SetNumExplicitHs(0)
    for index in sorted(remove, reverse=True):
        editable.RemoveAtom(index)
    try:
        rest = editable.GetMol()
        Chem.SanitizeMol(rest)
        pieces = Chem.GetMolFrags(rest, asMols=True)
    except (ValueError, RuntimeError):
        return None
    return float(rdMolDescriptors.CalcExactMolWt(max(pieces, key=lambda m: m.GetNumAtoms()))) if pieces else None


@lru_cache(maxsize=50_000)
def _veto_facts(smiles: str) -> tuple | None:
    """What ISOMER_VETOES' rules read of a structure: (whether it holds an aryl methoxy, whether it is a flavonol
    O-glycoside, whether a sugar sits on its C3 oxygen, its aglycone's mass); None if RDKit cannot read it"""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    try:
        molecule = Chem.RemoveAllHs(molecule)
    except (ValueError, RuntimeError):
        return None
    units = _sugar_units(molecule)
    linked = [unit for unit in units if unit["attachment"] in ("O", "link")]
    sugar_atoms = set().union(*(unit["atoms"] for unit in units)) if units else set()
    match = molecule.GetSubstructMatch(_veto_pattern("flavonol_3o"))
    on_3 = bool(match) and any(n.GetIdx() in sugar_atoms for n in molecule.GetAtomWithIdx(match[9]).GetNeighbors())
    return (molecule.HasSubstructMatch(_veto_pattern("aryl_methoxy")), bool(match) and bool(linked), on_3,
            _aglycone_mass(molecule, linked) if linked else None)


def _adduct_mz(adduct: str, mass: float) -> float:
    """The precursor m/z of an `adduct` ion of a molecule of `mass` (_molecule_mass undone); NaN for another adduct"""
    match = ADDUCT.fullmatch(adduct) if isinstance(adduct, str) else None
    if match is None:
        return np.nan
    molecules, parts, charges, sign = match.groups()
    charge = SIGNS[sign] * int(charges or 1)
    gained = sum(SIGNS[part_sign] * int(count or 1) * _formula_mass(formula)
                 for part_sign, count, formula in ADDUCT_PART.findall(parts))
    return (int(molecules or 1) * mass + gained - charge * ELECTRON_MASS) / abs(charge)


def _isomer_vetoes(members: list[str], spectra: list[tuple[np.ndarray, np.ndarray, str, str]]) -> np.ndarray:
    """Which of a formula's members (SMILES) ISOMER_VETOES' rules move below the others, given the molecule's spectra
    as _fragment_scores takes them; a member RDKit cannot read is never moved, and no rule moves anything unless the
    members differ in what it reads.

    The methyl rule: a peak at a spectrum's precursor less a methyl radical at ISOMER_VETO_METHYL or more moves the
    members without an aryl methoxy. The radical-aglycone rule: for a flavonol O-glycoside whose Y0- (its aglycone less
    a proton) reaches ISOMER_VETO_Y0 in negative mode, the radical aglycone (Y0- less a hydrogen atom) at half of Y0-
    or more speaks for a sugar on C3's oxygen, under half against one; the members it speaks against are moved."""
    facts = [_veto_facts(smiles) for smiles in members]
    readable = np.array([found is not None for found in facts])
    demoted = np.zeros(len(members), dtype=bool)

    def strongest(spectrum, target: float) -> float:
        mzs, intensities = np.asarray(spectrum[0], dtype=float), np.asarray(spectrum[1], dtype=float)
        near = np.abs(mzs - target) <= max(ISOMER_VETO_TOLERANCE[0], target * ISOMER_VETO_TOLERANCE[1] * 1e-6)
        return float(intensities[near].max()) if near.any() else 0.0

    mass = next((found for found in map(_exact_mass, members) if found is not None), None)
    methyl = MONOISOTOPIC_MASSES["C"] + 3 * MONOISOTOPIC_MASSES["H"]
    if mass is not None:
        lost = max((strongest(spectrum, _adduct_mz(spectrum[2], mass) - methyl) for spectrum in spectra
                    if np.isfinite(_adduct_mz(spectrum[2], mass))), default=0.0)
        methoxy = np.array([found is not None and found[0] for found in facts])
        if lost >= ISOMER_VETO_METHYL and methoxy.any() and not methoxy[readable].all():
            demoted |= readable & ~methoxy
    scores = np.full(len(members), np.nan)
    negative = [spectrum for spectrum in spectra if spectrum[3] == "negative"]
    for index, found in enumerate(facts):
        if found is None or not found[1] or found[3] is None:
            continue
        y0 = max((strongest(spectrum, found[3] - FRAGMENT_PROTON_MASS) for spectrum in negative), default=0.0)
        if y0 < ISOMER_VETO_Y0:
            continue
        radical = max(strongest(spectrum, found[3] - FRAGMENT_PROTON_MASS - MONOISOTOPIC_MASSES["H"])
                      for spectrum in negative)
        scores[index] = (1.0 if radical >= 0.5 * y0 else -1.0) * (1.0 if found[2] else -1.0)
    known = np.isfinite(scores)
    if known.sum() > 1 and scores[known].max() > scores[known].min():
        demoted |= known & (scores < scores[known].max())
    return demoted


_STRONG_ACIDS: list = []  # ISOMER_VETO_ADDUCTS' SMARTS, compiled once per process


def _adduct_vetoes(members: list[str], adducts: set[str] | None) -> np.ndarray:
    """Which of a formula's members (SMILES) ISOMER_VETO_ADDUCTS moves below the others: those holding a strong acid,
    when the molecule's adducts include a formate or chloride adduct and no [M-H]-, and some readable member holds
    none; a member RDKit cannot read is never moved"""
    demoted = np.zeros(len(members), dtype=bool)
    if not adducts or not (adducts & {"[M+CH2O2-H]-", "[M+Cl]-"}) or "[M-H]-" in adducts:
        return demoted
    if not _STRONG_ACIDS:
        _STRONG_ACIDS.extend(Chem.MolFromSmarts(smarts) for smarts in
                             ("[CX3](=O)[OX2H1]", "[SX4](=O)(=O)[OX2H1]", "[PX4](=O)[OX2H1]"))
    molecules = [Chem.MolFromSmiles(smiles) for smiles in members]
    readable = np.array([molecule is not None for molecule in molecules])
    acid = np.array([molecule is not None and any(molecule.HasSubstructMatch(p) for p in _STRONG_ACIDS)
                     for molecule in molecules])
    if (readable & ~acid).any():
        demoted = readable & acid
    return demoted


def _neighbours_yielded(documented: dict[str, list[tuple[str, str]]], margins: dict[str, dict]
                        ) -> dict[str, list[tuple[str, str]]]:
    """NEIGHBOUR_YIELDS: where several molecules lead a formula with the same structure (by key), all but the one of
    the largest margin move it below that formula's other members in their lists, the rest of each list kept"""
    claims = {}
    for molecule_id, found in margins.items():
        for formula, (key, margin) in found.items():
            claims.setdefault((formula, key), []).append((margin, molecule_id))
    yielded = {}
    for (formula, key), holders in claims.items():
        if len(holders) < 2:
            continue
        best = max(holders, key=lambda holder: holder[0])[1]
        for _, molecule_id in holders:
            if molecule_id != best:
                yielded.setdefault(molecule_id, []).append((formula, key))
    out = dict(documented)
    for molecule_id, pairs in yielded.items():
        guesses = list(out[molecule_id])
        for formula, key in pairs:
            slots = [index for index, (smiles, _) in enumerate(guesses) if _formula(smiles) == formula]
            members = [guesses[index] for index in slots]
            moved = [entry for entry in members if entry[1] != key] + [entry for entry in members if entry[1] == key]
            for slot, entry in zip(slots, moved):
                guesses[slot] = entry
        out[molecule_id] = guesses
    return out


# ---- Fragmentation-chain consistency (CHAIN_RERANK; scripts/studies/isomer_chain_filter.py's study, copied) ----

_CHAIN_MASS = {"C": 12.0, "H": 1.00782503207, "N": 14.00307400443, "O": 15.99491461957, "S": 31.97207100,
               "P": 30.97376163, "Na": 22.98976928, "K": 38.96370649, "Cl": 34.968852682, "Br": 78.9183371,
               "F": 18.99840322, "I": 126.904473}
_CHAIN_LOSSES = {  # neutral: (composition, [(SMARTS, the matched atoms it removes)])
    "H2O": ("H2O", [("[OX2H1]", (0,))]),
    "NH3": ("NH3", [("[NX3;H2]", (0,))]),
    "CO": ("CO", [("[#6]=[OX1]", (0, 1)), ("c[OX2H1]", (0, 1)), ("[#6;R][OX2;R]", (0, 1))]),
    "CH3": ("CH3", [("[CH3][O,N,S]", (0,))]),
    "CH4": ("CH4", [("[CH3]", (0,))]),
    "CH2O": ("CH2O", [("[CH3][OX2]", (0, 1)), ("[CH2][OX2H1]", (0, 1)), ("[OX2][CH2][OX2]", (1, 0))]),
    "CH3OH": ("CH4O", [("[CH3][OX2]", (0, 1))]),
    "CO2": ("CO2", [("[CX3](=[OX1])[OX2]", (0, 1, 2))]),
    "HCOOH": ("CH2O2", [("[CX3](=[OX1])[OX2H1]", (0, 1, 2))]),
    "C2H2O": ("C2H2O", [("[CH3][CX3]=[OX1]", (0, 1, 2))]),
    "C2H4O2": ("C2H4O2", [("[CH3][CX3](=[OX1])[OX2]", (0, 1, 2, 3))]),
    "C2H4": ("C2H4", [("[CX4;!H0][CX4;!H0]", (0, 1))]),
    "C4H8": ("C4H8", [("[CH3][CX3]([CH3])=[CX3][CX4]", (0, 1, 2, 3)), ("[CH3][CX4]([CH3])[CX4,CX3]", (0, 1, 2, 3))]),
    "C5H8": ("C5H8", [("[CH3][CX3]([CH3])=[CX3][CX4]", (0, 1, 2, 3, 4))]),
    "SO3": ("SO3", [("[OX2][SX4](=[OX1])(=[OX1])[OX2H1,OX1-]", (1, 2, 3, 4))]),
    "HCN": ("CHN", [("[#6]~[#7]", (0, 1))]),
}
_CHAIN_SUGARS = {"hexose": "C6H10O5", "deoxyhexose": "C6H10O4", "pentose": "C5H8O4", "uronic": "C6H8O6"}
_CHAIN_SUGAR_PAIRS = {"hexose+deoxyhexose": ("hexose", "deoxyhexose"), "hexose+hexose": ("hexose", "hexose"),
                      "hexose+pentose": ("hexose", "pentose"), "pentose+pentose": ("pentose", "pentose"),
                      "deoxyhexose+deoxyhexose": ("deoxyhexose", "deoxyhexose"), "uronic+hexose": ("uronic", "hexose")}
_CHAIN_ADDUCTS = {  # adduct: (composition added to M, the adduct's own neutral lost free from the root)
    "[M+H]+": ({"H": 1}, None), "[M-H2O+H]+": ({"H": -1, "O": -1}, None), "[M-2H2O+H]+": ({"H": -3, "O": -2}, None),
    "[M+NH4]+": ({"N": 1, "H": 4}, "NH3"), "[M+Na]+": ({"Na": 1}, None), "[M+K]+": ({"K": 1}, None),
    "[M-H]-": ({"H": -1}, None), "[M-H2O-H]-": ({"H": -3, "O": -1}, None),
    "[M+CH2O2-H]-": ({"C": 1, "H": 1, "O": 2}, "CH2O2"), "[M+Cl]-": ({"Cl": 1}, "HCl"),
}
_CHAIN_PATTERNS: dict = {}  # the leaving groups' SMARTS, compiled once per process


def _chain_composition(formula: str) -> dict:
    out = {}
    for element, count in re.findall(r"([A-Z][a-z]?)(\d*)", formula or ""):
        out[element] = out.get(element, 0) + (int(count) if count else 1)
    return out


def _chain_mass(parts: dict) -> float:
    return float(sum(_CHAIN_MASS[element] * count for element, count in parts.items()))


def _chain_minus(a: dict, b: dict) -> dict | None:
    out = dict(a)
    for element, count in b.items():
        out[element] = out.get(element, 0) - count
        if out[element] < 0:
            return None
    return out


@lru_cache(maxsize=1)
def _chain_neutrals() -> tuple[list[str], np.ndarray, dict, dict]:
    """The neutrals a loss graph links peaks by: their names, masses and compositions, and the adducts' free ones"""
    neutrals = {name: _chain_composition(formula) for name, (formula, _) in _CHAIN_LOSSES.items()}
    neutrals.update({name: _chain_composition(formula) for name, formula in _CHAIN_SUGARS.items()})
    for name, (a, b) in _CHAIN_SUGAR_PAIRS.items():
        first, second = _chain_composition(_CHAIN_SUGARS[a]), _chain_composition(_CHAIN_SUGARS[b])
        neutrals[name] = {e: first.get(e, 0) + second.get(e, 0) for e in set(first) | set(second)}
    names = sorted(neutrals)
    free = {"NH3": _chain_composition("NH3"), "CH2O2": _chain_composition("CH2O2"), "HCl": _chain_composition("HCl")}
    return names, np.array([_chain_mass(neutrals[n]) for n in names]), neutrals, free


def _chain_graph(mz: np.ndarray, intensity: np.ndarray, precursor: float, formula: str, adduct: str):
    """The measured loss graph of one spectrum: nodes [(m/z, depth, composition)] high m/z first, node 0 the root
    (and node 1 the adduct's free child, if any), and edges [(parent, child, neutral or None for free)]; None if the
    adduct or precursor is unusable"""
    if adduct not in _CHAIN_ADDUCTS or not np.isfinite(precursor):
        return None
    names, masses, neutrals, free_parts = _chain_neutrals()
    added, free = _CHAIN_ADDUCTS[adduct]
    root = _chain_composition(formula)
    for element, count in added.items():
        root[element] = root.get(element, 0) + count
    if any(v < 0 for v in root.values()):
        return None
    mz, intensity = np.asarray(mz, dtype=float), np.asarray(intensity, dtype=float)
    keep = (intensity >= CHAIN_PEAK_FLOOR * intensity.max()) & (mz < precursor - 1.0) if len(intensity) \
        else np.zeros(0, bool)
    order = np.argsort(-intensity[keep])[:CHAIN_MAX_PEAKS]
    peaks = np.sort(mz[keep][order])[::-1]
    nodes = [(float(precursor), 0, root)]
    edges = []
    if free:
        child = _chain_minus(root, free_parts[free])
        if child is not None:
            nodes.append((float(precursor - _chain_mass(free_parts[free])), 0, child))
            edges.append((0, 1, None))
    parents = list(range(len(nodes)))
    for value in peaks:
        if free and abs(value - nodes[1][0]) <= max(CHAIN_TOLERANCE[0], value * CHAIN_TOLERANCE[1] * 1e-6):
            continue  # the adduct's free child itself ([M+H]+ of an ammonium adduct): not a structural loss
        incoming, found = [], None
        for parent in parents:
            parent_mz, depth, parts = nodes[parent]
            limit = max(CHAIN_TOLERANCE[0], parent_mz * CHAIN_TOLERANCE[1] * 1e-6)
            for index in np.flatnonzero(np.abs(masses - (parent_mz - value)) <= limit):
                child = _chain_minus(parts, neutrals[names[index]])
                if child is None:
                    continue
                if found is None:
                    found = (depth + 1, child)
                elif child != found[1]:
                    continue
                incoming.append((parent, names[index]))
        if found is None:
            continue
        nodes.append((float(value), found[0], found[1]))
        edges.extend((parent, len(nodes) - 1, name) for parent, name in incoming)
        parents.append(len(nodes) - 1)
    depth = {0: 0}  # the fewest losses from the root
    for parent, child, name in sorted(edges, key=lambda edge: -nodes[edge[0]][0]):
        if parent in depth:
            step = depth[parent] + (0 if name is None else 1)
            depth[child] = min(depth.get(child, step), step)
    return [(m, depth.get(i, 0), parts) for i, (m, _, parts) in enumerate(nodes)], edges


def _chain_sugar_units(molecule) -> list[dict]:
    """scripts/studies/isomer_taxonomy.py's sugar units, as the study read them: pyranose and furanose rings (5 or 6 atoms, one
    an oxygen, the rest sp3 carbons, with an oxygen on at least 3 or 2 ring carbons); each unit its atoms, kind,
    anomeric carbon, its oxygen and how it is attached"""
    rings = molecule.GetRingInfo().AtomRings()
    units = []
    for ring in rings:
        if len(ring) not in (5, 6):
            continue
        atoms = [molecule.GetAtomWithIdx(i) for i in ring]
        oxygens = [a for a in atoms if a.GetAtomicNum() == 8]
        carbons = [a for a in atoms if a.GetAtomicNum() == 6]
        if len(oxygens) != 1 or len(carbons) != len(ring) - 1:
            continue
        if any(a.GetHybridization() != Chem.HybridizationType.SP3 for a in carbons):
            continue
        ring_set = set(ring)
        exo_oxygen = {a.GetIdx(): [n for n in a.GetNeighbors() if n.GetIdx() not in ring_set and n.GetAtomicNum() == 8]
                      for a in carbons}
        if sum(1 for v in exo_oxygen.values() if v) < (3 if len(ring) == 6 else 2):
            continue
        flank = [n for n in oxygens[0].GetNeighbors() if n.GetIdx() in ring_set]
        if len(flank) != 2:
            continue

        def exo(atom):
            return [n for n in atom.GetNeighbors() if n.GetIdx() not in ring_set]

        def anomeric_score(atom):
            heavy = exo(atom)
            if any(n.GetAtomicNum() in (7, 8) for n in heavy):
                return 2
            if any(n.GetIsAromatic() for n in heavy):
                return 1
            return 0
        anomeric, c5 = sorted(flank, key=anomeric_score, reverse=True)
        members = set(ring)
        for carbon in carbons:
            if carbon.GetIdx() != anomeric.GetIdx():
                members.update(o.GetIdx() for o in exo_oxygen[carbon.GetIdx()])
        kind = "furanose" if len(ring) == 5 else "pentose"
        if len(ring) == 6:
            for n in exo(c5):
                if n.GetAtomicNum() != 6:
                    continue
                if n.GetTotalNumHs() == 3:
                    kind = "deoxyhexose"
                    members.add(n.GetIdx())
                elif any(b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(n).GetAtomicNum() == 8 for b in n.GetBonds()):
                    kind = "uronic"
                    members.add(n.GetIdx())
                    members.update(o.GetIdx() for o in n.GetNeighbors() if o.GetAtomicNum() == 8)
                elif n.GetTotalNumHs() == 2 and any(o.GetAtomicNum() == 8 for o in n.GetNeighbors()):
                    kind = "hexose"
                    members.add(n.GetIdx())
                    members.update(o.GetIdx() for o in n.GetNeighbors() if o.GetAtomicNum() == 8)
        attachment, anomeric_oxygen = "free", None
        for n in exo(anomeric):
            if n.GetAtomicNum() == 8:
                anomeric_oxygen = n
                others = [m for m in n.GetNeighbors() if m.GetIdx() != anomeric.GetIdx()]
                if not others:
                    attachment = "free"
                elif others[0].GetAtomicNum() == 6 and any(
                        b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(others[0]).GetAtomicNum() == 8
                        for b in others[0].GetBonds()):
                    attachment = "acyl"
                else:
                    attachment = "O"
            elif n.GetAtomicNum() == 7:
                attachment = "N"
            elif n.GetAtomicNum() == 6 and attachment == "free":
                attachment = "C"
        units.append({"atoms": members, "kind": kind, "attachment": attachment, "anomeric": anomeric.GetIdx(),
                      "anomeric_oxygen": None if anomeric_oxygen is None else anomeric_oxygen.GetIdx()})
    sugar_atoms = set().union(*(u["atoms"] for u in units)) if units else set()
    for unit in units:  # a glycosidic oxygen between two sugars is a link, and goes with the sugars
        if unit["attachment"] == "O" and unit["anomeric_oxygen"] is not None:
            oxygen = molecule.GetAtomWithIdx(unit["anomeric_oxygen"])
            if any(m.GetIdx() in sugar_atoms and m.GetIdx() != unit["anomeric"] for m in oxygen.GetNeighbors()):
                unit["attachment"] = "link"
                unit["atoms"].add(unit["anomeric_oxygen"])
    return units


@lru_cache(maxsize=200_000)
def _chain_groups(smiles: str):
    """A member's leaving groups: {neutral: [frozenset of the heavy atoms it removes]}, sugar units and pairs
    included; None if RDKit cannot read it"""
    molecule = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if molecule is None:
        return None
    if not _CHAIN_PATTERNS:
        _CHAIN_PATTERNS.update({name: [(Chem.MolFromSmarts(smarts), removed) for smarts, removed in mechanisms]
                                for name, (_, mechanisms) in _CHAIN_LOSSES.items()})
    found = {}
    for name, mechanisms in _CHAIN_PATTERNS.items():
        sets = set()
        for pattern, removed in mechanisms:
            for match in molecule.GetSubstructMatches(pattern, uniquify=False, maxMatches=500):
                sets.add(frozenset(match[i] for i in removed))
        found[name] = sorted(sets, key=sorted)
    units = []
    for unit in _chain_sugar_units(molecule):
        if unit["attachment"] not in ("O", "link", "acyl", "N"):
            continue
        removed = set(unit["atoms"]) - ({unit["anomeric_oxygen"]} if unit["anomeric_oxygen"] is not None else set())
        heavy = {}
        for index in removed:
            symbol = molecule.GetAtomWithIdx(index).GetSymbol()
            heavy[symbol] = heavy.get(symbol, 0) + 1
        kind = {(6, 5): "hexose", (6, 4): "deoxyhexose", (5, 4): "pentose", (6, 6): "uronic"}.get(
            (heavy.get("C", 0), heavy.get("O", 0)))
        if kind is None or set(heavy) - {"C", "O"}:
            continue
        units.append({"removed": frozenset(removed), "kind": kind, "anomeric_oxygen": unit["anomeric_oxygen"]})
    for unit in units:  # the unit each one hangs on: the one holding an atom its glycosidic oxygen binds
        unit["on"] = None
        if unit["anomeric_oxygen"] is None:
            continue
        neighbours = {n.GetIdx() for n in molecule.GetAtomWithIdx(unit["anomeric_oxygen"]).GetNeighbors()}
        for other_index, other in enumerate(units):
            if other is not unit and (neighbours & other["removed"]):
                unit["on"] = other_index
    sugar = {name: [u["removed"] for u in units if u["kind"] == name] for name in _CHAIN_SUGARS}
    for name, (a, b) in _CHAIN_SUGAR_PAIRS.items():
        sugar[name] = [units[i]["removed"] | u["removed"] for u in units if u["on"] is not None
                       for i in [u["on"]] if {units[i]["kind"], u["kind"]} == {a, b}]
    found.update(sugar)
    return found


def _chain_walk(groups: dict, nodes: list, edges: list) -> np.ndarray:
    """Which nodes a member reaches (bool per node), following the edges high m/z to low from the root"""
    states = [set() for _ in nodes]
    states[0].add(frozenset())
    reached = np.zeros(len(nodes), bool)
    reached[0] = True
    by_child = {}
    for parent, child, name in edges:
        by_child.setdefault(child, []).append((parent, name))
    for child in range(1, len(nodes)):
        for parent, name in by_child.get(child, []):
            for state in list(states[parent]):
                if name is None:
                    states[child].add(state)
                    continue
                for group in groups.get(name, []):
                    if not (group & state):
                        states[child].add(state | group)
                        if len(states[child]) >= CHAIN_MAX_STATES:
                            break
                if len(states[child]) >= CHAIN_MAX_STATES:
                    break
        reached[child] = bool(states[child])
    return reached


def _chain_scores(members: list[str], formula: str, spectra: list[tuple[np.ndarray, np.ndarray, str, str]]
                  ) -> np.ndarray | None:
    """Each member's depth-weighted count of the loss graphs' nodes it cannot reach, over the molecule's spectra,
    counting only nodes some member reaches (NaN for a member RDKit cannot read); None when no graph has a node"""
    mass = next((found for found in map(_exact_mass, members) if found is not None), None)
    if mass is None or len(members) < 2:
        return None
    groups = [_chain_groups(smiles) for smiles in members]
    readable = np.array([found is not None for found in groups])
    scores, read = np.zeros(len(members)), False
    for mzs, intensities, adduct, _ in spectra:
        graph = _chain_graph(mzs, intensities, _adduct_mz(adduct, mass), formula, adduct)
        if graph is None or len(graph[0]) <= 1:
            continue
        nodes, edges = graph
        depth = np.array([d for _, d, _ in nodes], dtype=float)
        reach = np.array([_chain_walk(found, nodes, edges) if found is not None else np.zeros(len(nodes), bool)
                          for found in groups])
        real = depth > 0
        anyone = reach[readable].any(axis=0)
        scores += ((~reach) & real & anyone) @ depth
        read = read or bool((real & anyone).any())
    if not read:
        return None
    scores[~readable] = np.nan
    return scores


def _fragment_reranked(scored: list[tuple[str, str, float]], spectra: list[tuple[np.ndarray, np.ndarray, str, str]],
                       simulated: list[dict[str, float]] | None = None, outside: str | None = None,
                       adducts: set[str] | None = None, margins: dict | None = None,
                       spectral: list[dict] | None = None, record: dict | None = None) -> list[tuple[str, str]]:
    """A molecule's fused guesses with each molecular formula's members reordered within the slots it holds, by their
    fused score standardized over the guesses plus FRAGMENT_RERANK times their _fragment_scores standardized over
    those RDKit reads (an unread one adds nothing), and, for a formula at least two of whose members a simulator
    scores, by that weight standardized within the formula plus each SIMULATORS weight times its scores so
    standardized (_formula_z), as the public pipelines fuse ICEBERG and GLACIER.

    Moving only within a formula's own slots, a structure never passes one of another formula: the re-rank weighs
    isomers' fragments, which FPNet's fingerprints and documentation do not tell apart.

    Args:
        scored: The fused guesses as SMILES, InChIKey14 and fused score, best first.
        spectra: The molecule's spectra as _fragment_scores takes them.
        simulated: Each SIMULATORS model's scores of the molecule's candidates by SMILES; None or empty dicts
            reorder by the fragment score alone.
        adducts: The molecule's adducts over all its spectra, for ISOMER_VETO_ADDUCTS.
        margins: Filled, if given, with each formula of two or more members: its lead's key and the lead's margin
            over the next member in the re-rank's score, for NEIGHBOUR_YIELDS.
        spectral: Each SIMULATORS model's side readings of the candidates by SMILES (missing, likelihood), for
            SPECTRAL_VETO and SPECTRAL_LL_RERANK; None reads none.
        record: Filled, if given (CANDIDATE_DUMP), with what the re-rank read and decided, an array per term over
            `scored`'s places (_rerank_record); left empty where the re-rank returns `scored` as it is.
    """
    if ISOMER_RANKER is not None and len(scored) > 1:
        return _isomers_ranked(scored, simulated or [], outside)
    scorers = [(scores, model[3] * SIMULATOR_SCALE) for scores, model in zip(simulated or [], SIMULATORS) if scores]
    if not (FRAGMENT_RERANK or scorers or ISOMER_VETOES or ISOMER_VETO_ADDUCTS or CHAIN_RERANK or SPECTRAL_VETO
            or SPECTRAL_LL_RERANK or margins is not None) or len(scored) < 2:
        return [(smiles, key) for smiles, key, _ in scored]
    fused = np.array([score for _, _, score in scored], dtype=float)
    standard = lambda values: (values - values.mean()) / max(float(values.std()), 1e-9)
    weight = standard(fused)
    if FRAGMENT_RERANK:
        fragments = np.array([np.nan if value is None else value for value in
                              _fragment_scores(spectra, [smiles for smiles, _, _ in scored])], dtype=float)
        known = np.isfinite(fragments)
        if known.sum() > 1:
            weight[known] += FRAGMENT_RERANK * standard(fragments[known])
    formulas = [_formula(smiles) for smiles, _, _ in scored]
    order = list(range(len(scored)))
    if record is not None:
        _rerank_record(record, scored, weight, fragments if FRAGMENT_RERANK else None, simulated, spectral)
    for formula in set(formulas) - {None}:
        slots = [index for index, found in enumerate(formulas) if found == formula]
        rank = dict(zip(slots, weight[slots]))
        columns = [(np.array([scores.get(scored[index][0], np.nan) for index in slots], dtype=float), weight)
                   for scores, weight in scorers]
        if CHAIN_RERANK and len(slots) > 1:  # the chain term beside them, alone where the simulators are silent
            chain = _chain_scores([scored[index][0] for index in slots], formula, spectra)
            if chain is not None:
                columns.append((-chain, CHAIN_RERANK))
                if record is not None:
                    record["chain"][slots] = chain
        readings = [[(found or {}).get(scored[index][0]) for found in (spectral or [])] for index in slots]
        both = lambda at: np.array([sum(r[at] for r in found) if len(found) == 2 and all(r is not None and r[at] is not None
                                                                                       for r in found) else np.nan
                                    for found in readings], dtype=float)
        lesser = lambda at: np.array([min(r[at] for r in found) if len(found) == 2 and all(
            r is not None and r[at] is not None for r in found) else np.nan for found in readings], dtype=float)
        if record is not None:
            record["spectral_missing"][slots], record["spectral_ll"][slots] = lesser(0), both(1)
        if SPECTRAL_LL_RERANK and len(slots) > 1 and spectral:  # the two models' summed likelihood beside them
            columns.append((both(1), SPECTRAL_LL_RERANK))
        columns = [(column, weight) for column, weight in columns if np.isfinite(column).sum() > 1]
        if len(slots) > 1 and columns:
            final = _formula_z(weight[slots]) + sum(model_weight * _formula_z(column) for column, model_weight in columns)
            rank = dict(zip(slots, np.round(final / 1e-9)))  # float noise must not break a tie two terms make
        if record is not None:
            record["score"][slots] = final if len(slots) > 1 and columns else weight[slots]
            record["rounded"][slots] = [rank[index] for index in slots]
        members = sorted(slots, key=lambda index: -rank[index])
        if (ISOMER_VETOES or ISOMER_VETO_ADDUCTS or SPECTRAL_VETO) and len(slots) > 1:  # the vetoed members below
            names = [scored[index][0] for index in slots]  # the kept ones, each group in its order
            out_of = np.zeros(len(slots), dtype=bool)
            if ISOMER_VETOES:
                ruled = _isomer_vetoes(names, spectra)
                out_of |= ruled
                if record is not None:
                    record["isomer_veto"][slots] = ruled
            if ISOMER_VETO_ADDUCTS:
                ruled = _adduct_vetoes(names, adducts)
                out_of |= ruled
                if record is not None:
                    record["adduct_veto"][slots] = ruled
            if SPECTRAL_VETO and spectral:  # the lesser of the two models' missing readings, where two members have both
                missing = lesser(0)
                if np.isfinite(missing).sum() > 1:
                    out_of |= np.isfinite(missing) & (missing > SPECTRAL_VETO_LIMIT)
                    if record is not None:
                        record["spectral_veto"][slots] = np.isfinite(missing) & (missing > SPECTRAL_VETO_LIMIT)
            vetoed = {index for index, out in zip(slots, out_of) if out}
            members = [index for index in members if index not in vetoed] + [index for index in members if index in vetoed]
        if margins is not None and len(slots) > 1:  # in the re-rank's own units: formula-z of the fused weight plus
            score = dict(zip(slots, final if len(slots) > 1 and columns else _formula_z(weight[slots])))  # the terms
            others = max(float(score[index]) for index in members[1:])
            margins[formula] = (scored[members[0]][1], float(score[members[0]]) - others)
            if record is not None:
                record["margin"][members[0]] = margins[formula][1]
        for slot, index in zip(slots, members):
            order[slot] = index
    if record is not None:
        record["position"][order] = np.arange(1, len(order) + 1)
    return [(scored[index][0], scored[index][1]) for index in order]


def _rerank_record(record: dict, scored: list[tuple[str, str, float]], weight: np.ndarray,
                   fragments: np.ndarray | None, simulated: list[dict[str, float]] | None,
                   spectral: list[dict] | None) -> None:
    """Sets up `record` for _fragment_reranked to fill (CANDIDATE_DUMP): an array per term over the places of `scored`,
    the terms it reads set here, those of each formula NaN or False until it reads them.

    "weight" is the fused score standardized over the window plus FRAGMENT_RERANK times the standardized fragment
    score; "fragment" the _fragment_scores (NaN where RDKit cannot read a guess, or FRAGMENT_RERANK is off); "sim<n>"
    each SIMULATORS model's score (NaN where it has none); "missing<n>" and "ll<n>" each model's side readings; then,
    per formula of two or more members, "chain" (_chain_scores, NaN where it reads nothing), "spectral_missing" (the
    lesser of the two models' missing readings) and "spectral_ll" (their summed likelihood), the vetoes each rule casts,
    "score" (the value the formula's members are ordered by before the 1e-9 rounding: the formula-z sum, or the weight
    where no column speaks), "rounded" (the value it ranks by), "margin" (on the formula's lead: its margin for
    NEIGHBOUR_YIELDS) and "position" (where the re-rank puts each guess, from 1)."""
    count = len(scored)
    missing = lambda: np.full(count, np.nan)
    record.update(weight=weight.copy(), fragment=missing() if fragments is None else fragments.copy(),
                  chain=missing(), spectral_missing=missing(), spectral_ll=missing(), score=missing(),
                  rounded=missing(), margin=missing(), position=np.zeros(count, dtype=int),
                  **{name: np.zeros(count, dtype=bool) for name in ("isomer_veto", "adduct_veto", "spectral_veto")})
    for number in range(len(SIMULATORS)):
        scores = (simulated[number] if simulated and number < len(simulated) else None) or {}
        readings = (spectral[number] if spectral and number < len(spectral) else None) or {}
        record[f"sim{number}"] = np.array([scores.get(smiles, np.nan) for smiles, _, _ in scored], dtype=float)
        for at, name in enumerate(("missing", "ll")):
            record[f"{name}{number}"] = np.array([
                np.nan if readings.get(smiles) is None or readings[smiles][at] is None else readings[smiles][at]
                for smiles, _, _ in scored], dtype=float)


_ISOMER_MODEL = None  # ISOMER_RANKER's booster, read once per process


def _isomer_features(fused: np.ndarray, columns: list[np.ndarray], slots: list[int], tier: np.ndarray) -> np.ndarray:
    """A formula's members' features as scripts/studies/isomer_gbm.py learns them, a row per member"""
    z = lambda values: (values - values.mean()) / values.std() if len(values) > 1 and values.std() > 0 else values * 0.0
    both = np.isfinite(columns[0]) & np.isfinite(columns[1])
    standard = [np.where(both, z(np.where(np.isfinite(column), column, np.nanmean(column) if np.isfinite(column).any()
                                          else 0.0)), 0.0) for column in columns]
    zf = z(fused)
    x = np.column_stack([zf, standard[0], standard[1], -np.log(np.array(slots, float) + 1), tier, tier * zf,
                         tier * standard[0], tier * standard[1]])
    count = len(x)
    rank = lambda values: (np.argsort(np.argsort(-values)) + 1) / count
    return np.column_stack([x, rank(x[:, 0]), rank(x[:, 1]), rank(x[:, 2]), x[:, 0] - x[:, 0].max(),
                            x[:, 1] - x[:, 1].max(), x[:, 2] - x[:, 2].max(), np.full(count, np.log(count)),
                            (x[:, 1] != 0).astype(float)])


def _isomers_ranked(scored: list[tuple[str, str, float]], simulated: list[dict[str, float]],
                    outside: str | None = None) -> list[tuple[str, str]]:
    """_fragment_reranked under ISOMER_RANKER: each formula's members reordered within the slots it holds by the model's
    scores of their _isomer_features, `outside` an answer validation reads as no pool structure (TEST_LIKE_OUTSIDE_SPLIT),
    as _tier_guesses does"""
    global _ISOMER_MODEL
    if _ISOMER_MODEL is None:
        import lightgbm
        _ISOMER_MODEL = lightgbm.Booster(model_file=str(_dataset_dir(*ISOMER_RANKER[:2]) / ISOMER_RANKER[2]))
    pooled = _pool_keys()
    formulas = [_formula(smiles) for smiles, _, _ in scored]
    order = list(range(len(scored)))
    for formula in set(formulas) - {None}:
        slots = [index for index, found in enumerate(formulas) if found == formula]
        if len(slots) < 2:
            continue
        keys = np.array([scored[index][1].encode() for index in slots], dtype="S14")
        found = np.minimum(np.searchsorted(pooled, keys), len(pooled) - 1) if len(pooled) else np.zeros(len(slots), int)
        tier = ~(pooled[found] == keys) if len(pooled) else np.ones(len(slots), bool)
        if outside is not None:
            tier |= keys == outside.encode()
        columns = [np.array([model.get(scored[index][0], np.nan) for index in slots], float) for model in simulated[:2]]
        while len(columns) < 2:
            columns.append(np.full(len(slots), np.nan))
        fused = np.array([scored[index][2] for index in slots], float)
        predicted = _ISOMER_MODEL.predict(_isomer_features(fused, columns, slots, tier.astype(float)))
        for slot, index in zip(slots, [slots[position] for position in np.argsort(-predicted, kind="stable")]):
            order[slot] = index
    return [(scored[index][0], scored[index][1]) for index in order]


def _formula_z(values: np.ndarray) -> np.ndarray:
    """Values standardized over a formula's members that have one, by their sample deviation (pandas' std), as the
    public simulator fusion does; a member without one, or all of a formula with fewer than two or no spread, 0."""
    known = np.isfinite(values)
    z = np.zeros(len(values))
    if known.sum() > 1:
        spread = float(np.std(values[known], ddof=1))
        if spread > 0:
            z[known] = (values[known] - values[known].mean()) / spread
    return z


def _isomers(window: list[tuple[str, str, float]]) -> list[str]:
    """The SMILES of a molecule's window whose formula another member shares, in window order: only they can be
    reordered by simulator scores."""
    formulas = [_formula(smiles) for smiles, _, _ in window]
    counts = {formula: formulas.count(formula) for formula in set(formulas) - {None}}
    return list(dict.fromkeys(smiles for (smiles, _, _), formula in zip(window, formulas)
                              if counts.get(formula, 0) > 1))


def _simulator_items(peaks: pd.DataFrame, candidates: dict[str, list[str]]) -> list[dict]:
    """The runners' input: for each molecule of `candidates`, in its order, its SIMULATED_ADDUCTS spectra in
    positive mode (`peaks`, with "molecule_id", FPNET_COLUMNS and, if read, SIMULATOR_COLUMNS) and its candidates."""
    floats = lambda values: None if values is None else [float(value) for value in values]
    text = lambda value: None if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)
    covered = peaks[(peaks["ionization_mode"].astype(str) == "positive")
                    & peaks["adduct"].astype(str).isin(SIMULATED_ADDUCTS)]
    spectra = {}
    for row in covered.itertuples(index=False):  # SIMULATOR_COLUMNS are optional, as for the runners: None if absent
        spectra.setdefault(str(row.molecule_id), []).append(dict(
            mz=floats(row.ms2_mzs) or [], it=floats(row.ms2_normalized_intensities) or [],
            prec=float(row.precursor_mz), adduct=str(row.adduct), mode="positive",
            instrument=text(getattr(row, "instrument_type", None)), ce_ev=floats(row.collision_energy_ev),
            ce_orig=text(getattr(row, "collision_energy_orig", None)),
            ce_units=text(getattr(row, "collision_energy_orig_units", None))))
    return [dict(mid=str(molecule_id), spectra=spectra.get(str(molecule_id), []), cands=list(found))
            for molecule_id, found in candidates.items()]


def _simulated(windows: dict[str, list[tuple[str, str, float]]], peaks: pd.DataFrame
               ) -> dict[str, list[dict[str, float]]]:
    """Each SIMULATORS model's scores of the _isomers of each molecule's window, by molecule then model, of the first
    SIMULATED_MOLECULES molecules holding isomers and covered spectra (all when None).

    Each runner runs in a subprocess, which installs its RDKit and model
    dependencies offline into SIMULATOR_SITE, stops itself at its budget and
    leaves a molecule it did not reach, or any failure, without scores: the
    re-rank then keeps the fragment order there. Its status and counts are
    logged, so that a run's log shows whether the simulators scored.
    """
    candidates = {molecule_id: _isomers(window) for molecule_id, window in windows.items()}
    cached = _simulated_cache() if SIMULATOR_CACHE else {}
    sided = bool(SIMULATOR_CACHE) and bool(SPECTRAL_VETO or SPECTRAL_LL_RERANK)
    side = _simulated_side_cache() if sided else {}
    keys = _simulator_keys(peaks) if SIMULATOR_CACHE else {}

    def missing(molecule_id: str, smiles: str) -> bool:  # one model's budget leaves an isomer with the other's score
        if None in cached.get(keys.get(molecule_id), {}).get(smiles, [None]):
            return True
        return sided and SIMULATOR_SIDE_MISSING and None in side.get(keys.get(molecule_id), {}).get(smiles, [None])
    wanted = {molecule_id: [smiles for smiles in found if missing(molecule_id, smiles)]
              for molecule_id, found in candidates.items()}
    items = [item for item in _simulator_items(peaks, {key: found for key, found in wanted.items() if found})
             if item["spectra"]][:SIMULATED_MOLECULES]
    if SIMULATOR_SHARDS > 1:
        items = [item for item in items if zlib.crc32(item["mid"].encode()) % SIMULATOR_SHARDS == SIMULATOR_SHARD]
    if SIMULATOR_CACHE:
        known = sum(len(found) for found in candidates.values()) - sum(len(found) for found in wanted.values())
        _stage(f"Simulator cache: {known:,} isomers known, {sum(len(item['cands']) for item in items):,} missing")
    ids = {str(molecule_id): molecule_id for molecule_id in candidates}
    if sided:
        _side_from_cache(side, candidates, keys)  # what the cache holds, before any runner adds to it
    if not SIMULATORS or (not items and not SIMULATOR_CACHE) or SIMULATOR_CACHED_ONLY:
        return _simulator_scores(cached, candidates, keys) if SIMULATORS else {}
    if not items:
        return _simulator_scores(cached, candidates, keys)
    _SPECTRAL_SIDE.clear()  # the runners' readings of this run alone, merged into the cache below
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.empty_cache()  # the runners need several GB of the GPU's memory
    SIMULATOR_SITE.mkdir(parents=True, exist_ok=True)
    (SIMULATOR_SITE / "items.json").write_text(json.dumps(items))
    scores, running = {}, []
    for number, (owner, slug, runner, _, budget, wheels) in enumerate(SIMULATORS):
        directory = _dataset_dir(owner, slug)
        command = [sys.executable, str(directory / runner), str(directory), str(SIMULATOR_SITE / "items.json"),
                   str(SIMULATOR_SITE / f"{Path(runner).stem}.json"), "--device", device, "--budget",
                   str(budget * SIMULATOR_BUDGET_SCALE), "--site", str(SIMULATOR_SITE / "site")]
        if wheels:
            command += ["--wheels", str(_dataset_dir(*SIMULATORS[0][:2]) / "wheels")]
        if SPECTRAL_VETO or SPECTRAL_LL_RERANK:  # the runner through its side readings' wrapper, the layout kept
            wrapper = SIMULATOR_SITE / "spectral" / runner  # its runner's own name, as logs and stand-ins read it
            wrapper.parent.mkdir(parents=True, exist_ok=True)
            wrapper.write_text(_spectral_source(str(directory / runner),
                                                SPECTRAL_LL_TABLES["gl" if runner.startswith("gl") else "ice"]))
            command[1] = str(wrapper)
        if running and SIMULATORS_AT_ONCE:
            _simulator_site_installed(SIMULATOR_SITE / "site", running[0][2])
        _stage(f"Simulating {sum(len(item['cands']) for item in items):,} isomers of {len(items):,} molecules by "
               f"{slug}, within {budget * SIMULATOR_BUDGET_SCALE:.0f} s" + (" beside the runner before it" if running
                                                                             and SIMULATORS_AT_ONCE else ""))
        running.append((number, command, _simulator_started(command)))
        if not SIMULATORS_AT_ONCE:
            _simulator_finished(*running.pop(), scores, ids)
    statuses = [(number, command, _simulator_finished(number, command, started, scores, ids))
                for number, command, started in running]
    for number, command, status in statuses:  # beside the other, a runner may fail where alone it would not
        if len(statuses) > 1 and status in (None, "error"):
            _stage(f"{Path(command[1]).name} ended in {status} beside the other runner; it runs again alone")
            _simulator_finished(number, command, _simulator_started(command), scores, ids)
    if not SIMULATOR_CACHE:
        return scores
    for molecule_id, models in scores.items():  # only what was scored: a molecule not reached is simulated again
        known = cached.setdefault(keys[molecule_id], {})
        for number, by_smiles in enumerate(models):
            for smiles, value in by_smiles.items():
                known.setdefault(smiles, [None] * len(SIMULATORS))[number] = value
    SIMULATOR_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{SIMULATOR_CACHE}.partial", "wb") as file:
        pickle.dump(cached, file)
    os.replace(f"{SIMULATOR_CACHE}.partial", SIMULATOR_CACHE)
    if sided:  # the readings kept beside the scores, and every molecule's rebuilt from them
        fresh = {number: _SPECTRAL_SIDE.get(number, {}) for number in range(len(SIMULATORS))}
        for number, by_molecule in fresh.items():
            for molecule_id, by_smiles in by_molecule.items():
                if molecule_id in keys:
                    known = side.setdefault(keys[molecule_id], {})
                    for smiles, reading in by_smiles.items():
                        known.setdefault(smiles, [None] * len(SIMULATORS))[number] = reading
        for molecule_id, models in scores.items():  # an isomer scored without a reading (the wrapper's error) is kept as
            if molecule_id not in keys:  # simulated, [None, None], or every run would simulate it again
                continue
            known = side.setdefault(keys[molecule_id], {})
            for number, by_smiles in enumerate(models):
                for smiles in by_smiles:
                    entry = known.setdefault(smiles, [None] * len(SIMULATORS))
                    if entry[number] is None:
                        entry[number] = [None, None]
        path = _side_cache_path()
        with open(f"{path}.partial", "wb") as file:
            pickle.dump(side, file)
        os.replace(f"{path}.partial", path)
        _side_from_cache(side, candidates, keys)
    return _simulator_scores(cached, candidates, keys)


def _spectral_source(runner: str, table: list) -> str:
    """A wrapper running the simulator `runner` as main runs it, its scores untouched, that writes beside its output
    (".spectral.json") each candidate's [missing, ll] by molecule (SPECTRAL_VETO, SPECTRAL_LL_RERANK)"""
    return f"""import importlib.util, json, sys
import numpy as np
spec = importlib.util.spec_from_file_location("simulator_runner", {runner!r})
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
TABLE = np.array({table!r})
EDGES = np.array([0.01, 0.05, 0.2, 0.5])
NB, PRESENT, FLOOR = 5, 0.01, 0.01
TIGHT, WIDE = (0.002, 6.0), (runner.TOL, runner.PPM)
measured_of, owner, side = {{}}, {{}}, {{}}
planned, scored = runner.molecule_plan, runner.score_molecule
def tolerance(mz, tol):
    return np.maximum(tol[0], np.asarray(mz, float) * tol[1] * 1e-6)
def nearest_within(query, targets, tol):
    out = np.full(len(query), -1)
    if not len(targets) or not len(query):
        return out
    at = np.searchsorted(targets, query)
    left, right = np.clip(at - 1, 0, len(targets) - 1), np.clip(at, 0, len(targets) - 1)
    pick = np.where(np.abs(targets[left] - query) <= np.abs(targets[right] - query), left, right)
    ok = np.abs(targets[pick] - query) <= tolerance(query, tol)
    out[ok] = pick[ok]
    return out
def molecule_plan(mol):
    plan = planned(mol)
    covered = [sp for sp in (mol.get("spectra") or []) if runner.is_covered(sp)]
    rel = []
    for sp, (qm, *_) in zip(covered, plan):
        m1, i1 = runner.clean_peaks(np.asarray(sp["mz"], np.float64), np.asarray(sp["it"], np.float64),
                                    float(sp["prec"]), 0.001, 512, 2.0)
        cm, ci = runner.clean_peaks(m1.astype(np.float64), i1.astype(np.float64), float(sp["prec"]), 0.001, 512, 2.0)
        cm, ci = np.asarray(cm, np.float64), np.asarray(ci, np.float64)
        values = ci[np.clip(np.searchsorted(cm, np.asarray(qm, np.float64)), 0, len(cm) - 1)] if len(cm) else \\
            np.zeros(len(qm))
        rel.append(values / values.max() if len(values) and values.max() > 0 else values)
    owner[id(plan)] = str(mol.get("mid"))
    measured_of[str(mol.get("mid"))] = rel
    return plan
def predictions(plan, candidate, cache, merged):
    out = []
    for qm, qp, adduct, instr, ce in plan:
        if ce == ce:
            found = cache.get((candidate, adduct, instr, ce))
        else:
            key = (candidate, adduct, instr)
            if key not in merged:
                parts = [cache.get((candidate, adduct, instr, energy)) for energy in runner.SUM_CE]
                parts = [part for part in parts if part is not None]
                merged[key] = runner.merge(parts) if len(parts) == len(runner.SUM_CE) else None
            found = merged[key]
        if found is not None:
            mz, it = np.asarray(found[0], float), np.asarray(found[1], float)
            keep = np.isfinite(mz) & np.isfinite(it) & (it > 0)
            found = None if not keep.any() else (mz[keep][np.argsort(mz[keep])], (it[keep] / it[keep].max())[np.argsort(mz[keep])])
        out.append(found)
    return out
def missing(query_mz, measured, mz, it):
    order = np.argsort(query_mz)
    at = nearest_within(mz, np.asarray(query_mz, float)[order], TIGHT)
    here = np.where(at >= 0, np.asarray(measured, float)[order][np.clip(at, 0, None)], 0.0) if len(query_mz) else np.zeros(len(mz))
    gone = it[here < PRESENT]
    return float(gone.max()) if len(gone) else 0.0
def likelihoods(plan, measured, found, members):
    total, read = np.zeros(len(members)), np.zeros(len(members))
    for s, (query_mz, *_) in enumerate(plan):
        have = [i for i, c in enumerate(members) if found[c][s] is not None]
        if len(have) < 2 or s >= len(measured):
            continue
        position_mz = np.concatenate([found[members[i]][s][0][found[members[i]][s][1] >= FLOOR] for i in have])
        position_r = np.concatenate([found[members[i]][s][1][found[members[i]][s][1] >= FLOOR] for i in have])
        owner_of = np.concatenate([np.full(int((found[members[i]][s][1] >= FLOOR).sum()), k) for k, i in enumerate(have)])
        by_mz = np.argsort(position_mz, kind="stable")
        position_mz, position_r, owner_of = position_mz[by_mz], position_r[by_mz], owner_of[by_mz]
        if not len(position_mz):
            continue
        cluster = np.concatenate([[0], np.cumsum(np.diff(position_mz) > tolerance(position_mz[:-1], WIDE))])
        predicted = np.zeros((len(have), int(cluster[-1]) + 1))
        np.maximum.at(predicted, (owner_of, cluster), position_r)
        order = np.argsort(query_mz)
        q, m = np.asarray(query_mz, float)[order], np.asarray(measured[s], float)[order]
        at = nearest_within(position_mz, q, WIDE)
        seen = np.zeros(predicted.shape[1])
        np.maximum.at(seen, cluster, np.where(at >= 0, m[np.clip(at, 0, None)], 0.0) if len(q) else 0.0)
        seen_bin = np.searchsorted(EDGES, seen, side="right")
        for k, i in enumerate(have):
            counts = np.bincount(np.searchsorted(EDGES, predicted[k], side="right") * NB + seen_bin, minlength=NB * NB)
            total[i] += float((counts.reshape(NB, NB) * TABLE).sum())
            read[i] += 1
    return [float(t / r) if r else None for t, r in zip(total, read)]
def score_molecule(plan, cands, cache):
    result = scored(plan, cands, cache)
    mid = owner.get(id(plan))
    if mid is None:
        return result
    try:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
        measured, merged = measured_of.get(mid, []), {{}}
        found = {{c: predictions(plan, c, cache, merged) for c in cands}}
        out = {{}}
        for c in cands:
            values = [missing(plan[s][0], measured[s], *p) for s, p in enumerate(found[c]) if p is not None and s < len(measured)]
            out[c] = [float(np.mean(values)) if values else None, None]
        groups = {{}}
        for c in cands:
            molecule = Chem.MolFromSmiles(c)
            if molecule is not None:
                groups.setdefault(rdMolDescriptors.CalcMolFormula(molecule), []).append(c)
        for members in groups.values():
            if len(members) > 1:
                for c, value in zip(members, likelihoods(plan, measured, found, members)):
                    out[c][1] = value
        side[mid] = out
    except Exception as error:  # the side readings never cost the runner's own scores
        side[mid] = {{"error": repr(error)[:300]}}
    return result
runner.molecule_plan, runner.score_molecule = molecule_plan, score_molecule
code = runner.main(sys.argv[1:])
try:
    with open(sys.argv[3] + ".spectral.json", "w") as file:
        json.dump(side, file)
except Exception:
    pass
sys.exit(code)
"""


def _simulator_started(command: list[str]) -> tuple:
    """A simulator runner started as `command` in its own process, its output to a log beside its scores: (the
    process, its log, when it started)"""
    output = Path(command[4])
    output.unlink(missing_ok=True)
    Path(f"{output}.meta.json").unlink(missing_ok=True)
    log = open(output.with_suffix(".log"), "w")
    return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, text=True), log, time.time()


def _simulator_site_installed(site: Path, first: tuple) -> None:
    """Waits until the first runner has installed the wheels the runners share into `site` (the marker file it writes
    last) or has ended, so that the next finds the site ready instead of installing over it while it is read"""
    mark = site / ".ice_site_ok"
    while first[0].poll() is None and not (mark.is_file() and mark.stat().st_size > 0):
        time.sleep(0.5)


def _simulator_finished(number: int, command: list[str], started: tuple, scores: dict, ids: dict) -> str | None:
    """Waits for a runner _simulator_started (stopping it 600 s past its budget), prints its log's tail and status,
    and adds its scores to `scores` as SIMULATORS model `number`'s; returns its status: the one it wrote, "stopped"
    when it had to be stopped before writing one, None when it ended without one (it crashed)"""
    process, log, began = started
    runner, output = Path(command[1]).name, Path(command[4])
    limit = float(command[command.index("--budget") + 1]) + 600
    stopped = False
    try:
        process.wait(timeout=max(1.0, limit - (time.time() - began)))
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        stopped = True
        _stage(f"{runner} outlived its budget by 600 s and was stopped")
    log.close()
    print(Path(log.name).read_text(errors="replace")[-3000:], flush=True)
    found = json.loads(output.read_text()) if output.is_file() else {}
    meta, status = Path(f"{output}.meta.json"), None
    if meta.is_file():
        meta = json.loads(meta.read_text())
        status = meta.get("status")
        _stage(f"{runner}: " + ", ".join(f"{name} {meta.get(name)}" for name in (
            "status", "n_mols", "n_mols_covered", "n_mols_scored", "n_cands", "n_scored", "seconds", "device",
            "rdkit")) + (f"; errors {meta['errors'][:3]}" if meta.get("errors") else ""))
    for molecule_id, by_smiles in found.items():
        scores.setdefault(ids[molecule_id], [{} for _ in SIMULATORS])[number] = {
            smiles: float(value) for smiles, value in by_smiles.items() if value is not None}
    side = Path(f"{output}.spectral.json")
    if side.is_file():  # the wrapper's readings (SPECTRAL_VETO, SPECTRAL_LL_RERANK)
        readings = json.loads(side.read_text())
        errors = sum(1 for found in readings.values() if "error" in found)
        _SPECTRAL_SIDE[number] = {ids[molecule_id]: found for molecule_id, found in readings.items()
                                  if molecule_id in ids and "error" not in found}
        _stage(f"{runner}: side readings of {len(_SPECTRAL_SIDE[number]):,} molecules ({errors} errors)")
    return "stopped" if status is None and stopped else status


def _simulator_keys(peaks: pd.DataFrame) -> dict:
    """Each molecule's key in SIMULATOR_CACHE: its id and which train rows it is guessed from, for scores depend on the
    spectra and the SMILES alone, whichever set or split asks, and on nothing else any run changes."""
    return {molecule_id: f"{molecule_id}:{zlib.crc32(np.sort(np.asarray(rows, np.int64)).tobytes()):08x}"
            for molecule_id, rows in peaks.groupby("molecule_id", sort=False).groups.items()}


def _simulated_cache() -> dict[str, dict[str, list]]:
    """The scores of every file beside SIMULATOR_CACHE, each SIMULATORS model's by molecule then SMILES, empty before a
    first run."""
    scores = {}
    for path in sorted(SIMULATOR_CACHE.parent.glob("*.pickle")):
        if path.name.endswith(".side.pickle"):  # _simulated_side_cache's
            continue
        with open(path, "rb") as file:
            for molecule_id, by_smiles in pickle.load(file).items():
                known = scores.setdefault(molecule_id, {})
                for smiles, values in by_smiles.items():
                    known[smiles] = [new if new is not None else old for new, old in
                                     zip(values, known.get(smiles, [None] * len(values)))]
    return scores


def _side_cache_path() -> Path:
    """Where _simulated keeps the side readings beside SIMULATOR_CACHE's scores (a *.pickle, so validation runs carry it)"""
    return SIMULATOR_CACHE.with_name(f"{SIMULATOR_CACHE.stem}.side.pickle")


def _simulated_side_cache() -> dict[str, dict[str, list]]:
    """The side readings of every *.side.pickle beside SIMULATOR_CACHE: each SIMULATORS model's [missing, ll] by
    molecule key then SMILES, as _simulated_cache reads the scores; empty before a run that kept them."""
    readings = {}
    for path in sorted(SIMULATOR_CACHE.parent.glob("*.side.pickle")):
        with open(path, "rb") as file:
            for key, by_smiles in pickle.load(file).items():
                known = readings.setdefault(key, {})
                for smiles, values in by_smiles.items():
                    known[smiles] = [new if new is not None else old for new, old in
                                     zip(values, known.get(smiles, [None] * len(values)))]
    return readings


def _side_from_cache(side: dict[str, dict[str, list]], candidates: dict, keys: dict) -> None:
    """_SPECTRAL_SIDE for every molecule of `candidates` from the cached readings, so an isomer read from the cache has
    its readings as one simulated in this run has (and a split never keeps another split's)."""
    for number in range(len(SIMULATORS)):
        _SPECTRAL_SIDE[number] = {}
        for molecule_id, found in candidates.items():
            known = side.get(keys.get(molecule_id)) or {}
            readings = {smiles: known[smiles][number] for smiles in found
                        if smiles in known and known[smiles][number] is not None}
            if readings:
                _SPECTRAL_SIDE[number][molecule_id] = readings


def _simulator_scores(cached: dict[str, dict[str, list]], candidates: dict, keys: dict) -> dict[str, list[dict[str, float]]]:
    """_simulated's result from `cached`, for the molecules and SMILES of `candidates`, `keys` naming their entries."""
    scores = {}
    for molecule_id, found in candidates.items():
        known = cached.get(keys.get(molecule_id))
        if known:
            scores[molecule_id] = [{smiles: known[smiles][number] for smiles in found
                                    if smiles in known and known[smiles][number] is not None}
                                   for number in range(len(SIMULATORS))]
    return scores


def _v4b_lists(data_dir: Path, molecules: int | None = None) -> dict[str, list[tuple[str, str]]]:
    """Each test molecule's list by ENGINE_V4B, as (SMILES, key) best first, of the first `molecules` (all when None).

    The runner runs in a subprocess, which leaves this process's memory and
    the GPU free once it ends, and stops itself at ENGINE_V4B_BUDGET: a
    molecule it did not reach, or any failure, leaves main's lists alone.
    """
    return _v4b_finished(_v4b_started(data_dir, molecules))


def _v4b_extra() -> Path | None:
    """_TIER_DEEP's structures written as the runner's --extra file (molecule_id, smiles), None when there are none"""
    rows = [(molecule_id, smiles) for molecule_id, found in _TIER_DEEP.items() for smiles, _ in found]
    if not rows:
        return None
    ENGINE_V4B_SITE.mkdir(parents=True, exist_ok=True)
    path = ENGINE_V4B_SITE / "tier.parquet"
    pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_parquet(path, index=False)
    _stage(f"Gave the v4b engine {len(rows):,} PubChem tier structures of {len(_TIER_DEEP):,} molecules to score")
    return path


def _v4b_started(data_dir: Path, molecules: int | None = None, extra: Path | None = None,
                 name: str = "lists.parquet") -> tuple:
    """Starts ENGINE_V4B's runner (as _v4b_lists runs it) in a subprocess and returns at once, with what
    _v4b_finished reads its lists from; `extra` (molecule_id, smiles) adds structures to its candidates, and its lists
    are then written as `name` beside the first run's, the library cache of its work shared"""
    site = ENGINE_V4B_SITE
    site.mkdir(parents=True, exist_ok=True)
    output = site / name
    output.unlink(missing_ok=True)
    import torch
    full1 = next(extra for extra in FPNET_EXTRA if extra[2] == "fpnet_full1.pt")
    command = [sys.executable, str(Path(__file__).resolve().parent / ENGINE_V4B), "--spectra",
               str(data_dir / "test.parquet"), "--train", str(data_dir / "train.parquet"),
               "--models", str(_dataset_dir(*ENGINE_V4B_MODELS)), "--pool", str(_dataset_dir(*FPNET_POOL)),
               "--fpnet", str(_dataset_dir(*full1[:2]) / full1[2]), "--prior", str(_pubchem_dir()),
               "--out", str(output), "--work", str(site / "work"), "--depth", str(ENGINE_V4B_DEPTH),
               "--budget", str(ENGINE_V4B_BUDGET), "--device", "cuda" if torch.cuda.is_available() else "cpu"]
    if molecules is not None:
        command += ["--molecules", str(molecules)]
    if extra is not None:
        command += ["--extra", str(extra)]
    _stage(f"Ranking {'every' if molecules is None else molecules} molecule{'' if molecules == 1 else 's'} by the v4b "
           f"engine, within {ENGINE_V4B_BUDGET:.0f} s, " + ("the tier's structures beside the pool's" if extra is not None
                                                            else "beside main's own work until the windows need its lists"))
    log = open(site / (name.replace(".parquet", "") + ".log"), "w")
    return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, text=True), output, log, time.time()


def _v4b_finished(started: tuple) -> dict[str, list[tuple[str, str]]]:
    """The lists of a v4b runner _v4b_started, once it ends (stopped 1800 s past ENGINE_V4B_BUDGET), read as
    _v4b_lists returns them"""
    process, output, log, began = started
    try:
        process.wait(timeout=max(1.0, ENGINE_V4B_BUDGET + 1800 - (time.time() - began)))
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        _stage(f"{ENGINE_V4B} outlived its budget by 1800 s and was stopped")
    log.close()
    print(Path(log.name).read_text()[-4000:], flush=True)
    if not output.is_file():
        _stage("The v4b engine wrote no lists: main's alone rank every molecule")
        return {}
    frame = pd.read_parquet(output).sort_values(["molecule_id", "rank"], kind="stable")
    if "gap" in frame:  # a run with structures added: each molecule's gap, for ENGINE_V4B_TIER_GATE
        _V4B_GAPS.update(frame.groupby("molecule_id")["gap"].first().rename(index=str).to_dict())
    lists = {str(molecule_id): list(zip(group["smiles"].astype(str), group["key"].astype(str)))
             for molecule_id, group in frame.groupby("molecule_id", sort=False)}
    summary = output.with_suffix(".json")
    _stage(f"The v4b engine ranked {len(lists):,} molecules" + (f": {summary.read_text().strip()}" if summary.is_file()
                                                                  else ""))
    return lists


def _v4b_second(guesses: dict[str, list[str]]) -> dict[str, list[str]]:
    """Each molecule's guesses with its v4b list's first structure at rank 2, unless that structure, by metric
    identity, holds rank 1 already (ENGINE_V4B_RANK2); a molecule without a v4b list keeps its guesses."""
    placed, moved = {}, 0
    for molecule_id, found in guesses.items():
        listed = _V4B_LISTS.get(str(molecule_id))
        top = listed[0][0] if listed else None
        identity = _metric_identity(top) if top else None
        if not found or identity is None or identity == (_metric_identity(found[0]) or found[0]):
            placed[molecule_id] = found
            continue
        rest = [smiles for smiles in found if (_metric_identity(smiles) or smiles) != identity]
        placed[molecule_id] = (rest[:1] + [top] + rest[1:])[:TOP_K]
        moved += 1
    _stage(f"Placed the v4b engine's first structure second for {moved:,} of {len(guesses):,} molecules")
    return placed


def _placeholder(data_dir: Path) -> bool:
    """Whether the test in `data_dir` is the visible placeholder, which commit runs read, rather than the hidden
    test of the scoring rerun: its spectrum ids, sorted and joined by commas, have PLACEHOLDER as their md5."""
    if os.environ.get("KAGGLE_IS_COMPETITION_RERUN"):
        return False
    ids = pd.read_parquet(data_dir / "test.parquet", columns=["spectrum_id"])["spectrum_id"].astype(str)
    return hashlib.md5(",".join(sorted(ids)).encode()).hexdigest() == PLACEHOLDER


_TAUTOMERS = None  # RDKit's tautomer enumerator, made once per process for _metric_identity


@lru_cache(maxsize=200_000)
def _metric_identity(smiles: str) -> str | None:
    """The InChIKey14 of a SMILES' canonical tautomer, as the competition's metric compares guesses with answers
    (metric.canonicalize_smiles_to_ik14); None if RDKit cannot read it."""
    global _TAUTOMERS
    if _TAUTOMERS is None:
        from rdkit.Chem.MolStandardize import rdMolStandardize
        _TAUTOMERS = rdMolStandardize.TautomerEnumerator()
    try:
        molecule = Chem.MolFromSmiles(smiles)
        return None if molecule is None else Chem.MolToInchiKey(_TAUTOMERS.Canonicalize(molecule))[:14]
    except (ValueError, RuntimeError, TypeError):
        return None


@lru_cache(maxsize=None)
def _exact_mass(smiles: str) -> float | None:
    """The monoisotopic mass of a SMILES RDKit reads, else None"""
    molecule = Chem.MolFromSmiles(smiles)
    return None if molecule is None else float(rdMolDescriptors.CalcExactMolWt(molecule))


def _mass_bands(peaks: pd.DataFrame) -> dict:
    """Each molecule's neutral mass and its instrument's MASS_BAND, (mass, (low ppm, high ppm)), of the molecules that
    have both, as _mass_banded reads them: the median of its spectra's masses, as their adducts give them, and the band
    of the instrument most of them name."""
    banded = {}
    for molecule_id, rows in peaks.groupby("molecule_id", sort=False):
        masses = [mass for mass in (_molecule_mass(adduct, mz) for adduct, mz in zip(
            rows["adduct"].astype(str), rows["precursor_mz"].astype(float))) if np.isfinite(mass) and mass > 0]
        named = rows["instrument_type"].astype(str).mode() if "instrument_type" in rows else pd.Series(dtype=str)
        band = MASS_BAND.get(named.iat[0]) if len(named) else None
        if masses and band is not None:
            banded[molecule_id] = (float(np.median(masses)), band)
    return banded


def _mass_banded(documented: dict[str, list[tuple[str, str]]], peaks: pd.DataFrame) -> dict[str, list[tuple[str, str]]]:
    """Each molecule's guesses with those whose exact mass lies outside its instrument's MASS_BAND moved below the rest,
    both in their order. A molecule's neutral mass is the median of its spectra's, as their adducts give it, and its
    instrument the one most of them name (_mass_bands); a molecule without a band, or a guess RDKit cannot read, keeps
    its place."""
    banded = _mass_bands(peaks)
    moved = {}
    for molecule_id, found in documented.items():
        if molecule_id not in banded:
            moved[molecule_id] = found
            continue
        mass, (low, high) = banded[molecule_id]
        errors = [None if _exact_mass(smiles) is None else (_exact_mass(smiles) - mass) / mass * 1e6 for smiles, _ in found]
        moved[molecule_id] = ([guess for guess, error in zip(found, errors) if error is None or low <= error <= high]
                              + [guess for guess, error in zip(found, errors) if error is not None and not low <= error <= high])
    return moved


def _metric_distinct(guesses: list[tuple[str, str]], count: int = TOP_K) -> list[tuple[str, str]]:
    """The first `count` guesses, in order, of distinct _metric_identity: a guess the metric would read as an
    earlier one cannot be a molecule's first correct guess, so dropping it moves later guesses up and none down. A
    guess RDKit cannot read is kept, as its own identity."""
    kept, identities = [], set()
    for smiles, key in guesses:
        identity = _metric_identity(smiles) or smiles
        if identity not in identities:
            identities.add(identity)
            kept.append((smiles, key))
            if len(kept) == count:
                break
    return kept


@lru_cache(maxsize=200_000)
def _formula(smiles: str) -> str | None:
    """A SMILES' molecular formula, None if RDKit cannot read it"""
    molecule = Chem.MolFromSmiles(smiles)
    return None if molecule is None else rdMolDescriptors.CalcMolFormula(molecule)


# ---- Submission ----

def _submission(guesses: dict[str, list[str]]) -> pd.DataFrame:
    """One row per molecule_id with its guesses joined by semicolons, best first."""
    return pd.DataFrame({"molecule_id": list(guesses), "smiles": [";".join(smiles) for smiles in guesses.values()]})


def _submit(data_dir: Path, train: pd.DataFrame) -> None:
    """Writes SUBMISSION_PATH with every test molecule's guesses from all of train."""
    global ANALOG_CACHE
    ANALOG_CACHE = Path("/tmp/cache/analogs")  # the de novo and library guesses rank the same analog parents
    test = pd.read_parquet(data_dir / "test.parquet", columns=TEST_COLUMNS)
    queries = _vectors(pq.read_table(data_dir / "test.parquet", columns=PEAK_COLUMNS))
    console.log(f"Read {len(train):,} train and {len(test):,} test spectra")
    _stage(f"Read {len(train):,} train and {len(test):,} test spectra")
    if ENGINE_V4B:  # started first, while the GPU and most of the memory are free, and run beside main's own work on
        _V4B_LISTS.clear()  # the CPU until the windows need its lists (_legacy_guesses waits for it there)
        _V4B_PENDING.append(_v4b_started(data_dir, ENGINE_V4B_SMOKE if _placeholder(data_dir) else None))
        _TIER_DEEP.clear()
        _V4B_GAPS.clear()
        if ENGINE_V4B_TIER:  # and a second run with the tier's structures, once _legacy_guesses has built the tier
            _V4B_LATER.append((data_dir, ENGINE_V4B_SMOKE if _placeholder(data_dir) else None))
    _prefetched_pool(), _prefetched_pubchem()
    row_vectors = partial(_streamed_vectors, data_dir)
    if EXTERNAL_LIBRARY:  # their spectra join the library, matched as train's are
        base = len(train)
        train, _, _, row_vectors, _, _ = _with_external(train, np.arange(base), np.full(base, "", object), row_vectors,
                                                       np.asarray(train["adduct"].astype(str)), [_external_library()])
        global _EXTERNAL_FROM
        _EXTERNAL_FROM = base
    extra = _analog_candidates(train, test, queries, row_vectors, train) \
        if DENOVO and DENOVO_ANALOGS and not FITTED_RANKER else None
    novel = _test_novel(data_dir, test, queries, row_vectors, extra) if DENOVO and not FITTED_RANKER else None
    if FITTED_RANKER:
        policy, model = _ranking_policy(data_dir)
        chemistry_directory = Path(os.environ.get("RERANKER_POLICY", "data/cache/reranker/policy.json")).parent
        with ChemistryCache(chemistry_directory / "chemistry.sqlite") as chemistry_cache:
            guesses = _configured_guesses(train, train, test, queries, row_vectors, policy, model, chemistry_cache)
    else:
        peaks = pd.read_parquet(data_dir / "test.parquet", columns=["molecule_id", *FPNET_COLUMNS, *SIMULATOR_COLUMNS]) \
            if FPNET else None
        global SIMULATED_MOLECULES
        SIMULATED_MOLECULES = SIMULATOR_SMOKE if _placeholder(data_dir) else None
        _stage(f"Simulating {'every' if SIMULATED_MOLECULES is None else SIMULATED_MOLECULES} molecule"
               f"{'' if SIMULATED_MOLECULES == 1 else 's'}: the test is "
               f"{'the visible placeholder' if SIMULATED_MOLECULES is not None else 'hidden'}")
        guesses = _legacy_guesses(train, train, test, queries, row_vectors, novel, peaks)
        if ENGINE_V4B_RANK2:
            guesses = _v4b_second(guesses)
    _submission(guesses).to_csv(SUBMISSION_PATH, index=False)
    console.log(f"Wrote {SUBMISSION_PATH.resolve()}")
    _stage(f"Wrote {SUBMISSION_PATH.resolve()}")


def _test_novel(data_dir: Path, test: pd.DataFrame, queries: sparse.csr_matrix, row_vectors: RowVectors,
                extra: dict[str, list[str]] | None = None) -> dict[str, list[tuple[str, float]]]:
    """denovo.guesses of the test molecules, guessed from all of train."""
    from casmi26 import denovo
    from casmi26 import formula_from_mass as ffm
    from casmi26 import formula_from_spectrum as fs
    from casmi26 import formula_scoring as fsc

    meta = pd.read_parquet(data_dir / "test.parquet", columns=["molecule_id", *ffm.QUERY_COLUMNS])
    data = ffm._train_data(data_dir, queries=meta)
    first = len(data.train) - len(meta)
    peaks = fsc._read_peaks(data_dir, np.arange(len(meta)), meta["precursor_mz"].to_numpy(), "test.parquet")
    learned = denovo.learn(data_dir, data, (ffm.QUERY_FOLD,), np.zeros(0, np.int64),
                           fs.Peaks(peaks.rows + first, peaks.mzs, peaks.intensities, peaks.offsets))
    rows = first + np.arange(len(meta))
    return denovo.guesses(learned, ffm.QUERY_FOLD, rows, queries, test.groupby("molecule_id", sort=False).indices,
                          dict(zip(data.sources[rows], meta["molecule_id"])), row_vectors, extra)


# ---- Validation ----

def _copies(vectors: sparse.csr_matrix, molecules: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of spectra of one molecule at least COPY_COSINE cosine-similar.

    Args:
        vectors: _vectors of the spectra.
        molecules: The molecule of each spectrum.

    Returns:
        The rows of `vectors` of each pair's first and second spectrum; a
        pair comes in both orders and every spectrum pairs with itself.
    """
    order = np.argsort(molecules, kind="stable")
    pairs = []
    for rows in np.split(order, np.flatnonzero(np.diff(molecules[order])) + 1):
        block = vectors[rows]
        first, second = ((block @ block.T) >= COPY_COSINE).nonzero()
        pairs.append((rows[first], rows[second]))
    return tuple(np.concatenate(side) for side in zip(*pairs))


def _sources(molecules: pd.Series, libraries: pd.Series, row_vectors: RowVectors) -> np.ndarray:
    """Numbers each train spectrum by its source, the unit validation splits never cut.

    A source starts as one molecule's spectra from one library. Libraries
    re-publish each other's records, so two of a molecule's sources merge
    when a spectrum of one is a copy, at least COPY_COSINE cosine-similar,
    of a spectrum of the other.

    Args:
        molecules: InChIKey14 of every train spectrum, categorical.
        libraries: Library of every train spectrum.
        row_vectors: _vectors of train rows.

    Returns:
        The source of every train spectrum, numbered from 0.
    """
    groups = pd.DataFrame({"molecule": molecules, "library": libraries}).groupby(
        ["molecule", "library"], observed=True, sort=False
    ).ngroup().to_numpy()
    codes = molecules.cat.codes.to_numpy()
    libraries_per_molecule = np.bincount(codes[np.unique(groups, return_index=True)[1]])
    rows = np.flatnonzero(libraries_per_molecule[codes] > 1)  # only these can have copies in another library
    # Keep all spectra of a molecule together, but never gather the complete cross-library store at once.
    ordered = rows[np.argsort(codes[rows], kind="stable")]
    molecules_rows = np.split(ordered, np.flatnonzero(np.diff(codes[ordered])) + 1)
    edges = []
    for chunk in _chunks(dict(enumerate(molecules_rows)), 100_000):
        selected = np.sort(np.concatenate(list(chunk.values())))
        if not len(selected):
            continue
        first, second = _copies(row_vectors(selected), codes[selected])
        source_pairs = np.column_stack([groups[selected[first]], groups[selected[second]]])
        source_pairs = source_pairs[source_pairs[:, 0] != source_pairs[:, 1]]
        edges.append(np.unique(source_pairs, axis=0))
    pairs = np.concatenate(edges) if edges else np.empty((0, 2), dtype=np.int64)
    links = sparse.coo_matrix(
        (np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])), shape=(groups.max() + 1,) * 2
    )
    return connected_components(links, directed=False)[1][groups]


def _splits(
    sources: np.ndarray, rng: np.random.Generator, n_folds: int = N_FOLDS, apart: np.ndarray | None = None
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Splits the sources at random into a holdout and n_folds CV folds, keeping the `apart` ones out of both.

    Args:
        sources: _sources of every train spectrum.
        rng: Draws the split.
        n_folds: Number of CV folds.
        apart: Sources in neither, such as _test_like's. They are taken out
            once the split is drawn, so every other source is where it would
            be without them.

    Returns:
        The VALIDATION_MOLECULES held-out sources, less any kept apart, and
        each fold's sources; every other source is in exactly one of them.
    """
    shuffled = rng.permutation(np.unique(sources))
    holdout, folds = shuffled[:VALIDATION_MOLECULES], np.array_split(shuffled[VALIDATION_MOLECULES:], n_folds)
    if apart is None:
        return holdout, folds
    return holdout[~np.isin(holdout, apart)], [fold[~np.isin(fold, apart)] for fold in folds]


def _natural_sources(keys: np.ndarray, sources: np.ndarray, folds: list[np.ndarray], natural: set, scored: int,
                     count: int, skip: int = 0) -> list[np.ndarray]:
    """Each fold's `count` sources past its `scored` whose answers are natural products, the first `skip` passed over.

    Args:
        keys: InChIKey14 of every train spectrum's answer.
        sources: _sources of every train spectrum.
        folds: Each CV fold's sources, in their drawn order.
        natural: The natural products' InChIKey14s.
        scored: Sources at the head of each fold that are scored already.
        count: Natural-product sources to take from each fold.
        skip: Natural-product sources of each fold to pass over first.
    """
    answer = pd.Series(np.asarray(keys).astype(str)).groupby(np.asarray(sources)).first()
    return [np.array([source for source in fold[scored:] if answer.get(source) in natural][skip:skip + count],
                     dtype=fold.dtype) for fold in folds]


def _test_like(sources: np.ndarray, libraries: np.ndarray) -> np.ndarray:
    """The sources holding a spectrum of TEST_LIKE, which validation scores as a split of their own."""
    return np.unique(sources[np.asarray(libraries) == TEST_LIKE])


def _registry() -> dict:
    """VERIFICATION_SETS' registry.json"""
    return json.loads((Path(__file__).with_name(VERIFICATION_SETS) / "registry.json").read_text())


def _set_molecules(name: str, panel: set) -> set:
    """A registered `molecules` entry's InChIKey14s: `panel` for "@panel", else its file's, one a line"""
    return panel if name == "@panel" else set((Path(__file__).with_name(VERIFICATION_SETS) / name).read_text().split())


def _set_file(spec: dict) -> Path:
    """A registered set's own spectra: `file` in the private dataset `dataset` names, or beside the registry"""
    directory = _dataset_dir(*spec["dataset"].split("/")) if spec.get("dataset") \
        else Path(__file__).with_name(VERIFICATION_SETS)
    return directory / spec["file"]


def _set_sources(keys: np.ndarray, sources: np.ndarray, adducts: np.ndarray, wanted: set, passed: np.ndarray | None = None,
                 limit: int = 16, allowed: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The source each molecule of a set is guessed from, and which train rows of them it may be guessed from.

    A molecule's source is the one with the most spectra of TEST_ADDUCTS (the first by number on a tie), one lab's
    measurements as the test's are one lab's; a molecule with none is left out. At most `limit` of a source's spectra
    stay, drawn by SEED and the source alone, so that what a molecule is guessed from does not depend on which other
    molecules the set holds: results and caches stay valid as sets grow or shrink.

    Args:
        keys: InChIKey14 of every train spectrum's answer.
        sources: _sources of every train spectrum.
        adducts: Adduct of every train spectrum.
        wanted: The molecules' InChIKey14s.
        passed: Sources not to choose.
        limit: Most spectra of a molecule.
        allowed: Which train rows may be read at all, a mask; None allows all.

    Returns:
        The chosen sources, sorted, and a mask over train's rows.
    """
    frame = pd.DataFrame({"key": np.asarray(keys).astype(str), "source": sources})
    frame = frame[frame["key"].isin(wanted) & np.isin(np.asarray(adducts).astype(str), TEST_ADDUCTS)
                  & (True if allowed is None else allowed)]
    if passed is not None:
        frame = frame[~frame["source"].isin(passed)]
    counted = frame.groupby(["key", "source"]).size().rename("spectra").reset_index().sort_values(
        ["key", "spectra", "source"], ascending=[True, False, True]).drop_duplicates("key")
    chosen = np.sort(counted["source"].to_numpy())
    only = np.zeros(len(sources), bool)
    for source, rows in frame[frame["source"].isin(chosen)].groupby("source").groups.items():
        rows = np.asarray(rows)
        only[np.random.default_rng([SEED, int(source)]).choice(rows, limit, replace=False)
             if len(rows) > limit else rows] = True
    return chosen, only


def _explained(formulas: np.ndarray, precursors: np.ndarray, positive: np.ndarray, ppm: float) -> np.ndarray:
    """Whether a common ion of each structure (a formula) lies within `ppm` of its precursor m/z: in positive mode
    [M+H]+, [M+Na]+, [M+K]+, [M+NH4]+, [M-H2O+H]+, [M-2H2O+H]+ and [M]+, in negative [M-H]-, [M+Cl]-, [M+HCOO]-,
    [M+CH3COO]-, [M-H2O-H]- and [M]-, each also as a dimer and doubly charged"""
    masses = np.array([_formula_mass(formula) for formula in formulas])
    shifts = {True: ["H", "Na", "K", "NH4", "-H2O+H", "-2H2O+H", ""], False: ["-H", "Cl", "HCOO", "CH3COO", "-H2O-H", ""]}
    gained = lambda text: sum(SIGNS[sign] * int(count or 1) * _formula_mass(formula)
                              for sign, count, formula in ADDUCT_PART.findall(text if text[:1] in "+-" else "+" + text)) \
        if text else 0.0
    best = np.full(len(masses), np.inf)
    for mode, names in shifts.items():
        side = positive == mode
        charge = 1 if mode else -1
        for name in names:
            shift = gained(name)
            for ion in (masses + shift - charge * ELECTRON_MASS, 2 * masses + shift - charge * ELECTRON_MASS,
                        (masses + 2 * (shift or charge * MONOISOTOPIC_MASSES["H"]) - 2 * charge * ELECTRON_MASS) / 2):
                best = np.where(side, np.minimum(best, np.abs(precursors - ion) / np.maximum(precursors, 1e-9) * 1e6), best)
    return best <= ppm


_EXTERNAL_FROM: int | None = None  # the first row of train that is EXTERNAL_LIBRARY's, once appended: its spectra are
# matched as train's are, but no penalty or feature reads its structures as held (PUBCHEM_SEEN_PENALTY, the pool's seen
# features), since an Orbitrap spectrum not matching a timsTOF query says little; read as held, the panel lost 0.02


def _external_library() -> pd.DataFrame:
    """EXTERNAL_LIBRARY's spectra as a registered set's own file holds them (train.parquet's columns and ingest_lib):
    singly charged ions of a test adduct, a neutral formula of elements train holds and at least one peak, intensities
    relative to the base
    peak. Each dataset holds ext_meta.parquet and its peaks' m/z and intensities as ext_mz.npy and ext_in.npy, one
    zero-padded row per spectrum."""
    frames = []
    for owner, slug in EXTERNAL_LIBRARY:
        directory = _dataset_dir(owner, slug)
        meta = pd.read_parquet(directory / "ext_meta.parquet")
        mzs = np.load(directory / "ext_mz.npy", mmap_mode="r")
        levels = np.load(directory / "ext_in.npy", mmap_mode="r")
        adducts = meta["adduct"].astype(str).replace(EXTERNAL_ADDUCTS).to_numpy()
        formulas = meta["formula"].astype(str)
        known = formulas.map(lambda formula: all(element in MONOISOTOPIC_MASSES  # elements _formula_mass can weigh
                                                 for element, _ in ELEMENT.findall(formula))).to_numpy(bool)
        rows = np.flatnonzero(np.isin(adducts, TEST_ADDUCTS) & formulas.str.fullmatch(r"[A-Za-z0-9]+").to_numpy() & known)
        if EXTERNAL_PPM is not None:
            rows = rows[_explained(formulas.to_numpy()[rows], meta["precursor_mz"].to_numpy(float)[rows],
                                   meta["ionization_mode"].astype(str).to_numpy()[rows] == "positive", EXTERNAL_PPM)]
        if EXTERNAL_CONFLICTS is not None:
            conflicts = pd.read_parquet(_dataset_dir(*EXTERNAL_CONFLICTS[:2]) / EXTERNAL_CONFLICTS[2])
            rows = np.setdiff1d(rows, conflicts.loc[conflicts["dataset"] == slug, "external_row"].to_numpy())
        peak_mzs, peak_levels = [], []
        for row in rows:
            mz, level = np.asarray(mzs[row], np.float64), np.asarray(levels[row], np.float64)
            held = (mz > 0) & (level > 0)
            order = np.argsort(mz[held])
            peak_mzs.append(mz[held][order].tolist())
            peak_levels.append((level[held][order] / level[held].max()).tolist() if held.any() else [])
        frame = pd.DataFrame({
            "ingest_lib": f"external-{slug}", "normalized_smiles": meta["normalized_smiles"].astype(str).to_numpy()[rows],
            "inchikey14": meta["inchikey14"].astype(str).to_numpy()[rows], "molecular_formula": formulas.to_numpy()[rows],
            "adduct": adducts[rows], "precursor_mz": meta["precursor_mz"].astype(float).to_numpy()[rows],
            "ionization_mode": meta["ionization_mode"].astype(str).to_numpy()[rows],
            "instrument_type": meta["instrument_type"].astype(str).to_numpy()[rows], "ms2_mzs": peak_mzs,
            "ms2_normalized_intensities": peak_levels, "collision_energy_ev": [[] for _ in rows],
            "collision_energy_orig": "", "collision_energy_orig_units": "unknown", "external_row": rows})
        frames.append(frame[frame["ms2_mzs"].map(len) > 0])
    return pd.concat(frames, ignore_index=True)


def _with_external(train: pd.DataFrame, sources: np.ndarray, libraries: np.ndarray, row_vectors: RowVectors,
                   adducts: np.ndarray, frames: list[pd.DataFrame]) -> tuple:
    """Train with registered sets' own spectra after its rows, for a set of data train does not hold.

    An external file has test.parquet's columns, the columns TRAIN_COLUMNS adds (its answers) and "ingest_lib". Its
    molecules number their sources by a hash of their InChIKey14, so a molecule's number and its caches stay as files
    come and go. Train's own rows, which everything already computed is keyed by, stay as they are; _validate keeps
    these rows out of every library.

    Returns:
        train, sources, libraries, row_vectors and adducts with those spectra after train's, then the spectra's peaks
        indexed by their new rows.
    """
    base, joined = len(train), pd.concat(frames, ignore_index=True)
    numbers = np.array([int(hashlib.sha256(str(key).encode()).hexdigest()[:12], 16) for key in joined["inchikey14"]],
                       np.int64) + int(sources.max()) + 1
    columns = {}
    for column in train.columns:
        if isinstance(train[column].dtype, pd.CategoricalDtype):
            columns[column] = pd.api.types.union_categoricals(
                [train[column].array, pd.Categorical(joined[column].astype(str))])
        else:
            columns[column] = np.concatenate([train[column].to_numpy(), joined[column].to_numpy()])
    vectors = _vectors(pa.Table.from_pandas(joined[PEAK_COLUMNS], preserve_index=False))

    def extended(rows: np.ndarray) -> sparse.csr_matrix:
        rows = np.asarray(rows)
        inside = rows < base
        return sparse.vstack(([row_vectors(rows[inside])] if inside.any() else [])
                             + ([vectors[rows[~inside] - base]] if (~inside).any() else []), format="csr")

    peaks = joined[[*FPNET_COLUMNS, *(column for column in SIMULATOR_COLUMNS if column in joined)]].copy()
    peaks.index = np.arange(base, base + len(joined))
    return (pd.DataFrame(columns), np.concatenate([sources.astype(np.int64), numbers]),
            np.concatenate([np.asarray(libraries, dtype=object), joined["ingest_lib"].astype(str).to_numpy(dtype=object)]),
            extended, np.concatenate([np.asarray(adducts, dtype=object), joined["adduct"].astype(str).to_numpy(dtype=object)]),
            peaks)


def _joined_column(values: np.ndarray, frames: list[pd.DataFrame], column: str, missing: str = "None") -> np.ndarray:
    """A per-row array of train extended as _with_external extends train: the registered sets' own rows after train's,
    in the frames' order, each its file's `column` as text, or `missing` where a file lacks the column (as a missing
    value of train's own reads with astype(str))"""
    return np.concatenate([np.asarray(values, dtype=object)] + [
        frame[column].astype(str).to_numpy(dtype=object) if column in frame else np.full(len(frame), missing, dtype=object)
        for frame in frames])


def _identities(keys: pd.Series) -> np.ndarray:
    """Each train spectrum's identity: FPNET_FOLDS' identity group of its InChIKey14, which the metric's tautomer
    canonicalization reads as one structure. Withholding only a molecule's InChIKey14 leaves such a twin in the library,
    where the metric counts it as the answer: 58 of 474 development molecules read 0.93 by library matches alone, the
    other 416 read 0.00. An InChIKey14 no group names (a registered set's own spectra) is its own identity."""
    structures = pd.read_parquet(_dataset_dir(*FPNET_FOLDS[:2]) / FPNET_FOLDS[2], columns=["inchikey14", "identity_group"])
    groups = dict(zip(structures["inchikey14"].astype(str), structures["identity_group"]))
    categories = pd.Categorical(keys)
    named = pd.Series(categories.categories.astype(str)).map(groups)
    named[named.isna()] = -1 - np.arange(int(named.isna().sum()))
    return named.to_numpy(np.int64)[categories.codes]


def _sources_of_molecules(sources: np.ndarray, molecules: np.ndarray, of: np.ndarray) -> np.ndarray:
    """Every source, in any library, of a molecule of the `of` sources: what TEST_LIKE_NOVEL_SPLIT keeps apart.

    Args:
        sources: _sources of every train spectrum.
        molecules: InChIKey14 code of every train spectrum.
        of: Sources whose molecules to gather; they are among the result.
    """
    return np.unique(sources[np.isin(molecules, molecules[np.isin(sources, of)])])


class _Unmemoized(Exception):
    """A metric call missing from its memo, where computing it was not allowed."""


def _memoized_score(
    solution: pd.DataFrame, submission: pd.DataFrame, memos: dict[str, dict], compute: bool
) -> tuple[float, dict[str, dict]]:
    """The competition's score, with the metric's calls named in `memos` looked up there first.

    Args:
        solution: The molecules' answers, with "molecule_id" and "smiles".
        submission: _submission of their guesses.
        memos: Each memoized metric function's results, by argument.
        compute: Whether a call missing from its memo is computed, else raises _Unmemoized.

    Returns:
        The score, and the results of each memoized function it computed.
    """
    from casmi26 import metric  # local only: Kaggle runs pipeline.py on its own, without metric.py or RDKit

    originals = {name: getattr(metric, name) for name in memos}
    computed = {name: {} for name in memos}

    def lookup(name: str, argument: str):
        if argument not in memos[name]:
            if not compute:
                raise _Unmemoized(name)
            memos[name][argument] = computed[name][argument] = originals[name](argument)
        return memos[name][argument]

    for name in memos:
        setattr(metric, name, partial(lookup, name))
    try:
        return metric.score(solution, submission, "molecule_id"), computed
    finally:
        for name, original in originals.items():
            setattr(metric, name, original)


def _score(
    guesses: dict[str, list[str]], answers: dict[str, str], memos: dict[str, dict],
    chemistry_cache: ChemistryCache | None = None,
) -> float:
    """The competition's MRR@25 of each molecule's guesses against its answer SMILES.

    The metric's RDKit calls, METRIC_MEMOS, are looked up in `memos` first,
    and what they compute is added to it. When a call is missing, as the
    metric canonicalizes only ~50 SMILES/s, N_JOBS processes score a chunk of
    the molecules each; otherwise the chunks are scored here. The chunks'
    scores weighted by their sizes average to the mean over molecules.
    """
    if chemistry_cache is not None:
        # Candidate generation already computed these identities. Reuse them rather than spawning
        # four RDKit workers alongside the resident spectral store for the official metric.
        from casmi26 import metric
        metric.install_dependencies()
        structures = set(answers.values()) | {smiles for candidates in guesses.values() for smiles in candidates}
        for smiles in structures:
            if smiles not in memos["canonicalize_smiles_to_ik14"]:
                memos["canonicalize_smiles_to_ik14"][smiles] = _canonical_identity(smiles, chemistry_cache)
            if smiles not in memos["heavy_atom_composition"]:
                memos["heavy_atom_composition"][smiles] = metric.heavy_atom_composition(smiles)
    chunks = np.array_split(np.array(list(answers), dtype=object), min(N_JOBS, len(answers)))
    solutions = [
        pd.DataFrame({"molecule_id": chunk, "smiles": [answers[molecule_id] for molecule_id in chunk]})
        for chunk in chunks
    ]
    submissions = [_submission({molecule_id: guesses[molecule_id] for molecule_id in chunk}) for chunk in chunks]
    try:
        scores = [_memoized_score(*chunk, memos, compute=False)[0] for chunk in zip(solutions, submissions)]
    except _Unmemoized:
        with ProcessPoolExecutor(len(chunks), mp_context=multiprocessing.get_context("spawn")) as pool:
            results = list(pool.map(_memoized_score, solutions, submissions, repeat(memos), repeat(True)))
        scores = [score for score, _ in results]
        for _, computed in results:
            for name, values in computed.items():
                memos[name].update(values)
    return float(np.average(scores, weights=[len(chunk) for chunk in chunks]))


def _reciprocal_ranks(guesses: dict[str, list[str]], answers: dict[str, str], memos: dict[str, dict]) -> pd.Series:
    """Each molecule's score under the competition's metric: 1/rank of its first right guess, 0 if none is.

    Scores the molecules one at a time, every RDKit call of the metric's read
    from `memos`, so their mean is the metric's score of them all. _score of
    the same guesses and answers fills the memos first.

    Raises:
        _Unmemoized: If a call the metric makes is missing from `memos`.
    """
    return pd.Series({
        molecule_id: _memoized_score(pd.DataFrame({"molecule_id": [molecule_id], "smiles": [answer]}),
                                     _submission({molecule_id: guesses[molecule_id]}), memos, compute=False)[0]
        for molecule_id, answer in answers.items()
    }, dtype=float)


def _validation_ranks(
    train: pd.DataFrame,
    sources: np.ndarray,
    held_out: np.ndarray,
    scored: np.ndarray,
    row_vectors: RowVectors,
    memos: dict[str, dict],
    *,
    policy: dict | None = None,
    model: CandidateRanker | None = None,
    chemistry_cache: ChemistryCache | None = None,
    novel_of: Callable | None = None,
    label: str | None = None,
    outside: bool = False,
    lowdoc: bool = False,
    only: np.ndarray | None = None,
) -> pd.Series:
    """The reciprocal rank of each `scored` source, guessed from the spectra of sources not `held_out`.

    Each scored source is a molecule to guess from its spectra; the mean of
    their reciprocal ranks is the competition's score of their guesses.

    Args:
        train: Every train spectrum, with TRAIN_COLUMNS.
        sources: _sources of every train spectrum.
        held_out: Sources guesses may not come from; they include `scored`.
        scored: Sources to guess.
        row_vectors: _vectors of train rows.
        memos: _score's memos of the metric's RDKit calls.
        novel_of: _novel_of's de novo guesses of the scored molecules; None guesses none.
        label: The split's name, labelling its rows of the CANDIDATES dump.
        outside: Whether each answer is guessed as one only PubChem holds, as TEST_LIKE_OUTSIDE_SPLIT (_OUTSIDE).
        lowdoc: Whether each answer is guessed as a poorly documented one, as TEST_LIKE_LOWDOC_SPLIT (_LOWDOC).
        only: Which train rows may be guessed from, a mask; None lets every row of the scored sources.

    Returns:
        _reciprocal_ranks of the scored sources, by source.

    Raises:
        RuntimeError: If their mean is not the competition's score of them.
    """
    global _CANDIDATE_SPLIT, _LOWDOC, _OUTSIDE
    _CANDIDATE_SPLIT = label
    start = len(CANDIDATES) if CANDIDATES is not None else 0  # the dump's first row of this split
    if CANDIDATES is not None:
        CANDIDATES.append({"split": label, "source": "settings", "settings": _dump_settings()})
    library = train[~np.isin(sources, held_out)]
    rows = np.flatnonzero(np.isin(sources, scored))
    if only is not None:
        rows = rows[only[rows]]
    spectra = train.iloc[rows].assign(molecule_id=sources[rows])
    answer_keys = spectra.groupby("molecule_id", sort=False)["inchikey14"].first().astype(str).to_dict()
    _OUTSIDE, _LOWDOC = (answer_keys if outside else None), (answer_keys if lowdoc else None)
    console.log(f"Guessing {len(scored):,} molecules ({len(rows):,} spectra) from {len(library):,} train spectra")
    if chemistry_cache is None:
        queries = row_vectors(rows)
        extra = _analog_candidates(library, spectra, queries, row_vectors, train) \
            if novel_of is not None and DENOVO_ANALOGS else None
        novel = novel_of(rows, spectra, queries, row_vectors, extra) if novel_of is not None else None
        peaks = _QUERY_PEAKS.loc[rows].assign(molecule_id=sources[rows]) if FPNET else None
        models = _fpnet_folds(spectra) if FPNET else None  # never one that saw the molecule
        guesses = _legacy_guesses(train, library, spectra, queries, row_vectors, novel, peaks, models)
    else:
        guesses = _configured_guesses(train, library, spectra, row_vectors(rows), row_vectors,
                                     policy or {}, model, chemistry_cache)
    _OUTSIDE = _LOWDOC = None
    answers = spectra.groupby("molecule_id", sort=False)["normalized_smiles"].first().to_dict()
    score = _score(guesses, answers, memos, chemistry_cache)
    ranks = _reciprocal_ranks(guesses, answers, memos)
    if not np.isclose(ranks.mean(), score, rtol=0, atol=1e-12):
        raise RuntimeError(f"Reciprocal ranks average {ranks.mean()}, but the metric scores them {score}")
    if CANDIDATES is not None and chemistry_cache is None:
        _dump_final(start, guesses, answers, answer_keys, memos)
    return ranks


def _set_ranks(settings: dict, *arguments, **options) -> pd.Series:
    """_validation_ranks under a registered set's `settings`, restored after: a set no spec2mol is fair to, say, turns
    it off for its own splits alone."""
    lacked = {name: value for name, value in settings.items() if name not in globals()}
    asked = {name: value for name, value in lacked.items() if value not in (False, 0, None)}
    if asked:  # a setting that would turn on what this code does not have: the set cannot be read as registered
        raise ValueError(f"a registered set asks for settings this code lacks: {asked}")
    settings = {name: value for name, value in settings.items() if name in globals()}  # a lacked feature is off already
    kept = {name: globals()[name] for name in settings}
    globals().update(settings)
    try:
        return _validation_ranks(*arguments, **options)
    finally:
        globals().update(kept)


_FORKED: tuple[dict[str, Callable], dict[str, dict]] | None = None  # _run_jobs' jobs and memos, inherited by forks


def _forked_job(name: str) -> tuple:
    """Runs one of _FORKED's jobs in a forked process: its result, and the memos it added, in insertion order."""
    jobs, memos = _FORKED
    known = {memo: len(values) for memo, values in memos.items()}
    result = jobs[name]()
    return result, {memo: dict(list(values.items())[known[memo]:]) for memo, values in memos.items()}


def _run_jobs(jobs: dict[str, Callable], memos: dict[str, dict], processes: int) -> dict:
    """Each job's result, by name: the jobs run here in turn, or `processes` at a time in forked processes.

    A forked job reads a copy of everything, `memos` included, so the memos
    it adds come back with its result and join `memos` here.
    """
    if processes <= 1 or len(jobs) <= 1:
        return {name: job() for name, job in jobs.items()}
    global _FORKED
    _FORKED = (jobs, memos)
    try:
        with ProcessPoolExecutor(min(processes, len(jobs)), mp_context=multiprocessing.get_context("fork")) as pool:
            done = dict(zip(jobs, pool.map(_forked_job, jobs)))
    finally:
        _FORKED = None
    for _, added in done.values():
        for memo, values in added.items():
            memos[memo].update(values)
    return {name: result for name, (result, _) in done.items()}


def _local_modules() -> dict:
    """This module, as "main", and every other module loaded from its directory, by its bare name (as runs record them)."""
    directory = Path(__file__).resolve().parent
    this = sys.modules[__name__]
    modules = {"main": this}
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if (module is not this and name not in ("__main__", "main") and path and Path(path).name != "__init__.py"
                and Path(path).resolve().parent == directory):
            modules[name.rpartition(".")[2]] = module
    return dict(sorted(modules.items()))


def _code_key() -> str:
    """SHA-256 of CODE_FILES, the code a validation run's scores come from, whichever modules the run loads."""
    directory, digest = Path(__file__).resolve().parent, hashlib.sha256()
    for name in CODE_FILES:
        if (directory / name).is_file():
            digest.update(name.encode() + (directory / name).read_bytes())
    return digest.hexdigest()


def _settings() -> dict[str, bool | int | float | str]:
    """Upper-case constants of plain types of _local_modules, by "module.NAME", which a run's scores depend on."""
    return {f"{name}.{key}": value for name, module in _local_modules().items() for key, value in vars(module).items()
            if key.isupper() and isinstance(value, (bool, int, float, str))}


def _molecule_records(
    train: pd.DataFrame, sources: np.ndarray, libraries: np.ndarray, ranks: dict[str, pd.Series]
) -> pd.DataFrame:
    """One record per scored source: its split, answer and library, and its reciprocal rank.

    Args:
        train: Every train spectrum, with "inchikey14".
        sources: _sources of every train spectrum.
        libraries: Library of every train spectrum.
        ranks: Each split's _validation_ranks, by split name.

    Returns:
        Columns "split", "molecule" (the source), "inchikey14" of its answer,
        "library" holding most of its spectra (the first by name on a tie)
        and "reciprocal_rank", in the order of `ranks`.
    """
    scored = np.concatenate([split_ranks.index.to_numpy() for split_ranks in ranks.values()])
    rows = np.flatnonzero(np.isin(sources, scored))
    spectra = pd.DataFrame({"molecule": sources[rows], "inchikey14": np.asarray(train["inchikey14"])[rows],
                            "library": np.asarray(libraries)[rows]})
    counts = spectra.groupby(["molecule", "library"]).size().rename("spectra").reset_index()
    library = counts.sort_values(["molecule", "spectra", "library"], ascending=[True, False, True]).drop_duplicates(
        "molecule").set_index("molecule")["library"]
    answer = spectra.groupby("molecule")["inchikey14"].first()
    return pd.concat([pd.DataFrame({
        "split": split, "molecule": split_ranks.index.to_numpy(dtype=np.int64),
        "inchikey14": answer.loc[split_ranks.index].to_numpy(), "library": library.loc[split_ranks.index].to_numpy(),
        "reciprocal_rank": split_ranks.to_numpy(dtype=float),
    }) for split, split_ranks in ranks.items()], ignore_index=True)


def _save_run(directory: Path, records: pd.DataFrame) -> None:
    """Saves a validation run's _molecule_records, with its scores, settings and code, to `directory`.

    molecules.parquet holds the records; run.json each split's MRR@25 (the
    mean of its reciprocal ranks), the CV's mean and standard deviation over
    folds as _validate logs them, the run's _settings and its _code_key.
    """
    directory.mkdir(parents=True, exist_ok=True)
    records.to_parquet(directory / "molecules.parquet", index=False)
    scores = records.groupby("split", sort=False)["reciprocal_rank"].mean()
    folds = scores[scores.index.str.startswith("fold")]
    if len(folds):
        scores = pd.concat([scores, pd.Series({"cv": np.mean(folds), "cv_std": np.std(folds)})])
    summary = {"created": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}", "code": _code_key(),
               "settings": _settings(), "scores": {split: float(score) for split, score in scores.items()}}
    (directory / "run.json").write_text(json.dumps(summary, indent=1) + "\n")


def _denovo_rules(data_dir: Path, sources: np.ndarray, holdout: np.ndarray, folds: list[np.ndarray],
                  test_like: np.ndarray):
    """denovo.learn's rules of every CV fold and the holdout (fold -1), the scored molecules' peaks read.

    formula_from_mass keeps the test-like sources apart as _splits does, in
    fold -1 with the holdout, so the holdout's rules guess them too.
    """
    from casmi26 import denovo
    from casmi26 import formula_from_mass as ffm

    scored = np.concatenate([holdout, test_like, *(fold_sources[:VALIDATION_MOLECULES] for fold_sources in folds)])
    return denovo.learn(data_dir, ffm._train_data(data_dir, sources), (*range(len(folds)), -1),
                        np.flatnonzero(np.isin(sources, scored)))


def _withheld_rules(data_dir: Path, sources: np.ndarray, withheld: np.ndarray, learned):
    """denovo.learn's holdout rules (fold -1) with the `withheld` sources kept apart too, so that none of their
    spectra, formulas or halves is learned from; `learned`'s peaks are read again, from their cache."""
    from casmi26 import denovo
    from casmi26 import formula_from_mass as ffm

    return denovo.learn(data_dir, ffm._train_data(data_dir, sources, apart=withheld), (-1,), learned.peaks.rows)


def _novel_of(learned, fold: int) -> Callable | None:
    """The de novo guesses of a fold's scored molecules, from their train rows, spectra and _vectors, and train's."""
    if learned is None:
        return None
    from casmi26 import denovo

    def novel(rows: np.ndarray, spectra: pd.DataFrame, queries: sparse.csr_matrix, row_vectors: RowVectors,
              extra: dict | None = None) -> dict:
        by_molecule = spectra.groupby("molecule_id", sort=False).indices
        return denovo.guesses(learned, fold, rows, queries, by_molecule, {source: source for source in by_molecule},
                              row_vectors, extra)
    return novel


def _train_sources(data_dir: Path, train: pd.DataFrame) -> np.ndarray:
    """_sources of every train spectrum.

    Takes data_dir rather than a RowVectors so that GlobalCache can hash its
    arguments; hashing the store's memory-mapped arrays would read them all.
    """
    libraries = pd.read_parquet(data_dir / "train.parquet", columns=["ingest_lib"], read_dictionary=["ingest_lib"])
    return _sources(train["inchikey14"], libraries["ingest_lib"], _train_vectors(data_dir))


def _cached_train_sources(data_dir: Path, train: pd.DataFrame) -> np.ndarray:
    """Version copy groups by their actual data, vectors, threshold and grouping implementation."""
    key = hashlib.sha256((
        _store_key(data_dir) + str(COPY_COSINE) + inspect.getsource(_sources) + inspect.getsource(_copies)
    ).encode()).hexdigest()
    directory = data_dir.parent / "cache/train_sources"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{key}.npy"
    if path.is_file():
        sources = np.load(path)
        if len(sources) == len(train):
            return sources
    console.log("Building source/copy groups in bounded batches")
    sources = _train_sources(data_dir, train)
    temporary = path.with_suffix(".tmp.npy")
    np.save(temporary, sources)
    temporary.replace(path)
    return sources


def _validate(data_dir: Path, train: pd.DataFrame, run_dir: Path | None = None) -> None:
    """Logs each CV fold's score, their mean, the holdout's and the test-like split's, and saves the run.

    Train is split by _sources, the holdout first. TEST_LIKE's sources are
    kept apart as a split of their own (TEST_LIKE_SPLIT), out of every
    library as the holdout is. Each fold is guessed from the other folds, and
    the holdout and the test-like split from all of them, so no score sees
    the spectra it guesses or copies of them. TEST_LIKE_NOVEL_SPLIT guesses
    the test-like molecules again with every source of theirs, in any
    library, kept out of the library and of the de novo rules too. Copy groups have a versioned
    array cache; the metric's RDKit calls are memoized in cache.csv. With
    FITTED_RANKER, a frozen offline policy is scored on the holdout and the
    test-like split only.
    VALIDATION_PROCESSES splits are scored at once, in forked processes.
    Every scored molecule's reciprocal rank is saved by _save_run to
    `run_dir`, by default a new directory of RUNS_DIR named by the time and
    the code, for scripts/validation/compare_runs.py to test one run against another.
    """
    from cache import GlobalCache  # local only, and gitignored as in the polymer prediction project

    global ANALOG_CACHE, CANDIDATES, FPNET_CACHE, FPNET_EXTRA, FPNET_FRAGMENT_UNTIL, METRIC_DISTINCT, \
        PUBCHEM_FPNET_UNTIL, SIMULATOR_CACHE, SIMULATORS, SPEC2MOL_POOL, SPEC2MOL_TIER, _QUERY_PEAKS, _UNTRAINED, \
        _EXTERNAL_FROM, _FPNET_KEYED_FROM
    ANALOG_CACHE = data_dir.parent / "cache" / "analogs"
    FPNET_CACHE = data_dir.parent / "cache" / "fpnet"
    METRIC_DISTINCT = VALIDATION_DISTINCT  # monotone by construction, and minutes of tautomer canonicalization here
    FPNET_EXTRA = FPNET_EXTRA if VALIDATION_ALL_MODELS else ()  # they were trained on every train molecule, so they would
    # read answers they saw
    if VALIDATION_SIMULATORS:
        SIMULATOR_CACHE = data_dir.parent / "cache" / "simulated" / SIMULATOR_CACHE_FILE
    else:
        SIMULATORS = ()  # hours of a GPU for every split
    requested = set(VALIDATION_SPLITS.split("|"))
    registered = {name: spec for name, spec in _registry()["sets"].items() if not spec.get("built_in")}
    set_splits = {split for spec in registered.values() for split in spec["splits"]}
    if not VALIDATION_SPLITS or not requested <= {
            TEST_LIKE_SPLIT, TEST_LIKE_NOVEL_SPLIT, TEST_LIKE_OUTSIDE_SPLIT, TEST_LIKE_LOWDOC_SPLIT, *set_splits}:
        SPEC2MOL_POOL = SPEC2MOL_TIER = 0.0  # SPEC2MOL was trained on 95% of train's structures, the panel's held out
    PUBCHEM_FPNET_UNTIL = None  # every split's molecules get the tier's list, however long validation runs
    FPNET_FRAGMENT_UNTIL = None  # and their pool lists' fragment scores
    if CANDIDATE_DUMP and VALIDATION_PROCESSES > 1:
        raise ValueError("CANDIDATE_DUMP collects in this process: set VALIDATION_PROCESSES to 1")
    CANDIDATES = [] if CANDIDATE_DUMP else None
    cache = GlobalCache()
    memos = {name: cache.cache.setdefault(name, {}) for name in METRIC_MEMOS}
    row_vectors = _train_vectors(data_dir)
    sources = _cached_train_sources(data_dir, train)
    libraries = pd.read_parquet(data_dir / "train.parquet", columns=["ingest_lib"],
                                read_dictionary=["ingest_lib"])["ingest_lib"].to_numpy()
    test_like = _test_like(sources, libraries)
    holdout, folds = _splits(sources, np.random.default_rng(SEED), apart=test_like)
    console.log(f"Held out {len(holdout):,} of {sources.max() + 1:,} sources and the {len(test_like):,} of "
                f"{TEST_LIKE}; {len(folds)} folds hold the rest")
    natural = []
    if NATURAL_MOLECULES:
        meta = pd.read_parquet(_dataset_dir(*FPNET_POOL) / "pool_meta.parquet", columns=["key", "src"])
        natural = _natural_sources(train["inchikey14"].to_numpy(), sources, folds,
                                   set(meta.loc[meta["src"].isin([2, 3]), "key"]), VALIDATION_MOLECULES,
                                   NATURAL_MOLECULES, NATURAL_SKIP)
    chosen_sets = {}  # each registered set a requested split reads: its sources and the rows they are guessed from
    external_peaks, external = None, np.empty(0, np.int64)  # a set's own spectra, past train's rows
    train_rows = len(train)
    _FPNET_KEYED_FROM = train_rows  # rows past train's own are numbered by what a run appends: key their logits by molecule
    if requested & set_splits:
        adducts = pd.read_parquet(data_dir / "train.parquet", columns=["adduct"])["adduct"].to_numpy()
        units = pd.read_parquet(data_dir / "train.parquet", columns=["collision_energy_orig_units"])[
            "collision_energy_orig_units"].astype(str).to_numpy()
        frames = {name: pd.read_parquet(_set_file(spec)) for name, spec in registered.items()
                  if spec.get("file") and set(spec["splits"]) & requested}
        if frames:
            train, sources, libraries, row_vectors, adducts, external_peaks = _with_external(
                train, sources, libraries, row_vectors, adducts, list(frames.values()))
            units = _joined_column(units, list(frames.values()), "collision_energy_orig_units")
            external = np.unique(sources[train_rows:])
            _UNTRAINED = set(np.asarray(train["inchikey14"][train_rows:]).astype(str)) \
                - set(pd.read_parquet(_dataset_dir(*FPNET_FOLDS[:2]) / FPNET_FOLDS[2], columns=["inchikey14"])["inchikey14"])
        lengths = {"train": len(train), "sources": len(sources), "libraries": len(libraries), "adducts": len(adducts),
                   "units": len(units)}
        if len(set(lengths.values())) != 1:  # every per-row array must follow train's rows, appended ones too
            raise ValueError(f"per-row arrays out of step with train: {lengths}")
        answers = train["inchikey14"].to_numpy()
        panel_keys = set(np.asarray(answers).astype(str)[np.isin(sources, test_like)])
        for name, spec in registered.items():
            if set(spec["splits"]) & requested:
                own = np.setdiff1d(sources, external) if spec.get("file") else \
                    np.setdiff1d(sources, test_like) if spec.get("from") == "@panel" else None  # only those are read
                molecules = set(frames[name]["inchikey14"].astype(str)) if spec.get("file") \
                    else _set_molecules(spec["molecules"], panel_keys)
                chosen_sets[name] = _set_sources(answers, sources, adducts, molecules, own if own is not None else
                                                 test_like if spec.get("skip") == "@panel" else None,
                                                 spec.get("spectra", 16),
                                                 np.isin(units, KNOWN_ENERGY) if spec.get("energy_known") else None)
                console.log(f"Set {name}: {len(chosen_sets[name][0]):,} molecules, "
                            f"{int(chosen_sets[name][1].sum()):,} spectra")
    library_sources = np.empty(0, np.int64)  # EXTERNAL_LIBRARY's sources: in every split's library, none withheld, as
    if EXTERNAL_LIBRARY:  # the submission matches them (EXTERNAL_FIRST's lead); validation once lacked them (the 7 Dec audit)
        base = len(train)
        train, sources, libraries, row_vectors, _, _ = _with_external(
            train, sources, libraries, row_vectors, np.asarray(train["adduct"].astype(str)), [_external_library()])
        library_sources = np.unique(sources[base:])
        _EXTERNAL_FROM = base
        console.log(f"External library: {len(train) - base:,} spectra of {len(library_sources):,} structures")
    policy, model = _ranking_policy(data_dir) if FITTED_RANKER else ({}, None)
    if ANALOGS and ANALOG_TIES == "prior":
        _train_morgan(train)  # once, before the splits fork
    if PUBCHEM:
        _pubchem_parts(_pubchem_dir())  # once, before the splits fork
    if FPNET:  # the guessed spectra's peaks in one pass over train, before the splits fork
        guessed = np.concatenate([holdout, test_like, *(fold_sources[:VALIDATION_MOLECULES] for fold_sources in folds),
                                  *natural, *(picked for picked, _ in chosen_sets.values())])
        _QUERY_PEAKS = _query_peaks(data_dir / "train.parquet", np.flatnonzero(np.isin(sources[:train_rows], guessed)),
                                    [*FPNET_COLUMNS, *SIMULATOR_COLUMNS] if VALIDATION_SIMULATORS else None)
        if external_peaks is not None:
            _QUERY_PEAKS = pd.concat([_QUERY_PEAKS, external_peaks])
        _pool()
        if VALIDATION_LOGITS_ONLY:
            _cache_logits(train, sources, holdout, test_like, folds, natural)
            return
    learned = _denovo_rules(data_dir, sources, holdout, folds, test_like) if DENOVO and not FITTED_RANKER else None
    identities = _identities(train["inchikey14"])
    withheld = np.setdiff1d(_sources_of_molecules(sources, identities, test_like), library_sources)
    learned_withheld = _withheld_rules(data_dir, sources, withheld, learned) if learned is not None else None
    apart = np.concatenate([holdout, test_like, external])  # in no split's library
    policy_path = Path(os.environ.get("RERANKER_POLICY", data_dir.parent / "cache/reranker/policy.json"))
    jobs = {}
    with ChemistryCache(policy_path.parent / "chemistry.sqlite") if FITTED_RANKER else nullcontext() as chemistry_cache:
        if policy:
            # The saved model was fitted on development folds; scoring it on those folds would leak labels.
            console.log(f"Frozen policy; development results are in the offline training report. "
                        f"Selected CV MRR@25: {policy.get('selected_cv_mrr', 'see report')}")
        else:
            for fold, fold_sources in enumerate(folds, 1):
                held_out, scored = np.concatenate([apart, fold_sources]), fold_sources[:VALIDATION_MOLECULES]
                jobs[f"fold{fold}"] = partial(_validation_ranks, train, sources, held_out, scored, row_vectors, memos,
                                              chemistry_cache=chemistry_cache, novel_of=_novel_of(learned, fold - 1),
                                              label=f"fold{fold}")
                if len(natural) and len(natural[fold - 1]):
                    jobs[f"natural{fold}"] = partial(_validation_ranks, train, sources, held_out, natural[fold - 1],
                                                     row_vectors, memos, chemistry_cache=chemistry_cache,
                                                     novel_of=_novel_of(learned, fold - 1), label=f"natural{fold}")
        for split, scored in (("holdout", holdout), (TEST_LIKE_SPLIT, test_like)):
            jobs[split] = partial(_validation_ranks, train, sources, apart, scored, row_vectors, memos,
                                  policy=policy, model=model, chemistry_cache=chemistry_cache,
                                  novel_of=_novel_of(learned, -1), label=split)
        jobs[TEST_LIKE_NOVEL_SPLIT] = partial(_validation_ranks, train, sources, np.concatenate([apart, withheld]),
                                              test_like, row_vectors, memos, policy=policy, model=model,
                                              chemistry_cache=chemistry_cache,
                                              novel_of=_novel_of(learned_withheld, -1), label=TEST_LIKE_NOVEL_SPLIT)
        jobs[TEST_LIKE_OUTSIDE_SPLIT] = partial(_validation_ranks, train, sources, np.concatenate([apart, withheld]),
                                                test_like, row_vectors, memos, policy=policy, model=model,
                                                chemistry_cache=chemistry_cache,
                                                novel_of=_novel_of(learned_withheld, -1),
                                                label=TEST_LIKE_OUTSIDE_SPLIT, outside=True)
        jobs[TEST_LIKE_LOWDOC_SPLIT] = partial(_validation_ranks, train, sources, np.concatenate([apart, withheld]),
                                               test_like, row_vectors, memos, policy=policy, model=model,
                                               chemistry_cache=chemistry_cache, novel_of=_novel_of(learned_withheld, -1),
                                               label=TEST_LIKE_LOWDOC_SPLIT, lowdoc=True)
        own_rows = ~np.isin(sources, library_sources)  # a record split's other sources are train's, as before
        molecule_of = pd.Series(identities[own_rows]).groupby(sources[own_rows]).first() if chosen_sets else None
        for name, (picked, rows_of_set) in chosen_sets.items():
            everything = np.setdiff1d(_sources_of_molecules(sources, identities, picked), library_sources)
            for split, condition in registered[name]["splits"].items():
                reach, as_outside, as_lowdoc = VERIFICATION_CONDITIONS[condition]
                scored = picked if reach == "molecule" else \
                    picked[molecule_of.map(molecule_of.value_counts()).loc[picked].to_numpy() > 1]  # with another source
                jobs[split] = partial(_set_ranks, registered[name].get("settings", {}), train, sources,
                                      np.concatenate([apart, everything if reach == "molecule" else picked]), scored,
                                      row_vectors, memos, chemistry_cache=chemistry_cache, label=split,
                                      outside=as_outside, lowdoc=as_lowdoc, only=rows_of_set)
        if VALIDATION_SPLITS:
            jobs = {split: job for split, job in jobs.items() if split in VALIDATION_SPLITS.split("|")}
        # A forked process cannot share the chemistry cache's SQLite connection.
        ranks = _run_jobs(jobs, memos, VALIDATION_PROCESSES if chemistry_cache is None else 1)
    scores = [split_ranks.mean() for split, split_ranks in ranks.items() if split.startswith("fold")]
    for fold, score in enumerate(scores, 1):
        console.log(f"Fold {fold}/{len(folds)} MRR@25: {score:.4f}")
    if scores:
        console.log(f"CV MRR@25: {np.mean(scores):.4f} ± {np.std(scores):.4f}")
    for split, label in (("holdout", "Holdout"), (TEST_LIKE_SPLIT, TEST_LIKE),
                         (TEST_LIKE_NOVEL_SPLIT, f"{TEST_LIKE}, none in train"),
                         (TEST_LIKE_OUTSIDE_SPLIT, f"{TEST_LIKE}, none in train or the pool, poorly documented"),
                         (TEST_LIKE_LOWDOC_SPLIT, f"{TEST_LIKE}, none in train, poorly documented"),
                         *((split, f"Set {name}, {split}") for name in chosen_sets
                           for split in registered[name]["splits"])):
        if split in ranks:
            console.log(f"{label} MRR@25: {ranks[split].mean():.4f}")
    fresh = [split_ranks for split, split_ranks in ranks.items() if split.startswith("natural")]
    if fresh:
        console.log(f"Further natural products of the CV folds MRR@25: {pd.concat(fresh).mean():.4f}")
    cache.save()
    run_dir = run_dir or RUNS_DIR / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{_code_key()[:8]}"
    _save_run(run_dir, _molecule_records(train, sources, libraries, ranks))
    if CANDIDATES is not None:
        pd.DataFrame(CANDIDATES).to_parquet(run_dir / "candidates.parquet", index=False)
    console.log(f"Saved every scored molecule's reciprocal rank to {run_dir}")


def _cache_logits(train: pd.DataFrame, sources: np.ndarray, holdout: np.ndarray, test_like: np.ndarray,
                  folds: list[np.ndarray], natural: list[np.ndarray]) -> None:
    """FPNet's logits of every molecule _validate would score (VALIDATION_SPLITS' only, if set), into FPNET_CACHE,
    each split's molecules read as _validation_ranks reads them, so that its run finds them there."""
    splits = {"holdout": holdout, TEST_LIKE_SPLIT: test_like}
    splits |= {f"fold{fold}": fold_sources[:VALIDATION_MOLECULES] for fold, fold_sources in enumerate(folds, 1)}
    splits |= {f"natural{fold}": chosen for fold, chosen in enumerate(natural, 1) if len(chosen)}
    for split, scored in splits.items():
        if VALIDATION_SPLITS and split not in VALIDATION_SPLITS.split("|"):
            continue
        rows = np.flatnonzero(np.isin(sources, scored))
        spectra = train.iloc[rows].assign(molecule_id=sources[rows])
        _fpnet_logits(_QUERY_PEAKS.loc[rows].assign(molecule_id=sources[rows]), _fpnet_folds(spectra))
        _stage(f"Cached FPNet's logits of {split}'s {len(scored):,} molecules")


def main() -> None:
    """Writes SUBMISSION_PATH on Kaggle; locally, scores a holdout and CV folds of train instead."""
    data_dir = _data_dir()
    console.log(f"Reading data from {data_dir}")
    train = pd.read_parquet(data_dir / "train.parquet", columns=TRAIN_COLUMNS, read_dictionary=CATEGORICAL_COLUMNS)
    if KAGGLE_INPUT.is_dir():
        _submit(data_dir, train)
    else:
        _validate(data_dir, train)


if __name__ == "__main__":
    main()
