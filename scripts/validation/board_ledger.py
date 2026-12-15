#!/usr/bin/env python3
"""Every own-pipeline version with a board reading, in the order it was submitted, with the settings that reproduce its
ranking in validation on the working tree's code (ea67ee0 with every experimental switch off).

The versions differ by constants: docs/verification-v2.md lists how each was read from its commit. The harness never
runs full1 (it saw every answer), so a version's ranking here is its ranking without full1, and a change is compared
with the board within one full1 lineage. Readings before 2db0e5f ran under time guards, so a cut stage may lower them
(`guarded`); 8150356 and e3b3b41 are one ranking read twice, 0.316 and 0.305.
"""
SIMULATED = {"VALIDATION_SIMULATORS": True, "SIMULATOR_CACHED_ONLY": True}
PRE_ILV3 = {"MATCHED_TIER_OUTSIDE": False, "TIER_NP_PRIOR": 0.0, "SPEC2MOL_TIER": 1.0, "MATCHED_TIER_WEIGHT": None,
            "PUBCHEM_FPNET_POP": 0.15}  # main's defaults until ilv3 shipped (8 Nov): every label below was read on them
PRE_MBAND = {"MASS_BAND": None}  # and until the mass band shipped, the same day
PRE_ISOR = {"ISOMER_RANKER": None}  # and until the ranker within formulas shipped (9 Nov): every label but its own
PRE_LOT = {"POOL_LOTUS": 0.0}  # and until the LOTUS prior shipped (9 Nov): every label but its own
PRE_EXT = {"EXTERNAL_LIBRARY": (), "EXTERNAL_FIRST": None, "EXTERNAL_CONFLICTS": None}  # and until external spectra
# shipped (9 Nov): every label but its own
OLD = {"FRAGMENT_WINDOW": 40, "SIMULATOR_SCALE": 0.5}  # a388f00's window and weights
UNMATCHED = {"POOL_DOC_UNMATCHED_SCALE": 0.0, "UNMATCHED_DOCMIX": True}
RANKER = "turhantas/casmi26-pool-ranker/pool_ranker.txt"
C56 = (1.8047, 0.0033, 0.5066, -2.4426, -1.5228, -2.9152, -1.0108, 0.6576)  # c56fa12's FPNET_LEARNED
L1 = (1.1344, -0.1665, 0.3389, -1.336, -0.7434, -2.1493, -0.2734, 0.917)  # 8150356's
L6 = (0.9477, -0.1503, 0.3488, -1.2634, -0.7293, -1.9688, -0.2287, 0.9103)  # 8ffcc8d's

B0 = {"SPEC2MOL_POOL": 0.0, "SPEC2MOL_TIER": 0.0, "FRAGMENT_WINDOW": 40}  # 41c7820's ranking
VIEWS = {**B0, "FPNET_LEARNED": C56, "FPNET_SUPPORT": 0.0, "FPNET_FRAGMENT": 0.0, "ANALOG_SIMILARITY": "plain"}  # 64bc6fe
TIER = {**VIEWS, "FPNET_SINGLE_VIEWS": False}  # 174cb94
FRAG = {**TIER, "PUBCHEM_FPNET": False}  # ce514d1
LEARNED = {**FRAG, "FRAGMENT_RERANK": 0.0}  # c56fa12
FIVE = {**LEARNED, "FPNET_LEARNED": None, "FPNET_WEIGHT": 2.0, "PUBCHEM_BELOW": 0.7}  # 1d688bf

VERSIONS = [  # (label, submission, day, board, settings), in submission order; a board of None is not a reading
    ("lib", 56749442, "10-01", 0.154, {"PUBCHEM": False, "FPNET": False}),  # library matches alone (2233271)
    ("doc", 57746785, "10-28", 0.193, {"FPNET": False, "SPEC2MOL_POOL": 0.0, "SPEC2MOL_TIER": 0.0, "PUBCHEM_FPNET": False,
                                       "FRAGMENT_RERANK": 0.0, "PUBCHEM_BELOW": 0.7, "PUBCHEM_SEEN_PENALTY": 0.0}),
    ("w1", 57750961, "10-28", 0.254, {**FIVE, "FPNET_WEIGHT": 1.0}),  # read by the five here, by one model then
    ("five", 57760389, "10-29", 0.276, FIVE),
    ("learned", 57762612, "10-29", 0.291, LEARNED),
    ("frag", 57767180, "10-29", 0.302, FRAG),
    ("tier", 57767967, "10-29", 0.302, TIER),
    ("views", 57771085, "10-29", 0.315, VIEWS),
    ("tierled", 57786363, "10-30", 0.301, {**VIEWS, "FPNET_RANKER": RANKER, "FPNET_WEIGHT": 1.0,
                                           "PUBCHEM_FPNET_WEIGHT": 16.0, "PUBCHEM_FPNET_POP": 1.0}),
    ("gbm", 57787151, "10-30", 0.298, {**VIEWS, "FPNET_RANKER": RANKER, "PUBCHEM_FPNET_POP": 0.5}),
    ("l1", 57788939, "10-30", 0.3105, {**B0, "FPNET_LEARNED": L1, "FPNET_SUPPORT": 0.5839, "FPNET_FRAGMENT": 0.0,
                                       "ANALOG_SIMILARITY": "plain"}),  # 57788939 0.316 and 57791050 0.305
    ("l6", 57793191, "10-30", 0.302, {**B0, "FPNET_LEARNED": L6, "FPNET_SUPPORT": 0.5227, "FPNET_FRAGMENT": 0.7299,
                                      "ANALOG_SIMILARITY": "plain"}),  # 57820167 read 0.302 too
    ("as", 57909048, "10-31", 0.318, B0),  # 57831909 0.319, 57833241 0.318, and guards off 57909048 0.318
    ("b4", 57911163, "11-02", 0.332, {"FRAGMENT_WINDOW": 40}),
]
LAST_GUARDED = "l6"  # the versions up to here ran under time guards
PROBES = [("probe1", 57966469, "11-04", 0.093, {
    **SIMULATED, **UNMATCHED, "UNMATCHED_TIER_OUTSIDE": True, "MATCHED_TIER_OUTSIDE": True, "UNMATCHED_TIER_WEIGHT": 1.0,
    "MATCHED_TIER_WEIGHT": 1.0, "TIER_NP_PRIOR": 2.0, "SPEC2MOL_TIER": 2.0, "PUBCHEM_FPNET_POP": 0.0, "FPNET_WEIGHT": 0.0,
    "DOCUMENTED_WEIGHT": 0.0, "UNMATCHED_DOCUMENTED_WEIGHT": 0.0, "FRAGMENT_WINDOW": 25, "SIMULATOR_SCALE": 0.5})]

SIMULATED_VERSIONS = {  # rankings without full1 of the versions read with full1: changes only
    "b2on0": {**SIMULATED, **OLD, "SPEC2MOL_POOL": 0.0, "SPEC2MOL_TIER": 0.0},
    "b2on4": {**SIMULATED, **OLD},
    "sim1w40": {**SIMULATED, "FRAGMENT_WINDOW": 40},
    "sim1w60": {**SIMULATED},
    "a2unmt": {**SIMULATED, **OLD, **UNMATCHED, "UNMATCHED_TIER_WEIGHT": 4.0},
}
CANDIDATES = {  # never read on the board; verdicts, not tests
    "sim05w60": {**SIMULATED, "SIMULATOR_SCALE": 0.5},  # simulator weight re-judged on the baseline, sim1w60
    "sim2w60": {**SIMULATED, "SIMULATOR_SCALE": 2.0},
    "w80": {**SIMULATED, "FRAGMENT_WINDOW": 80},
    "pd05w60": {**SIMULATED, "POOL_DOCUMENTATION_SCALE": 0.5},
    "pd0w60": {**SIMULATED, "POOL_DOCUMENTATION_SCALE": 0.0},
    "a5w60": {**SIMULATED, **UNMATCHED, "POOL_NP_UNMATCHED": 1.0, "UNMATCHED_TIER_WEIGHT": 3.99, "UNMATCHED_TIER_OUTSIDE": True,
              "MATCHED_TIER_OUTSIDE": True, "TIER_NP_PRIOR": 2.0, "SPEC2MOL_TIER": 2.0, "PUBCHEM_FPNET_WEIGHT": 3.99,
              "PUBCHEM_FPNET_POP": 0.0},  # casmi26-own-a5lam1w60 v1, armed since 4 Nov: the outside interleave on ea67ee0
    "ilv3": {**SIMULATED, "MATCHED_TIER_OUTSIDE": True, "TIER_NP_PRIOR": 2.0, "SPEC2MOL_TIER": 2.0,
             "MATCHED_TIER_WEIGHT": 3.0, "PUBCHEM_FPNET_POP": 0.0},
}
FOUR = tuple(f"fpnet_fold{fold}.pt" for fold in range(4))
EXTRA_FOLD = {**SIMULATED, "VALIDATION_ALL_MODELS": True, "FPNET_CHECKPOINTS": FOUR,
              "FPNET_EXTRA": (("dmitriigluzdov", "casmi26-fold-safe-fpnet", "fpnet_fold4.pt"),)}  # on the panel, which all five held out
EXTRA_WEIGHTS = {f"xw{round(weight * 100):03d}": {**EXTRA_FOLD, "FPNET_EXTRA_WEIGHT": weight} for weight in (0.0, 0.2, 0.5, 1.0)}  # fold 4
# in full1's place: a fair reading of how far to weigh an extra FPNet, not of full1's extra data. xw020 is the five's equal mean, a control
EXTRA_SPLITS = "np|novel|lowdoc|nplow|outside|pother"
TWIN = {"NEURAL_TWIN": ("turhantas", "casmi26-neural-twin", "best.pt")}  # scripts/neural_twin.py's model of the neural recipe
TWINNED = {  # neural changes read through the twin, on the splits it never saw: the recipe, not sanpier's weights
    "neu05": {**SIMULATED, "NEURAL_ISOMERS": 0.5, **TWIN},  # on the baseline
    "neub2": {**SIMULATED_VERSIONS["b2on4"], "NEURAL_ISOMERS": 0.5, **TWIN},  # 57965183 read +0.004 with sanpier's model
    "neuas": {**B0, "NEURAL": True, **TWIN},  # 57909638 read -0.006 with sanpier's model
}
TWIN_SPLITS = "np|novel|lowdoc|nplow|outside|pother|dnovel|doutside|drecord|srecord|snovel"  # none of whose molecules it saw
LEFTOVERS = {  # 4 Nov's experiments, rejected by the old harness or never judged, on sim1w60 with the switch at the value tried
    "lib15": {**SIMULATED, "POOL_LIBRARY_SCALE": 1.5},  # library weights: a molecule with a strong record loses 0.28 of MRR
    "conf1": {**SIMULATED, "POOL_CONFIDENT_EXTRA": 1.0},  # the same lead, at cosine 0.7+ alone
    "npu1": {**SIMULATED, "POOL_NP_UNMATCHED": 1.0},  # natural-product bonus, unmatched molecules
    "npm1": {**SIMULATED, "POOL_NP_MATCHED": 1.0},  # and matched ones
    "nodoc1": {**SIMULATED, "POOL_NODOC_WEIGHT": 1.0},  # a second pool list without documentation
    "tfrag": {**SIMULATED, "TIER_FRAGMENT": 0.7},  # fragments on the tier's best 100
}
GATES = {  # 4 Nov's per-molecule gates, which only outside-only tier lists have: against a5w60. Both read flat on replays (docs/own-beams.md)
    "a5gate": {**CANDIDATES["a5w60"], "S2M_TOP_GATE": 0.03},  # tier first where spec2mol prefers its best, at the replay's best gate
    "a5margin": {**CANDIDATES["a5w60"], "UNMATCHED_TIER_WEIGHT": 4.0, "PUBCHEM_FPNET_WEIGHT": 2.0, "UNMATCHED_TIER_MARGIN": 0.0},
}
COMPOSITION = {  # the lists a composition probe submits: the board reads a class's share times the list's MRR on it
    "probeT": {**SIMULATED, "POOL_ONLY": "library", "DOCUMENTED_WEIGHT": 0.0, "PUBCHEM_FPNET_WEIGHT": 0.0},
    "probeC": {**SIMULATED, "POOL_ONLY": "unlisted", "DOCUMENTED_WEIGHT": 0.0, "PUBCHEM_FPNET_WEIGHT": 0.0},
}
STRONG = {"VALIDATION_ALL_MODELS": True}  # the same rankings with the unfair upper bracket of FPNet's evidence
BRACKET = {"b4s": {"FRAGMENT_WINDOW": 40, **STRONG}, "b2on4s": {**SIMULATED_VERSIONS["b2on4"], **STRONG},
           "sim1w40s": {**SIMULATED_VERSIONS["sim1w40"], **STRONG}, "sim1w60s": {**SIMULATED, **STRONG},
           "ilv3s": {**CANDIDATES["ilv3"], **STRONG}}
COMPOSITION_READINGS = {"probeT": 0.152, "probeC": 0.242, "probe1": 0.093}  # 58007076, 58008259, 57966469
SETTINGS = {**{label: settings for label, _, _, _, settings in VERSIONS + PROBES}, **SIMULATED_VERSIONS, **CANDIDATES,
            **TWINNED, **LEFTOVERS, **GATES, **EXTRA_WEIGHTS, **COMPOSITION, **BRACKET}

CHANGES = [  # (candidate, base, board change, its readings), the same full1 lineage on each side, in submission order
    ("b4", "as", +0.014, "57911163 0.332 on 57909048 0.318, no full1"),
    ("b4", "as", +0.009, "57944376 0.353 on 57910822 0.344, with full1"),
    ("b2on0", "as", +0.030, "57944705 0.374 on 57910822 0.344, with full1"),
    ("b2on4", "b4", +0.023, "57946661 0.376 on 57944376 0.353, with full1"),
    ("a2unmt", "b2on4", +0.002, "57963616 0.378 on 57946661 0.376, with full1"),
    ("sim1w40", "b2on4", +0.017, "57964734 0.393 on 57946661 0.376, with full1"),
    ("sim1w60", "sim1w40", +0.009, "57967663 0.402 on 57964734 0.393, with full1"),
    ("pd0w60", "sim1w60", -0.049, "58025489 0.353 on 57967663 0.402, with full1, predicted before it was submitted"),
    ("sim2w60", "sim1w60", -0.027, "58029897 0.375 on 57967663 0.402, with full1, predicted before it was submitted"),
    ("pd05w60", "pd0w60", +0.022, "58037752 0.375 on 58025489 0.353, with full1, predicted before it was submitted, a claim of gain"),
    ("ilv3", "sim1w60", +0.017, "58098535 0.419 on 57967663 0.402, with full1, predicted before it was submitted, a claim of gain"),
    ("mband", "ilv3", +0.001, "58118377 0.420 on 58098535 0.419, with full1, predicted before it was submitted, a claim of gain"),
    ("isor", "mband", -0.027, "58155778 0.393 on 58118377 0.420, with full1, predicted before it was submitted, a claim of gain"),
    ("sim04", "mband", -0.029, "58159871 0.391 on 58118377 0.420, with full1, a TEST predicted before it was submitted: below 0.416 leans to timsTOF"),
    ("lot3", "mband", -0.002, "58164739 0.418 on 58118377 0.420, with full1, predicted before it was submitted: at or above 0.416 it stays"),
    ("ext5", "lot3", 0.000, "58173536 0.418 on 58164739 0.418, with full1, predicted before it was submitted: at or above 0.414 it stays"),
]
BLIND = {  # readings no fair harness can grade, and why
    "57910822 full1 (+0.026)": "full1 saw every answer",
    "57945324 FPNet A and B (-0.009)": "they saw every answer",
    "57946286 full1 alone (-0.002)": "full1 saw every answer",
    "57909638 neural reorder (-0.006)": "sanpier's model saw every answer",
    "57965183 neural isomers (+0.004)": "sanpier's model saw every answer",
}


SETTINGS = {label: {**PRE_ILV3, **PRE_MBAND, **settings} for label, settings in SETTINGS.items()}  # read on the old defaults, so they
# pin them; a label added after ilv3 shipped goes after this line and stands on the new defaults

MASS_BANDS = {"ESI-QFT": [-2.8, 2.83], "ESI-QTOF": [-2.89, 2.77], "ESI-TOF": [-8.04, 2.05], "Flow-injection QqQ/MS": [-2.29, 2.22], "Hybrid FT": [-3.87, 4.01], "Ion Trap": [-21.63, 19.21], "LC-ESI-ITFT": [-2.38, 3.9], "LC-ESI-QFT": [-2.28, 3.74], "LC-ESI-QQ": [-3.86, 2.57], "LC-ESI-QQQ": [-4.6, 2.13], "LC-ESI-QTOF": [-4.26, 4.92], "LC-ESI-TOF": [-12.85, 15.72], "Linear Ion Trap": [-31.6, 17.49], "Maxis II HD Q-TOF Bruker": [-3.26, 4.21], "Orbitrap": [-4.36, 5.03], "QQQ": [-18.7, 13.17], "QTOF": [-13.18, 22.24], "ToF": [-6.93, 3.89], "iontrap": [-3.32, 3.08], "orbitrap": [-3.32, 3.22], "qToF": [-5.31, 5.15], "qTof": [-8.85, 6.71], "qtof": [-2.8, 2.11], "timsTOF": [-5.0, 2.0]}  # each instrument's 5th to 95th percentile of answers' mass error in train, 2 ppm wider, timsTOF the test's (scripts/studies/mass_band.py)
SETTINGS["mband"] = {**SIMULATED, "MASS_BAND": MASS_BANDS}  # after ilv3 shipped: on its defaults
SETTINGS["tw10"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "TIER_WINDOW": 10}  # the tier's 10 best into the simulators' window
SETTINGS["nrr"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "NEURAL": True, **TWIN}  # the neural model by reciprocal rank, via the twin
SETTINGS["niso"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "NEURAL_ISOMERS": 0.5, **TWIN}  # its scores of a formula's members
SETTINGS["dump"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "CANDIDATE_DUMP": True}  # the shipped ranking, its candidates kept with their features
SETTINGS["s2r1k"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "SPEC2MOL_TIER_ROWS": 1000}  # spec2mol rescores the tier's best 1,000, not 300
SETTINGS["s2r3k"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "SPEC2MOL_TIER_ROWS": 3000}  # and 3,000: the rest are left out of the tier
SETTINGS["lot1"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "POOL_LOTUS": 0.1}  # LOTUS references in the pool's score
SETTINGS["lot3"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "POOL_LOTUS": 0.3}
SETTINGS["dumpw"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "CANDIDATE_DUMP": True, "CANDIDATE_DEPTH": 301}  # with the windows' simulator scores
SETTINGS["sim04"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "SIMULATOR_SCALE": 0.4}  # the simulators at 0.4 of their weights
ISOMER_WEIGHTS = (1.1005, 0.6078, 0.4318, 0.1212, 0.7116, -0.0696, 0.3073, 0.1019)  # scripts/studies/isomer_joint.py over four set families
SETTINGS["iso1"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "ISOMER_COMBINER": ISOMER_WEIGHTS}  # the learned re-rank within formulas
ISOMER_MODEL = ("turhantas", "casmi26-isomer-ranker", "isomer_ranker.txt")  # scripts/studies/isomer_gbm.py over five set families
SETTINGS["isor"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "ISOMER_RANKER": ISOMER_MODEL}  # the learned re-rank within formulas

SETTINGS = {label: {**PRE_ISOR, **settings} for label, settings in SETTINGS.items()}  # read without the ranker, but its own;
# a label added after the ranker shipped goes after this line and stands on the new defaults
SETTINGS["dumpf"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "ISOMER_RANKER": None, "CANDIDATE_DUMP": True, "CANDIDATE_DEPTH": 302}  # windows with fragment scores
EXTLIB = (("takumuhata", "casmi26-extlib"),)  # 200,724 public Orbitrap spectra outside train (main.EXTERNAL_LIBRARY)
SETTINGS["ext1"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "ISOMER_RANKER": None, "EXTERNAL_LIBRARY": EXTLIB,
                   "EXTERNAL_PPM": None, "EXTERNAL_SEPARATE": False}  # their spectra in the library, every one, as first read
CONFLICTS = ("turhantas", "casmi26-external-conflicts", "external_conflicts.parquet")  # 136 copies of train under another structure
SETTINGS["ext2"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "ISOMER_RANKER": None, "EXTERNAL_LIBRARY": EXTLIB, "EXTERNAL_PPM": 20.0,
                   "EXTERNAL_CONFLICTS": CONFLICTS, "EXTERNAL_HELD": True, "EXTERNAL_SEPARATE": False}  # the same, less
# records whose precursor or copy
# contradicts their label; its structures read as held, as it was first read
SETTINGS["ext3"] = {**SETTINGS["ext2"], "EXTERNAL_HELD": False}  # its spectra only add matches: no penalty reads them as held

SETTINGS = {label: {**PRE_LOT, **settings} for label, settings in SETTINGS.items()}  # read without the LOTUS prior, but its own;
# a label added after it shipped (9 Nov, 58164739) goes after this line and stands on the new defaults
EXTERNAL = {"EXTERNAL_LIBRARY": EXTLIB, "EXTERNAL_PPM": 20.0, "EXTERNAL_CONFLICTS": CONFLICTS, "EXTERNAL_HELD": False}
SETTINGS["ext4"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, **EXTERNAL, "EXTERNAL_FIRST": 0.8}  # on lot3: an external-only
# match of cosine 0.8 or more leads the guesses
SETTINGS["ext5"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, **EXTERNAL, "EXTERNAL_FIRST": 0.9}  # and of 0.9 or more
SETTINGS["ext6"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, **EXTERNAL, "EXTERNAL_FIRST": 0.9, "EXTERNAL_OVER_TRAIN": 0.0}  # and
# only where it beats the molecule's best train match

SETTINGS = {label: {**PRE_EXT, **settings} for label, settings in SETTINGS.items()}  # read without external spectra, but its own;
# a label added after they shipped (9 Nov, 58173536) goes after this line and stands on the new defaults
SETTINGS["pcp"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "PUBCHEM_PROMOTE": (6.0, 5.0)}  # on ext5: the public base's PubChem rank-1 promotion
SETTINGS["xbp"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "PUBCHEM_PROMOTE": (6.0, 5.0)}  # pcp on main, read on xout and xpool
SETTINGS["rowdump"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "CANDIDATE_DUMP": True, "VALIDATION_PROCESSES": 1}  # rows for a learned pool score, on main
SETTINGS["pr2"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "POOL_RANKER2": ("turhantas", "casmi26-pool-ranker2", "pool_ranker_nodoc.txt")}  # on main: the pool scored by a ranker learned on rows of our own
RANKER2 = ("turhantas", "casmi26-pool-ranker2", "pool_ranker_nodoc.txt")
SETTINGS["pr2b05"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "POOL_RANKER2": RANKER2, "POOL_RANKER2_BLEND": 0.5}  # its score beside main's
SETTINGS["pr2b10"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "POOL_RANKER2": RANKER2, "POOL_RANKER2_BLEND": 1.0}
RANKER3 = ("turhantas", "casmi26-pool-ranker2", "pool_ranker_terms.txt")  # learn_pool2.py --terms, without documentation
SETTINGS["pr3"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "POOL_RANKER2": RANKER3}  # it alone scores the pool
SETTINGS["pr3b05"] = {**SIMULATED, "MASS_BAND": MASS_BANDS, "POOL_RANKER2": RANKER3, "POOL_RANKER2_BLEND": 0.5}  # beside main's score
