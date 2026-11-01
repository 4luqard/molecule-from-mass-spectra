# ── Repository layers · same-formula isomer reranker (ranks 2-25) ────────────────────────────────────────────
# A LightGBM ranker of fragment-explanation features (public/isomer/features.py: shares of the spectra explained by a
# candidate's 0-2-bond-cut pieces, standardized over the candidates of its formula in the list), trained on train
# identities of folds 0-3 against same-formula pool decoys (public/isomer/train.py). As heliosli's public overlay
# (the training-structure correction): lists whose best library match reaches ISO_LIB_GATE are left alone, training-set
# structures keep their slots, and only the other candidates of a formula are reordered among the slots they hold,
# by 1/(3 + position) + ISO_ALPHA * their ranker score standardized over the formula's candidates. Rank 1 stays.
ISO_LIB_GATE, ISO_ALPHA = __LIB_GATE__, __ALPHA__
_ISO_FEATURES_SOURCE = __FEATURES_SOURCE__
_ISO_MODEL = __import__('lzma').decompress(__import__('base64').b64decode(__MODEL__)).decode()


def _iso_reorder(candidates, formulas, frozen, scores, alpha=ISO_ALPHA):
    """Rank 1 stays; within each formula, the unfrozen candidates of ranks 2-25 are reordered among their own slots."""
    order = list(candidates)
    for formula in set(formulas[1:]) - {None}:
        slots = [i for i in range(1, len(order)) if formulas[i] == formula and not frozen[i]]
        if len(slots) < 2:
            continue
        z = np.array([scores[i] for i in slots], dtype=float)
        z = (z - z.mean()) / (z.std() if z.std() > 1e-9 else 1.0)
        ranked = sorted(range(len(slots)), key=lambda j: -(1.0 / (3 + slots[j] + 1) + alpha * z[j]))
        for slot, j in zip(slots, ranked):
            order[slot] = candidates[slots[j]]
    return order


assert _iso_reorder(list('abcd'), ['F', 'F', 'F', 'F'], [0, 0, 0, 0], [0, 0, 0, 9], alpha=1.0) == list('adbc')
assert _iso_reorder(list('abcd'), ['F', 'F', 'F', 'F'], [0, 0, 1, 0], [0, 0, 0, 9], alpha=1.0) == list('adcb')
assert _iso_reorder(list('abcd'), ['F', 'G', 'F', 'G'], [0, 0, 0, 0], [0, 0, 9, 9], alpha=1.0) == list('adcb')
assert _iso_reorder(list('abcd'), ['F', 'G', 'F', 'H'], [0, 0, 0, 0], [0, 9, 0, 9], alpha=1.0) == list('abcd')


def _iso_layer(frame):
    import lightgbm as lgb
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    import importlib.util
    path = OURS / 'iso_features.py'   # a real file: numba's cache=True needs one
    path.write_text(_ISO_FEATURES_SOURCE)
    spec = importlib.util.spec_from_file_location('iso_features', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    booster = lgb.Booster(model_str=_ISO_MODEL)
    nf = pd.read_parquet(ROOT / 'neural_candidate_features.parquet', columns=['molecule_id', 'library_max'])
    lib = {str(m): float(v) for m, v in nf.groupby('molecule_id', sort=False).library_max.max().items()}
    known = identity_map()
    train_keys = set(pq.read_table(COMP / 'train.parquet', columns=['inchikey14']).column(0).to_pylist())
    test = pd.read_parquet(COMP / 'test.parquet', columns=['molecule_id', 'adduct', 'ionization_mode', 'precursor_mz',
                                                          'ms2_mzs', 'ms2_normalized_intensities'])
    test['molecule_id'] = test.molecule_id.astype(str)
    queries = {m: g for m, g in test.groupby('molecule_id', sort=False)}
    from rdkit.Chem.MolStandardize import rdMolStandardize
    taut = rdMolStandardize.TautomerEnumerator()

    def key(s):
        k = known.get(s)
        if isinstance(k, str) and k:
            return k
        try:
            m = Chem.MolFromSmiles(s)
            Chem.RemoveStereochemistry(m)
            return Chem.MolToInchiKey(taut.Canonicalize(m))[:14]
        except Exception:
            return ''

    def formula(s):
        m = Chem.MolFromSmiles(s)
        return None if m is None else CalcMolFormula(m)

    out, counts = [], dict(gated=0, scored_lists=0, reordered_lists=0, groups=0)
    for mid, smiles in zip(frame.molecule_id.astype(str), frame.smiles):
        row = smiles.split(';')
        g = queries.get(mid)
        if g is None or len(row) < 3 or lib.get(mid, 0.0) >= ISO_LIB_GATE:
            counts['gated'] += lib.get(mid, 0.0) >= ISO_LIB_GATE
            out.append(smiles)
            continue
        forms = [formula(s) for s in row]
        frozen = [key(s) in train_keys for s in row]
        query = module.Query([(np.asarray(a), np.asarray(b), str(ad), str(mo), float(p)) for a, b, ad, mo, p in
                              zip(g.ms2_mzs, g.ms2_normalized_intensities, g.adduct, g.ionization_mode, g.precursor_mz)])
        scores = [0.0] * len(row)
        for f in set(forms) - {None}:
            members = [i for i, x in enumerate(forms) if x == f]
            if len([i for i in members if i > 0 and not frozen[i]]) < 2:
                continue
            vals = [query.explain(row[i]) for i in members]
            if any(v is None for v in vals):
                continue
            counts['groups'] += 1
            pred = booster.predict(module.group_features(np.array(vals)))
            for i, p in zip(members, pred):
                scores[i] = float(p)
        counts['scored_lists'] += 1
        new = _iso_reorder(row, forms, frozen, scores)
        counts['reordered_lists'] += new != row
        out.append(';'.join(new))
    frame = frame.copy()
    frame['smiles'] = out
    return frame, dict(lib_gate=ISO_LIB_GATE, alpha=ISO_ALPHA, **counts)


ours_apply('isomer', _iso_layer, lock_top1=True)
