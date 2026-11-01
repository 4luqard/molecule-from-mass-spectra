# ── Repository layers · held candidates that do not match (ranks 2-25) ───────────────────────────────────────
# A candidate whose identity has train records of the query's adduct, none of which reaches cosine HELD_TAU against
# the molecule's query spectra of that adduct, is unlikely to be the answer. The test's answers that public libraries
# hold match their records (Enveda's timsTOF panel against its other-library records, same adduct: median best
# cosine 0.86, 8 of 247 below 0.5), and the other answers have no train record at all. Such candidates lose HELD_DELTA
# on a 1/(3 + position) scale within ranks 2-25; rank 1 and each list's candidates are unchanged. A candidate with
# no record of the query's adduct gives no evidence and keeps its place. Cosine as main._vectors in the repository:
# square-root intensities in 0.01 Da bins, unit length. Replay check (docs/public-beams.md): 3 molecules up, 0 down.
HELD_TAU, HELD_DELTA = 0.5, 0.1


def _held_reorder(candidates, bad, delta=HELD_DELTA):
    """candidates in their current order, bad[i] for each; rank 1 stays, ranks 2-25 by 1/(3 + pos) - delta * bad."""
    if len(candidates) < 3:
        return list(candidates)
    rest = list(range(1, len(candidates)))
    rest.sort(key=lambda i: -(1.0 / (3 + i + 1) - delta * bool(bad[i])))
    return [candidates[0]] + [candidates[i] for i in rest]


assert _held_reorder(list('abcdefgh'), [0, 1, 0, 0, 0, 0, 0, 0]) == list('acdefbgh'), 'reorder self-test'
assert _held_reorder(list('abcd'), [1, 0, 0, 0]) == list('abcd'), 'rank 1 must stay'
assert _held_reorder(list('ab'), [0, 1]) == list('ab')


def _held_vectors(mzs_list, ints_list):
    from scipy import sparse
    rows, cols, vals = [], [], []
    for i, (m, x) in enumerate(zip(mzs_list, ints_list)):
        m = np.asarray(m, dtype=float)
        x = np.asarray(x, dtype=float)
        if len(m):
            rows.append(np.full(len(m), i))
            cols.append(np.minimum(m / 0.01, 499999).astype(np.int64))
            vals.append(np.sqrt(np.clip(x, 0, None)))
    shape = (len(mzs_list), 500000)
    if not rows:
        return sparse.csr_matrix(shape)
    v = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=shape)
    v.sum_duplicates()
    norms = np.sqrt(np.asarray(v.multiply(v).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return sparse.diags(1.0 / norms) @ v


def _held_layer(frame):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    known = identity_map()
    taut = rdMolStandardize.TautomerEnumerator()
    cache = {}

    def key(s):
        if s in cache:
            return cache[s]
        k = known.get(s)
        if not (isinstance(k, str) and k):
            try:
                m = Chem.MolFromSmiles(s)
                if m is None:
                    k = ''
                else:
                    Chem.RemoveStereochemistry(m)
                    k = Chem.MolToInchiKey(taut.Canonicalize(m))[:14]
            except Exception:
                k = ''
        cache[s] = k
        return k

    lists = [s.split(';') for s in frame.smiles]
    keys = [[key(s) for s in row] for row in lists]
    path = COMP / 'train.parquet'
    train_keys = set(pq.read_table(path, columns=['inchikey14']).column(0).to_pylist())
    wanted = sorted({k for row in keys for k in row[1:] if k and k in train_keys})
    pf = pq.ParquetFile(path)
    parts = []
    value_set = pa.array(wanted)
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=['inchikey14', 'adduct', 'ms2_mzs', 'ms2_normalized_intensities'])
        mask = pc.is_in(t['inchikey14'], value_set=value_set)
        if pc.any(mask).as_py():
            parts.append(t.filter(mask).to_pandas())
    recs = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=['inchikey14', 'adduct', 'ms2_mzs', 'ms2_normalized_intensities'])
    rv = _held_vectors(recs.ms2_mzs.tolist(), recs.ms2_normalized_intensities.tolist())
    rec_adduct = recs.adduct.astype(str).to_numpy()
    by_key = recs.groupby('inchikey14').indices
    test = pd.read_parquet(COMP / 'test.parquet', columns=['molecule_id', 'adduct', 'ms2_mzs', 'ms2_normalized_intensities'])
    test['molecule_id'] = test.molecule_id.astype(str)
    queries = {m: g for m, g in test.groupby('molecule_id', sort=False)}
    out, best_cos, demoted, held, moved_rows = [], [], 0, 0, 0
    for mid, row, krow in zip(frame.molecule_id, lists, keys):
        g = queries.get(str(mid))
        bad = [False] * len(row)
        if g is not None and len(row) > 2:
            qv = _held_vectors(g.ms2_mzs.tolist(), g.ms2_normalized_intensities.tolist())
            qa = g.adduct.astype(str).to_numpy()
            for i in range(1, len(row)):
                idx = by_key.get(krow[i])
                if idx is None or not len(idx):
                    continue
                same = qa[:, None] == rec_adduct[idx][None, :]
                if not same.any():
                    continue
                held += 1
                c = float((qv @ rv[idx].T).toarray()[same].max())
                best_cos.append(c)
                if c < HELD_TAU:
                    bad[i] = True
                    demoted += 1
        new = _held_reorder(row, bad)
        moved_rows += new != row
        out.append(';'.join(new))
    frame = frame.copy()
    frame['smiles'] = out
    q = np.quantile(best_cos, [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist() if best_cos else []
    return frame, dict(tau=HELD_TAU, delta=HELD_DELTA, held_candidates=held, demoted=demoted, rows_reordered=moved_rows,
                       train_records_read=len(recs), held_cosine_quantiles=q)


ours_apply('held', _held_layer, lock_top1=True)
