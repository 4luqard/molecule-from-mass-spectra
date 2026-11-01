# ── Repository layers · a prior from Enveda's panel (ranks 2-25), every list ─────────────────────────────────────────────────────────────────────────
# Each candidate's best Morgan Tanimoto (radius 2, 2,048 bits) to the 250 natural products of enveda-np-examples, the
# training file's only timsTOF natural products, other than the candidate's own identity. Within ranks 2-25 a list is
# reordered by 1/(3 + position) + PRIOR_BETA * the prior standardized over those candidates, when at least
# PRIOR_GATE of them are COCONUT structures (None: every list). Rank 1 and each list's candidates are unchanged.
# Checks (docs/public-beams.md, beam P): panel main lists +0.0008 to +0.0015 at beta 0.02; the replay of mostly
# non-natural products -0.0024 ungated, +0.0001 gated at 0.5.
PRIOR_BETA, PRIOR_GATE = 0.02, None


def _prior_reorder(candidates, prior, beta=PRIOR_BETA):
    """Rank 1 stays; ranks 2-25 by 1/(3 + pos) + beta * z(prior) over ranks 2-25 (an unknown prior counts as average)."""
    if len(candidates) < 3:
        return list(candidates)
    p = np.array(prior[1:], dtype=float)
    known = np.isfinite(p)
    z = np.zeros(len(p))
    if known.sum() > 1 and p[known].std() > 1e-9:
        z[known] = (p[known] - p[known].mean()) / p[known].std()
    rest = sorted(range(1, len(candidates)), key=lambda i: -(1.0 / (3 + i + 1) + beta * z[i - 1]))
    return [candidates[0]] + [candidates[i] for i in rest]


assert _prior_reorder(list('abcde'), [0, 0, 0, 0, 1], beta=1.0)[:2] == ['a', 'e'], 'prior self-test'
assert _prior_reorder(list('abc'), [1, 0, 0]) == list('abc')


def _prior_layer(frame):
    import glob
    import pyarrow.parquet as pq
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    panel = pq.read_table(COMP / 'train.parquet', columns=['inchikey14', 'normalized_smiles', 'ingest_lib'],
                          filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas().drop_duplicates('inchikey14')
    pkeys, pfps = [], []
    for k, s in zip(panel.inchikey14, panel.normalized_smiles):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            pkeys.append(k)
            pfps.append(gen.GetFingerprint(m))
    pkeys = np.array(pkeys)
    coconut = set()
    if PRIOR_GATE is not None:
        hits = sorted(glob.glob(str(INPUT / '**/pool_meta.parquet'), recursive=True), key=len)
        meta = pd.read_parquet(hits[0], columns=['key', 'src'])
        coconut = set(meta.key[meta.src.isin([2, 3])])
    known = identity_map()
    cache = {}

    def prior_and_key(s):
        if s not in cache:
            m = Chem.MolFromSmiles(s)
            if m is None:
                cache[s] = (np.nan, known.get(s, ''))
            else:
                sims = np.array(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), pfps))
                k = known.get(s) or Chem.MolToInchiKey(m)[:14]
                sims[pkeys == k] = -1.0   # a panel molecule is not its own evidence
                cache[s] = (float(sims.max()), k)
        return cache[s]

    out, counts = [], dict(lists=0, gated_out=0, reordered=0)
    for smiles in frame.smiles:
        row = smiles.split(';')
        if len(row) < 3:
            out.append(smiles)
            continue
        info = [prior_and_key(s) for s in row]
        if PRIOR_GATE is not None and np.mean([k in coconut for _, k in info[1:]]) < PRIOR_GATE:
            counts['gated_out'] += 1
            out.append(smiles)
            continue
        counts['lists'] += 1
        new = _prior_reorder(row, [p for p, _ in info])
        counts['reordered'] += new != row
        out.append(';'.join(new))
    frame = frame.copy()
    frame['smiles'] = out
    return frame, dict(beta=PRIOR_BETA, gate=PRIOR_GATE, panel_molecules=len(pkeys), **counts)


ours_apply('prior', _prior_layer, lock_top1=True)
