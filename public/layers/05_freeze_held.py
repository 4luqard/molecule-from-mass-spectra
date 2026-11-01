# ── Repository layers · training-set candidates keep their pipeline place (ranks 2-25) ────────────────────────
# The neural consensus reorders ranks 2-25 by 1/(3 + pipeline rank) + 0.75/(3 + neural rank); the neural scorer ranks
# training-set structures lower than other candidates (on the labelled replay wrong candidates held in train read
# -0.14 SD against +0.02 for the rest, where the pipeline's own order shows no gap). heliosli's public overlay won its
# +0.012 only with training-set structures frozen, and demoting held candidates cost this repository's first
# submission about 0.003. Here a training-set candidate in ranks 2-25 moves back up to its place in the pipeline's
# own list (submission_baseline0465.csv) when the consensus pushed it below that place; every other candidate keeps
# its order in the remaining slots. Rank 1 and each list's candidates are unchanged.


def _freeze_reorder(candidates, held, baseline_pos):
    """Rank 1 stays; ranks 2-25 by max(1/(3 + current), 1/(3 + pipeline place) for held ones); a lifted one wins ties."""
    if len(candidates) < 3:
        return list(candidates)
    def key(i):
        k, lifted = 1.0 / (3 + i + 1), 1
        if held[i] and baseline_pos[i] and 1.0 / (3 + baseline_pos[i]) > k:
            k, lifted = 1.0 / (3 + baseline_pos[i]), 0   # a lifted candidate takes its place back, ahead of a tie
        return (-k, lifted, i)
    rest = sorted(range(1, len(candidates)), key=key)
    return [candidates[0]] + [candidates[i] for i in rest]


assert _freeze_reorder(list('abcde'), [0, 0, 0, 1, 0], [0, 0, 0, 2, 0]) == list('adbce'), 'freeze self-test'
assert _freeze_reorder(list('abcde'), [0, 0, 0, 1, 0], [0, 0, 0, 9, 0]) == list('abcde')
assert _freeze_reorder(list('abc'), [1, 0, 0], [5, 0, 0]) == list('abc')


def _freeze_layer(frame):
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    known = identity_map()
    taut = rdMolStandardize.TautomerEnumerator()
    cache = {}

    def key(s):
        if s not in cache:
            k = known.get(s)
            if not (isinstance(k, str) and k):
                try:
                    m = Chem.MolFromSmiles(s)
                    Chem.RemoveStereochemistry(m)
                    k = Chem.MolToInchiKey(taut.Canonicalize(m))[:14]
                except Exception:
                    k = ''
            cache[s] = k
        return cache[s]

    train_keys = set(pq.read_table(COMP / 'train.parquet', columns=['inchikey14']).column(0).to_pylist())
    base = pd.read_csv(ROOT / 'submission_baseline0465.csv', dtype=str, keep_default_na=False)
    base_lists = dict(zip(base.molecule_id.astype(str), base.smiles.str.split(';')))
    out, counts = [], dict(lists=0, reordered=0, held=0, lifted=0)
    for mid, smiles in zip(frame.molecule_id.astype(str), frame.smiles):
        row = smiles.split(';')
        b = base_lists.get(mid, [])
        bpos = {}
        for p, s in enumerate(b, 1):
            k = key(s)
            if k and k not in bpos:
                bpos[k] = p
        keys = [key(s) for s in row]
        held = [bool(k) and k in train_keys for k in keys]
        pos = [bpos.get(k, 0) if h else 0 for k, h in zip(keys, held)]
        counts['lists'] += 1
        counts['held'] += sum(held[1:])
        counts['lifted'] += sum(1 for i in range(1, len(row)) if held[i] and pos[i] and pos[i] < i + 1)
        new = _freeze_reorder(row, held, pos)
        counts['reordered'] += new != row
        out.append(';'.join(new))
    frame = frame.copy()
    frame['smiles'] = out
    return frame, counts


ours_apply('freeze', _freeze_layer, lock_top1=True)
