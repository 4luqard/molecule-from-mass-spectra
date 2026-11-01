# ── Repository layers · guard ─────────────────────────────────────────────────────────────────────────
# Every repository layer runs through ours_apply: it receives the current submission frame, returns a new frame and
# a report, and submission.csv is replaced only when the new frame passes the same checks as the 0.479 cells
# (sample order, 1-25 distinct non-empty SMILES). Any error restores the file the layer read. lock_top1 asserts that
# rank 1 is unchanged, for layers that only reorder ranks 2-25.
import json, os, shutil, time, traceback
from pathlib import Path
import pandas as pd

OURS = ROOT / 'ours'
OURS.mkdir(exist_ok=True)
OURS_REPORT = {}
OURS_SESSION_LIMIT_HOURS = 8.6   # a layer starts only when this much session time has not been used yet


def ours_seconds_left():
    return OURS_SESSION_LIMIT_HOURS * 3600 - (time.time() - NB_T0)


def _ours_valid(frame):
    assert list(frame.columns) == ['molecule_id', 'smiles'], list(frame.columns)
    assert frame.molecule_id.tolist() == SAMPLE_IDS and frame.molecule_id.is_unique, 'molecule order'
    lists = frame.smiles.str.split(';')
    assert lists.map(len).between(1, 25).all(), 'list length'
    assert lists.map(lambda a: all(bool(s) for s in a) and len(set(a)) == len(a)).all(), 'empty or repeated SMILES'


def ours_apply(name, layer, lock_top1=True, min_seconds=300):
    t0 = time.time()
    sub = ROOT / 'submission.csv'
    keep = OURS / f'before_{name}.csv'
    shutil.copy2(sub, keep)
    report = {}
    try:
        if ours_seconds_left() < min_seconds:
            raise TimeoutError(f'{ours_seconds_left():.0f} s of session left')
        before = pd.read_csv(sub, dtype=str, keep_default_na=False)
        _ours_valid(before)
        after, report = layer(before.copy())
        after = after[['molecule_id', 'smiles']].astype(str)
        _ours_valid(after)
        first_b = before.smiles.str.split(';').str[0].to_numpy()
        first_a = after.smiles.str.split(';').str[0].to_numpy()
        if lock_top1:
            assert (first_a == first_b).all(), 'rank 1 changed under lock_top1'
        tmp = ROOT / f'submission.{name}.tmp'
        after.to_csv(tmp, index=False)
        _ours_valid(pd.read_csv(tmp, dtype=str, keep_default_na=False))
        os.replace(tmp, sub)
        report = dict(status='applied', changed_rows=int((after.smiles.to_numpy() != before.smiles.to_numpy()).sum()),
                      top1_changed=int((first_a != first_b).sum()), seconds=round(time.time() - t0, 1), **report)
    except Exception as exc:
        traceback.print_exc()
        shutil.copy2(keep, sub)
        report = dict(status='restored_after_error', exception=repr(exc)[:800], seconds=round(time.time() - t0, 1),
                      **{k: v for k, v in report.items() if k not in ('status', 'seconds')})
    OURS_REPORT[name] = report
    (OURS / 'report.json').write_text(json.dumps(OURS_REPORT, indent=2, default=str))
    print(f'[ours] {name}:', json.dumps(report, default=str)[:2000], flush=True)
    return report
