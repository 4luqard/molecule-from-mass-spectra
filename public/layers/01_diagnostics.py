# ── Repository layers · diagnostics ───────────────────────────────────────────────────────────────────
# Records what the earlier stages left in /kaggle/working (schemas, row counts, stage times), so the repository's
# offline replay can be checked against the files the layers read in the scoring rerun.
def _ours_schema():
    out = dict(is_rerun=bool(IS_RERUN), elapsed_seconds=round(time.time() - NB_T0, 1),
               stages=[dict(stage=n, seconds=round(s, 1), status=st) for n, s, st in STAGES])
    files = {}
    for name in ('frozen_candidate_evidence.parquet', 'effective_query_spectra.parquet',
                 'neural_candidate_features.parquet', 'outsider_neural_features.parquet'):
        path = ROOT / name
        if path.is_file():
            frame = pd.read_parquet(path)
            files[name] = dict(rows=len(frame), molecules=int(frame.molecule_id.nunique()) if 'molecule_id' in frame else None,
                               columns={c: str(t) for c, t in frame.dtypes.items()},
                               head=frame.head(3).astype(str).to_dict('records'))
    out['files'] = files
    out['working'] = sorted(f'{p.relative_to(ROOT)} {p.stat().st_size}' for p in ROOT.iterdir() if p.is_file())
    out['dirs'] = sorted(str(p.relative_to(ROOT)) for p in ROOT.iterdir() if p.is_dir())
    for name in ('merge_report.json', 'spectral_parallax_report.json', 'execution_receipt.json'):
        path = ROOT / name
        if path.is_file():
            out[name] = json.loads(path.read_text())
    (OURS / 'schema.json').write_text(json.dumps(out, indent=2, default=str))
    print('[ours] diagnostics written:', OURS / 'schema.json', '| files', list(files))


try:
    _ours_schema()
except Exception:
    traceback.print_exc()
