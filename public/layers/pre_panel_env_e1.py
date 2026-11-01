# ── Repository layers · the panel prior in the PubChem channel and engine 1 (runs before the pipeline) ──────
# Writes the SMILES of the training file's enveda-np-examples natural products and sets the environment the patched
# PubChem channel reads (public/patches/pubchem_panel.py). Any error turns the patch off (gamma 0).
PANEL_GAMMA, ENGINE1_PANEL_GAMMA = 0.1, 0.1
try:
    import pyarrow.parquet as _pq
    _panel = _pq.read_table(COMP / 'train.parquet', columns=['inchikey14', 'normalized_smiles', 'ingest_lib'],
                            filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas().drop_duplicates('inchikey14')
    _panel_path = ROOT / 'ours_panel_smiles.txt'
    _panel_path.write_text('\n'.join(_panel.normalized_smiles.astype(str)) + '\n')
    os.environ['CASMI_PANEL_SMILES'] = str(_panel_path)
    os.environ['CASMI_PANEL_GAMMA'] = str(PANEL_GAMMA)
    os.environ['CASMI_ENGINE1_PANEL_GAMMA'] = str(ENGINE1_PANEL_GAMMA)
    print(f'[ours] PubChem channel panel prior: gamma {PANEL_GAMMA}, {len(_panel)} panel molecules -> {_panel_path}')
except Exception:
    import traceback
    traceback.print_exc()
    os.environ['CASMI_PANEL_GAMMA'] = '0'
    os.environ['CASMI_ENGINE1_PANEL_GAMMA'] = '0'
