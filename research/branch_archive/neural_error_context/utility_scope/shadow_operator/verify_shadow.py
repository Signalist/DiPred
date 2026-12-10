"""Verify the released source models, score grids, figure aspect ratios and live issue audits."""
from pathlib import Path
import hashlib
import json

import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent


def main():
    runs = []
    for center, folder, expected in [('fforma6', HERE, 8), ('strong', HERE / 'strong', 5)]:
        lock = json.loads((folder / 'freeze.json').read_text())['models']
        receipts = [json.loads(line) for line in (folder / 'runs.jsonl').read_text().splitlines()]
        assert len(receipts) == len(lock) == expected
        for row in receipts:
            tag = row['tag']
            checkpoint = folder / (tag + '.pt')
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == lock[tag]['sha256'] == row['weights']
            assert lock[tag]['step'] <= row['steps'] == 900
            curve = pd.read_csv(folder / (tag + '_curve.csv'))
            assert list(curve.step) == list(range(901))
            measured = curve.dropna(subset=['criterion'])
            assert measured.step.tolist() == list(range(0, 901, 150))
            assert int(measured.loc[measured.criterion.idxmin(), 'step']) == lock[tag]['step']
            assert curve.gradient.count() == 900
            runs.append({'center': center, **row})
    windows = pd.read_csv(HERE / 'physical_leads.csv.gz')
    sizes = windows.groupby(['role', 'domain', 'file', 'origin', 'rate', 'arm']).lead
    assert len(windows) == 20 * 300 * 13 and sizes.nunique().eq(20).all() and sizes.size().eq(20).all()
    assert set(windows.role.unique()) == {'source_selection', 'sim_validation'}
    pngs = sorted(HERE.glob('*_mse.png')) + sorted(HERE.glob('*_reduction.png'))
    assert len(pngs) == 10
    for path in pngs:
        with Image.open(path) as img:
            assert 2 * img.width == 5 * img.height
    audit = json.loads((HERE / 'issue_audit.json').read_text())
    for name, row in audit['real'].items():
        expected_stages = [] if name.endswith('history_active') else [99, 66, 33, 0]
        assert row['stages'] == expected_stages and row['cache_max'] < 2.e-5
    e0 = json.loads((HERE / 'e0.json').read_text())
    assert e0['zero_init'] and e0['prefix_difference'] == 0 and e0['derivative_error'] < 0.005
    receipt = {
        'trained_arms': len(runs), 'updates': sum(row['steps'] for row in runs),
        'e0_updates_separate': len(e0['real_microfit']), 'params_per_arm': sorted(set(row['params'] for row in runs)),
        'measured_leads': len(windows), 'windows_per_arm': 300, 'source_files': 45,
        'source_roles': sorted(windows.role.unique()), 'plots_5_to_2': len(pngs),
        'standalone_cli_max_difference': audit['cli_max'],
        'audited_max_live_cached_field_difference': max(row['cache_max'] for row in audit['real'].values()),
    }
    (HERE / 'verification.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
