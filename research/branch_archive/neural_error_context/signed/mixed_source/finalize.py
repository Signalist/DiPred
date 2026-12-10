"""Check frozen weights, measured leads and training receipts and save the source-only budget report."""
from pathlib import Path
import hashlib
import json
import pandas as pd
import torch
from PIL import Image
from io_mixed import HERE


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    records = []
    longer_models = {}
    for folder in [HERE, HERE / 'budget3000']:
        for line in (folder / 'runs.jsonl').read_text().splitlines():
            row = json.loads(line)
            tag = row['tag']
            weight = folder / (tag + '.pt')
            token = sha(weight)
            assert token == row['weights']
            curve = pd.read_csv(folder / (tag + '_curve.csv'))
            assert curve['update'].tolist() == list(range(row['budget'] + 1))
            selected = curve.dropna(subset=['criterion']).nsmallest(1, 'criterion').iloc[0]
            ckpt = torch.load(weight, map_location='cpu')
            assert ckpt['update'] == selected['update']
            assert abs(ckpt['criterion'] - selected['criterion']) < 1e-13
            records.append(dict(tag=tag, steps=row['budget'], selected=int(selected['update']),
                                seconds=row['seconds'], params=row['params'], sha256=token))
            if folder != HERE:
                longer_models[tag] = dict(tag=tag, arm=ckpt['arm'], update=ckpt['update'],
                    filename=str(weight.relative_to(HERE)), sha256=token, training_budget=row['budget'],
                    selected_scores=ckpt['scores'])
    out = pd.DataFrame(records)
    assert out.tag.nunique() == len(out) == 37
    assert out.steps.sum() == 60000
    out.to_csv(HERE / 'completed_training.csv',index=False)
    manifest = dict(candidate='mixed_signed_42_3000',models=longer_models,
                    allowed_panels=[],status='source-only budget check')
    (HERE / 'budget_freeze.json').write_text(json.dumps(manifest, indent=2)+'\n')
    for reg in HERE.glob('*_freeze.json'):
        for rec in json.loads(reg.read_text())['models'].values():
            assert sha(HERE / rec['filename']) == rec['sha256']
    hist = pd.read_csv(HERE / 'twenty_leads.csv')
    assert hist.groupby(['phase','domain','model']).lead.nunique().eq(20).all()
    plots = list(HERE.glob('*.png'))
    assert len(plots) == 14
    for f in plots:
        w,h = Image.open(f).size
        assert 2*w == 5*h
    tab = []
    for arm in ['signed','xonly','generic']:
        for n,d in [(1500,HERE),(3000,HERE/'budget3000')]:
            tag = f'mixed_{arm}_42_{n}'
            score = pd.read_csv(d / (tag+'_curve.csv')).dropna(subset=['criterion'])
            r = score.nsmallest(1,'criterion').iloc[0]
            tab.append(dict(arm=arm,budget=n,selected=int(r['update']),original=r.source_selection,
                        numerical=r.sim_validation,equal_side=r.criterion))
    pd.DataFrame(tab).to_csv(HERE/'bounded_training.csv',index=False)
    ints = {}
    for f in (HERE/'scheduling_interruption').glob('*_curve.csv'):
        ints[f.name] = len(pd.read_csv(f).dropna(subset=['mse'])) if f.stat().st_size else 0
    (HERE/'validation_receipt.json').write_text(json.dumps(dict(completed_runs=len(out),
        completed_updates=int(out.steps.sum()),all_weight_hashes_verified=True,
        elapsed_sum_nonexclusive_seconds=float(out.seconds.sum()),logged_interruption_updates=ints,
        fifth_panel_plots=len(plots),true_leads=20,aspect_ratio='5:2'),indent=2)+'\n')

if __name__ == '__main__':
    main()
