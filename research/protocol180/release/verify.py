"""Independent audit of issued outer bytes, per-position scores and shipped deployment."""
from functools import lru_cache
import sys

import numpy as np
import pandas as pd
from PIL import Image

from ..eval_protocol.engine import episodes
from ..eval_protocol.search import check_lock
from ..paths import CACHE, HERE, digest, load, save, sha
from ..predict import Predictor
from ..release.outer import install
from ..tests_and_replay import check_model
from ..train import SEEDS


@lru_cache(maxsize=320)
def truth(initial, k):
    folder = CACHE / 'observations' / initial
    path = folder / f'y{k}.npy'
    assert digest(path) == load(folder / 'hashes.json')[k]
    return np.load(path)[0]


def verify(task):
    check_lock()
    dest = HERE / 'results' / task
    lock = load(HERE / 'results/outer-lock.json')[task]
    outer = episodes('outer')
    known_backbones = {}
    blocks = 0
    aggregate = pd.read_csv(dest / 'domain.csv').set_index(['domain', 'arm'])
    for name, row in lock['arms'].items():
        independent = []
        for seed in SEEDS:
            base = CACHE / 'outer' / task / name / str(seed)
            records = pd.read_csv(base / 'receipts.csv.gz')
            cost = load(base / 'cost.json')
            assert len(records) == cost['backbone_calls'] == 9 * len(outer)
            assert cost['denoisers'] == 4 * len(records)
            assert cost['param_updates'] == (8 * len(outer) if row['config'].get('adapt') or row['config'].get('lr_online') else 0)
            assert load(base / 'complete.json')['lock'] == digest(HERE / 'results/outer-lock.json')
            expected = np.load(base / 'leads.npz')['metrics']
            fields = np.memmap(base / 'fields.f32', 'float32', 'r').reshape(len(records), 2, 2, 20, 32, 64)
            for i, episode in enumerate(outer):
                history = episode['initial']
                for k in range(9):
                    ix = i * 9 + k
                    rec = records.iloc[ix]
                    b, z = fields[ix]
                    assert (rec.file, rec.start, rec.k, rec.h) == (episode['file'], episode['start'], k, history)
                    assert rec.offset == ix * fields[ix].nbytes and rec.revealed == (20*k if task == 'B' else 0)
                    assert rec.issue_frame == 20 + 20*k
                    assert abs(rec.issue_time - episode['issue_time'] - 20*k*episode['dt']) < 1e-6
                    assert rec.b == sha(b.tobytes()) and rec.z == sha(z.tobytes())
                    assert known_backbones.setdefault(history, rec.b) == rec.b
                    y = truth(episode['initial'], k)
                    history = sha(y.tobytes()) if task == 'B' else (rec.z if row.get('writeback',row['config']['writeback']) else rec.b)
                    if k == row.get('skip'):
                        assert rec.b == rec.z
                    r = y.astype('float64') - b
                    c = z.astype('float64') - b
                    issued = (y.astype('float64') - z)**2
                    actual = np.stack([v.mean(axis=(-1,-2)) for v in (r*r, issued, 2*r*c, c*c)], axis=-1)
                    np.testing.assert_allclose(actual, expected[ix], rtol=1e-11, atol=1e-15)
                    independent.append((episode['domain'],episode['file'],episode['start'],seed,float(issued.mean())))
                blocks += 9
        table = pd.DataFrame(independent, columns=['domain','file','start','seed','physical'])
        by_file = table.groupby(['domain','file','start','seed']).physical.mean().groupby(['domain','file']).mean()
        for domain, val in by_file.groupby('domain').mean().items():
            np.testing.assert_allclose(aggregate.loc[(domain,name),'issued'],val,rtol=1e-11)
    receipts = pd.read_csv(dest / 'receipts.csv.gz')
    if task == 'A':
        a = receipts[receipts.arm == 'route_closed'].reset_index()
        b = receipts[receipts.arm == 'skip_fifth_closed'].reset_index()
        for key in ('h','z','b'):
            assert (a.loc[a.k < 4,key].values == b.loc[b.k < 4,key].values).all()
        assert (a.b[a.k == 4].values == b.b[b.k == 4].values).all()
        assert (b.b[b.k == 4] == b.z[b.k == 4]).all()
        assert (a.b[a.k == 5].values != b.b[b.k == 5].values).all()
    else:
        assert receipts.groupby(['file','start','k']).h.nunique().max() == 1
        assert receipts.groupby(['file','start','k']).b.nunique().max() == 1
    api_blocks = 0
    causal = []
    for name in dict.fromkeys([lock['primary'],lock['examined']]):
        row = lock['arms'][name]
        for seed in SEEDS:
            install(task,row)
            checkpoint = HERE / 'results/checkpoints' / row['checkpoints'][str(seed)]
            causal.append(dict(arm=name,**check_model(task,row['config'],seed,checkpoint)))
            api = Predictor(task,seed,name)
            for episode in pd.DataFrame(outer).drop_duplicates('domain').to_dict('records'):
                folder = CACHE / 'observations' / episode['initial']
                dt = episode['dt']
                t0 = episode['issue_time']-19*dt
                api.reset(np.load(folder / 'initial.npy'),dt,t0)
                archived = receipts[(receipts.file == episode['file']) & (receipts.start == episode['start'])
                                    & (receipts.arm == name) & (receipts.seed == seed)].sort_values('k')
                for rec in archived.itertuples():
                    b,z = api.predict_block()
                    assert sha(b.tobytes()) == rec.b and sha(z.tobytes()) == rec.z
                    if task == 'B':
                        k = rec.k
                        api.reveal(truth(episode['initial'],k)[None],last_frame=40+20*k,observed_through=t0+(39+20*k)*dt)
                    api_blocks += 1
    curves = {}
    for path in dest.glob('*.png'):
        with Image.open(path) as im:
            assert im.width * 2 == im.height * 5
            curves[path.name] = list(im.size)
    assert len(curves) == (2 if task == 'A' else 4)
    for axis,n in [('position',180)]+([('local_lead',20)] if task == 'B' else []):
        table = pd.read_csv(dest / (axis+'.csv'))
        assert table.groupby(['arm','domain'])[axis].nunique().eq(n).all()
    save(dest / 'audit.json',dict(outer_blocks=blocks,verified_channel_leads=blocks*40,
         deployment_replay_blocks=api_blocks,distinct_backbone_conditions=len(known_backbones),
         trained_model_causal=causal,plots=curves,archive_and_scores_verified=True))


if __name__ == '__main__':
    verify(sys.argv[1])
