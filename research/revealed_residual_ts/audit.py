"""Recompute every published lead MSE from physical issue archives; verify state, locks and coverage."""
import hashlib
import sys
import time
import h5py
import numpy as np
import pandas as pd
import torch
from .data import CACHE,CFG,HERE,OUT,RAW,digest,field,fingerprint,json,layout,records,write_json

def main():
    lock=json.loads((OUT/'fixed-lock.json').read_text());on=json.loads((OUT/'online-lock.json').read_text())
    assert digest(HERE/'protocol.json')==lock['protocol'] and digest(HERE/'sampler-selection.json')==lock['amendment']
    assert all(digest(OUT/k)==v for k,v in lock['weights'].items())
    assert on['fixed_sha']==digest(OUT/'fixed-lock.json') and on['stage_I_sha']==digest(OUT/'stage-I.json')
    grid=pd.concat([pd.read_csv(OUT/f'candidate-grid-{s}.csv') for s in CFG['seeds']],ignore_index=True)
    trained=grid[grid.checkpoint>0]
    best=trained.loc[trained.groupby(['seed','steps','draws']).mse.idxmin()]
    assert best.groupby(['steps','draws']).mse.mean().idxmin()==(lock['steps'],lock['draws'])
    for seed in CFG['seeds']:
        v=best[(best.seed==seed)&(best.steps==lock['steps'])&(best.draws==lock['draws'])]
        assert int(v.checkpoint.iloc[0])==int(torch.load(OUT/f'ts-{seed}.pt',map_location='cpu')['step'])
    gg=pd.read_csv(OUT/'guidance-grid.csv')
    assert gg[gg.draws==lock['draws']].groupby('gain').mse.mean().idxmin()==lock['gain']
    panels=[];trials=0
    roles=('selection','locked12','historical22','short')
    expected_paths=[OUT/'frames'/f'{phase}-{role}-{seed}.csv.gz'
                    for phase,cohorts in [('fixed',roles),('tune',roles[:1]),('online',roles[1:])]
                    for role in cohorts for seed in CFG['seeds']]
    for path in expected_paths:
        if '--wait-for-panels' in sys.argv:
            while not path.is_file():time.sleep(5)
        phase,role,seed=path.name.split('.')[0].split('-');seed=int(seed)
        g=pd.read_csv(path).set_index(['file','window','model','channel','lead']).sort_index()
        receipts=pd.read_csv(OUT/f'issues-{phase}-{role}-{seed}.csv.gz').set_index(['file','window']).sort_index()
        same=pd.read_csv(OUT/f'issues-fixed-{role}-42.csv.gz').set_index(['file','window']).sort_index()
        assert receipts[['raw','history']].equals(same[['raw','history']])
        if role=='selection':
            for record in json.loads((OUT/'data-selection.json').read_text())['files']:
                for j,entry in enumerate(record['issues'],1):
                    item=receipts.loc[record['file'],j]
                    assert entry['issued_raw']==item.raw and entry['history']==item.history
        if phase!='fixed':
            baseline=pd.read_csv(OUT/'frames'/f'fixed-{role}-{seed}.csv.gz').set_index(g.index.names).sort_index()
            common=g.index.intersection(baseline.index)
            fixed_diff=(g.loc[common].mse-baseline.loc[common].mse).abs().max()
            # Different convolution batch shapes may round differently.
        else:fixed_diff=0.
        maxerr=identity=orth=spectrum=0.;expected=0
        for row in records(role):
            file=row['file'];origin,n=layout(role,row)
            ar=np.load(CACHE/'issued'/phase/role/str(seed)/(file+'.npy'),mmap_mode='r')
            increments=np.load(CACHE/'issued'/phase/role/str(seed)/(file+'.delta.npy'),mmap_mode='r')
            with h5py.File(RAW/file) as src:
                h=field(src,origin)
                for j in range(n):
                    receipt=receipts.loc[(file,j+1)];names=receipt.methods.split()
                    p=np.asarray(ar[j]);expected+=len(names)*40
                    assert p.shape==(len(names),2,20,32,64) and names[0]=='raw'
                    assert hashlib.sha256(p.tobytes()).hexdigest()==receipt.issued
                    delta=np.asarray(increments[j])
                    assert hashlib.sha256(delta.tobytes()).hexdigest()==receipt.correction
                    assert np.array_equal(p[0]+delta,p)
                    assert hashlib.sha256(p[0].tobytes()).hexdigest()==receipt.raw and fingerprint(h)==receipt.history
                    if j==0:assert np.array_equal(p,np.broadcast_to(p[0],p.shape))
                    h=field(src,origin+20*(j+1))
                    real=((p.astype('d')-h.numpy())**2).mean(axis=(-1,-2))
                    v=g.loc[(file,j+1)].reindex(pd.MultiIndex.from_product([names,['u','v'],range(1,21)],
                                                                names=['model','channel','lead']))
                    assert len(v)==40*len(names)
                    obs=v.mse.to_numpy().reshape(real.shape)
                    np.testing.assert_allclose(real,obs,atol=1e-10,rtol=1e-8)
                    maxerr=max(maxerr,float(abs(real-obs).max()))
                    def value(col):return v[col].to_numpy().reshape(real.shape)
                    identity=max(identity,abs(real[names.index('direct')]-real-(value('A')-value('Q'))).max())
                    orth=max(orth,abs((real-value('mean_mse')-value('dynamic')).mean(-1)).max())
                    spectrum=max(spectrum,abs((value('dynamic')-value('low')-value('high')).mean(-1)).max())
            trials+=n
        assert len(g)==expected and not g.index.duplicated().any()
        assert max(identity,orth,spectrum)<1e-9
        if phase!='fixed':
            # Bound the effect on a file's reported MSE independently of pointwise peaks.
            agg=(g.loc[common].mse-baseline.loc[common].mse).groupby(['file','model']).mean()
            assert agg.abs().max()<2e-7,(path,agg.abs().max())
        panels.append(dict(phase=phase,role=role,seed=seed,frame_rows=len(g),failed_rows=int(g.failed.sum()),
            max_physical_mse_diff=maxerr,max_gain_identity=identity,max_mean_dynamic=orth,
            max_spectral_decomposition=spectrum,max_cross_batch_fixed_mse_diff=fixed_diff))
        print(phase,role,seed,expected,flush=True)
    z=pd.DataFrame(panels);z.to_csv(OUT/'audited-panels.csv',index=False)
    assert len(z)==24 and (OUT/'causality.log').read_text().find('3 passed')>=0
    write_json(OUT/'audit.json',dict(phase_role_seed_panels=len(z),frame_rows=int(z.frame_rows.sum()),failures=int(z.failed_rows.sum()),
            issued_sets=trials,weight_files=len(lock['weights']),max_physical_mse_diff=z.max_physical_mse_diff.max(),
            max_gain_identity=z.max_gain_identity.max(),max_mean_dynamic=z.max_mean_dynamic.max(),
            max_spectral=z.max_spectral_decomposition.max(),cross_batch_fixed=z.max_cross_batch_fixed_mse_diff.max()))
if __name__=='__main__':main()
