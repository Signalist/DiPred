"""Fixed-weight scoring batches independent trajectories while preserving each issue/reveal boundary."""
from collections import defaultdict
from contextlib import ExitStack
import h5py
import numpy as np
import pandas as pd
import torch
from .data import CACHE,CFG,OUT,RAW,Native,configure,field,fingerprint,json,layout,panel_lock,records
from .evaluate import conditions_diagnostic,metrics,save_csv
from .model import draw_ensemble,selected

@torch.no_grad()
def run(role,seed):
    with panel_lock('fixed',role,seed):
        return _run(role,seed)

@torch.no_grad()
def _run(role,seed):
    dest=OUT/'frames';dest.mkdir(exist_ok=True)
    path=dest/f'fixed-{role}-{seed}.csv.gz'
    if path.exists():return
    configure()
    lock=json.loads((OUT/'fixed-lock.json').read_text());steps,count=lock['steps'],lock['draws']
    native=Native();models={k:selected(k,seed) for k in ('direct','b1','none','mean','equiv','ts')}
    root=CACHE/'issued'/'fixed'/role/str(seed);root.mkdir(parents=True,exist_ok=True)
    source=(pd.read_csv(OUT/f'issues-fixed-{role}-42.csv.gz').set_index(['file','window']) if seed!=42 else None)
    groups=defaultdict(list)
    for row in records(role):groups[layout(role,row)].append(row)
    rec=[];frames=[];diag=[];dispersion=[]
    for (origin,n),population in groups.items():
        for begin in range(0,len(population),6):
            rows=population[begin:begin+6];files=[r['file'] for r in rows]
            with ExitStack() as handles:
                sources=[handles.enter_context(h5py.File(RAW/f,'r')) for f in files]
                for src in sources:
                    assert np.allclose(np.diff(src['t'][origin:origin+20*(n+1)].reshape(-1)),.02,rtol=0,atol=3e-6)
                def read(j):return torch.stack([field(src,origin+20*j) for src in sources]).cuda()
                h=read(0);limits=h.abs().flatten(1).amax(1)*100
                previous=None;archives=[];corrections=[]
                old=[np.load(root.parent/'42'/(f+'.npy'),mmap_mode='r') for f in files] if source is not None else []
                for j in range(n):
                    hist_ids=[fingerprint(v) for v in h]
                    if old:
                        b=torch.from_numpy(np.stack([a[j,0] for a in old])).cuda()
                        for i,f in enumerate(files):
                            receipt=source.loc[f,j+1]
                            assert hist_ids[i]==receipt.history and fingerprint(b[i])==receipt.raw
                    else:b=torch.cat([native(v[None]) for v in h])
                    delta={'raw':torch.zeros_like(b)}
                    for k in ('direct','b1','none','mean','equiv'):
                        delta[k]=delta['raw'] if previous is None else models[k].direct(h,previous,b)
                    variances={}
                    for name,gain in [('ts',0.),('guide',lock['positive_gain'])]:
                        if previous is None:
                            delta[name+'1']=delta[name+'4']=delta['raw']
                            variances[name]=torch.zeros_like(b[:,:,:,0,0])
                        else:
                            stack=draw_ensemble(models['ts'],h,previous,b,files,j,seed,4,steps,gain)
                            delta[name+'1']=stack[0];delta[name+'4']=stack.mean(0)
                            variances[name]=stack.double().var(0,unbiased=False).mean((-1,-2))
                    delta['ts']=delta['ts'+str(count)]
                    delta['guided']=delta['guide'+str(count)] if lock['gain'] else delta['ts']
                    preds={k:(b if k=='raw' else b+d) for k,d in delta.items()}
                    names=list(preds)
                    if not archives:
                        archives=[np.lib.format.open_memmap(root/(f+'.npy'),mode='w+',dtype='float32',
                                     shape=(n,len(names),2,20,32,64)) for f in files]
                        corrections=[np.lib.format.open_memmap(root/(f+'.delta.npy'),mode='w+',dtype='float32',
                                     shape=(n,len(names),2,20,32,64)) for f in files]
                    values=torch.stack(list(preds.values()),1).cpu()
                    increments=torch.stack(list(delta.values()),1).cpu()
                    for i,(f,ar) in enumerate(zip(files,archives)):
                        ar[j]=values[i].numpy();ar.flush()
                        corrections[i][j]=increments[i].numpy();corrections[i].flush()
                        rec.append(dict(file=f,window=j+1,start=origin+20*j,history=hist_ids[i],raw=fingerprint(b[i]),
                                        issued=fingerprint(values[i]),correction=fingerprint(increments[i]),methods=' '.join(names)))
                    y=read(j+1)  # All model forecasts for this issue are saved.
                    for i,r in enumerate(rows):
                        sl=slice(i,i+1)
                        fx=metrics({k:v[sl] for k,v in preds.items()},y[sl],h[sl],preds['direct'][sl],limits[i])
                        for name,var in variances.items():
                            shot=fx[fx.model==name+'4'][['channel','lead','mse']].copy()
                            shot['spread']=var[i].cpu().numpy().reshape(-1)
                            shot['expected_draw_mse']=shot.mse+shot.spread
                            dispersion.append(shot.assign(file=r['file'],window=j+1,arm=name))
                        frames.append(fx.assign(file=r['file'],group=r['group'],re=r['re'],aoa=r['aoa'],
                                                window=j+1,start=origin+20*j))
                        if previous is not None and seed==42:
                            diag.extend(dict(record,file=r['file'],window=j+1) for record in
                                        conditions_diagnostic(h[sl],previous[sl],y[sl],b[sl]))
                    previous=b;h=y
            print('fixed',role,seed,files,n,flush=True)
    save_csv(pd.concat(dispersion),OUT/f'dispersion-{role}-{seed}.csv.gz')
    save_csv(pd.DataFrame(rec),OUT/f'issues-fixed-{role}-{seed}.csv.gz')
    if diag:save_csv(pd.DataFrame(diag),OUT/f'origin-reset-{role}.csv.gz')
    save_csv(pd.concat(frames,ignore_index=True),path)

if __name__=='__main__':
    import sys
    for role in sys.argv[1:] or ['selection','locked12','historical22','short']:
        for seed in CFG['seeds']:run(role,seed)
