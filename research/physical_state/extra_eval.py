"""Frozen, file-reserved follow-up after the seven-cylinder signal; no fitting or selection."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd
import torch
from .data import Bases,HERE,OUT,ROLES,read_cases,read_window
from .stream import Forecast
from .delay import DelayForecast,KINDS,load,prediction
from .score import Scores
from .cl_reference import PIN
from .summarize import interval


def subsequences(traj):
    frames=traj.transpose(0,1).contiguous().numpy()
    keys=[hashlib.sha256(frame).digest() for frame in frames]
    return {hashlib.sha256(b''.join(keys[i:i+20])).digest() for i in range(len(keys)-19)}


def dataset():
    lock=json.loads((HERE/'extra-panel.json').read_text())
    seen=set()
    for role in ('fit',*ROLES):
        old,_=read_cases(role)
        for item in old:
            seen.update(subsequences(item))
    new=[]
    rows=[]
    duplicates=[]
    for r in lock['files']:
        parts,times=read_window(r,[r['start']+40*k for k in range(5)])
        assert np.allclose(np.diff(times),.8,atol=2e-5)
        vel=torch.cat(list(parts),1).contiguous()
        assert vel.shape==(2,200,32,64) and torch.isfinite(vel).all()
        keys=subsequences(vel)
        if keys.intersection(seen):
            duplicates.append(r['file'])
            continue
        seen.update(keys)
        rows.append(dict(r,sha256=hashlib.sha256(memoryview(vel.numpy())).hexdigest()))
        new.append(vel)
    (OUT/'extra-identities.json').write_text(json.dumps(dict(cases=rows,overlapping_files=duplicates),indent=2)+'\n')
    return torch.stack(new),rows


@torch.no_grad()
def evaluate(base,uv,rows,proto,clroot):
    scores=Scores(rows)
    nets={k:load(proto,k) for k in KINDS}
    for i in range(0,len(uv),5):
        seq=uv[i:i+5].cuda()
        x=seq[:,:,:20]
        if proto=='A':
            for arm in ('reference',*KINDS):
                stream=Forecast(x,proto,'reference',base) if arm=='reference' else DelayForecast(x,proto,arm,base,nets[arm])
                for j in range(9):
                    p=stream.issue()
                    scores.add(i,j,arm,p,seq[:,:,20*j+20:20*j+40],x)
        else:
            stream=Forecast(x,proto,'reference',base)
            for j in range(9):
                h,r=stream.h,stream.r
                p=stream.issue()
                affine=base.issue('affine_mask',x,h,j)
                forecasts={'reference':p,'affine_refresh':affine}
                for arm,(net,w) in nets.items():
                    forecasts[arm]=prediction(net,arm,w,h,r,stream.native,p)
                y=seq[:,:,20*j+20:20*j+40]
                for arm,v in forecasts.items():
                    scores.add(i,j,arm,v,y,x)
                stream.reveal(y)
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)
        np.save(dest/'windows.npy',uv.numpy())
        env=os.environ.copy()
        env['PYTHONPATH']=str(clroot)+os.pathsep+str(HERE.parents[2]/'Forecast/Runtime/.deps')
        subprocess.run([sys.executable,str(HERE/'cl_reference.py'),str(clroot),'--child',tmp,proto],cwd=clroot,env=env,check=True)
        for seed in (42,7,109):
            preds=torch.from_numpy(np.load(dest/f'{seed}.npy'))
            for i in range(0,len(uv),5):
                seq=uv[i:i+5].cuda()
                for j in range(9):
                    v=preds[i:i+5,:,20*j:20*j+20].cuda()
                    scores.add(i,j,'CL-'+str(seed),v,seq[:,:,20*j+20:20*j+40],seq[:,:,:20])
    scores.save(f'extra-{proto}')
    print('extra',proto,len(rows),flush=True)


def summary():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),constrained_layout=True)
    result=[]
    groups=[]
    for idx,proto in enumerate(('A','B')):
        data=pd.read_csv(OUT/f'extra-{proto}-blocks.csv.gz')
        file=data.groupby(['re','file','arm'])[['mse','dynamic','mean','high_k','high_t']].mean()
        groups.append(file.reset_index().assign(protocol=proto))
        frames=pd.read_csv(OUT/f'extra-{proto}-frames.csv.gz')
        curves=frames.groupby(['file','arm','frame']).mse.mean().groupby(['arm','frame']).mean()
        for method in ('physical','scrambled','direct','CL-7' if proto=='A' else 'affine_refresh','reference'):
            line=curves.loc[method]
            axes[idx].plot(line.index,line.values*1e6,label=method,lw=1.1)
        axes[idx].set_title('Additional cylinders / '+proto)
        axes[idx].set_xlabel('Forecast lead (frames)')
        axes[idx].set_ylabel('Velocity MSE × 10⁶')
        axes[idx].legend(fontsize=7)
        for metric in ('mse','dynamic','mean','tail','high_k','high_t'):
            df=data if metric!='tail' else data[data.block>=7]
            key='mse' if metric=='tail' else metric
            f=df.groupby(['re','file','arm'])[key].mean().unstack()
            for unit,panel in [('file',f),('Re',f.groupby(level='re').mean())]:
                for alt in ('reference','CL-7' if proto=='A' else 'affine_refresh','direct','residual','scrambled'):
                    result.append(dict(protocol=proto,metric=metric,unit=unit,reference=alt,candidate_value=panel.physical.mean(),
                                       ref_value=panel[alt].mean(),**interval(panel.physical,panel[alt])))
    pd.DataFrame(result).to_csv(OUT/'extra-contrasts.csv',index=False)
    pd.concat(groups).to_csv(OUT/'extra-files.csv',index=False)
    fig.savefig(OUT/'extra-leads.png',dpi=180)
    plt.close(fig)


def main():
    root=Path(sys.argv[1]).resolve()
    assert subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()==PIN
    lock=json.loads((HERE/'extra-panel.json').read_text())
    assert lock['weights']==json.loads((OUT/'delay-lock.json').read_text())
    uv,rows=dataset()
    base=Bases()
    for proto in ('A','B'):
        evaluate(base,uv,rows,proto,root)
    summary()

if __name__=='__main__':
    main()
