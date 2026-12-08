"""Post-confirmation benchmark coverage and the already source-fitted eight-coefficient control."""
import json
import pandas as pd
import torch
from .data import Bases,OUT,read_window
from .score import Scores
from .common_only import SharedForecast
from .summarize import interval
from research.ordered_feedback.stream import Stream
from research.revealed_residual_ts.model import selected,draw_ensemble
from research.revealed_residual_ts.data import OUT as TS_OUT
from .probability import scores as crps


@torch.no_grad()
def main():
    import hashlib
    rows=json.loads((OUT/'extra-identities.json').read_text())['cases']
    data=[]
    for row in rows:
        parts,_=read_window(row,[row['start']+40*k for k in range(5)])
        uv=torch.cat(list(parts),1).contiguous()
        assert hashlib.sha256(memoryview(uv.numpy())).hexdigest()==row['sha256']
        data.append(uv)
    data=torch.stack(data)
    base=Bases()
    settings=json.loads((TS_OUT/'fixed-lock.json').read_text())
    ts=selected('ts',42)
    for proto in ('A','B'):
        results=Scores(rows)
        law=[]
        for i in range(0,len(data),5):
            seq=data[i:i+5].cuda()
            x=seq[:,:,:20]
            names=[r['file']+'@'+str(r['start']) for r in rows[i:i+len(x)]]
            for arm in ('native','simple_s109','mean318_s109','corr','archived_direct_s109','TS','shared'):
                if arm=='shared':
                    stream=SharedForecast(x,proto,base=base)
                elif arm!='TS':
                    stream=Stream(base,arm,proto,x)
                h=x
                prev=None
                for j in range(9):
                    if arm=='TS':
                        b=base.e.native(h.contiguous())
                        d=(draw_ensemble(ts,h,prev,b,names,j,42,4,settings['steps'],settings['gain'])
                           if j else torch.zeros_like(b)[None].expand(4,-1,-1,-1,-1,-1))
                        ensemble=b[None]+d
                        p=ensemble.mean(0)
                        prev=b
                    else:
                        p=stream.issue()
                    y=seq[:,:,20*j+20:20*j+40]
                    results.add(i,j,arm,p,y,x)
                    if arm=='TS':
                        h=y if proto=='B' else p
                        val=crps(ensemble.double(),y.double())
                        for n in range(len(seq)):
                            law.append(dict(file=rows[i+n]['file'],block=j+1,**{k:float(v[n].mean()) for k,v in val.items()}))
                    elif proto=='B':
                        stream.reveal(y)
        results.save(f'extra-legacy-{proto}')
        pd.DataFrame(law).to_csv(OUT/f'extra-ts-crps-{proto}.csv.gz',index=False)
        original=pd.read_csv(OUT/f'extra-{proto}-blocks.csv.gz')
        more=pd.read_csv(OUT/f'extra-legacy-{proto}-blocks.csv.gz')
        d=pd.concat([original,more])
        old={'CL-42','CL-7','CL-109','reference','native','simple_s109','mean318_s109','corr','archived_direct_s109','TS','affine_refresh'}
        ref=d[d.arm.isin(old)].groupby(['arm','file']).mse.mean().groupby('arm').mean().idxmin()
        summary=[]
        for metric in ['mse','dynamic','mean','tail']:
            sub=d if metric!='tail' else d[d.block>=7]
            by=sub.groupby(['file','arm'])['mse' if metric=='tail' else metric].mean().unstack()
            for arm in ('physical','shared','scrambled'):
                for comparator in dict.fromkeys([ref,'CL-7' if proto=='A' else 'affine_refresh','shared']):
                    if arm!=comparator:
                        summary.append(dict(metric=metric,target=arm,reference=comparator,old_min=ref,
                                            value=by[arm].mean(),ref_value=by[comparator].mean(),**interval(by[arm],by[comparator])))
        pd.DataFrame(summary).to_csv(OUT/f'extra-coverage-{proto}.csv',index=False)
        print('additional coverage',proto,ref,flush=True)

if __name__=='__main__':
    main()
