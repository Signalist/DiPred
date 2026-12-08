"""K=4 marginal field CRPS. Native TS and fixed-spread transfers are separate from point scoring."""
import json
import pandas as pd
import torch
from research.revealed_residual_ts.model import selected,draw_ensemble
from .data import Bases,OUT,ROLES,read_cases
from .stream import Forecast
from .score import Scores


def scores(ensemble,y):
    sorted_p=ensemble.sort(0).values
    k=len(sorted_p)
    coefficients=(2*torch.arange(k,device=y.device)+1-k).view(k,1,1,1,1,1)/(k*k)
    mae=(ensemble-y).abs().mean(0)
    spread=(sorted_p*coefficients).sum(0)
    return {key:item.mean((2,3,4)).cpu().numpy() for key,item in {
        'crps':mae-spread,'point_mae':(ensemble.mean(0)-y).abs(),
        'range_coverage':((y>=sorted_p[0])&(y<=sorted_p[-1])).float(),
        'range_width':sorted_p[-1]-sorted_p[0]}.items()}


@torch.no_grad()
def run(base,ts,role,proto,config):
    uv,rows=read_cases(role)
    records=[]
    point=Scores(rows)
    for i in range(0,len(uv),5):
        seq=uv[i:i+5].cuda()
        x=seq[:,:,:20]
        names=[r['file']+'@'+str(r['start']) for r in rows[i:i+len(x)]]
        for arm in ('TS','reference','physical'):
            stream=None if arm=='TS' else Forecast(x,proto,arm,base)
            h=x
            prev=None
            for j in range(9):
                if stream is None:
                    b=base.e.native(h.contiguous())
                else:
                    h=stream.h
                    p=stream.issue()
                    b=stream.native
                d=(draw_ensemble(ts,h,prev,b,names,j,42,config['draws'],config['steps'],config['gain'])
                   if j else torch.zeros_like(b)[None].expand(config['draws'],-1,-1,-1,-1,-1))
                if stream is None:
                    ensemble=b[None]+d
                    p=ensemble.mean(0)
                else:
                    ensemble=p[None]+(d-d.mean(0))
                y=seq[:,:,20*j+20:20*j+40]
                result=scores(ensemble.double(),y.double())
                if stream is None:
                    point.add(i,j,'TS',p,y,x)
                for n,name in enumerate(names):
                    for c in (0,1):
                        records.append(dict(file=rows[i+n]['file'],start=rows[i+n]['start'],arm=arm,
                                            block=j+1,channel='uv'[c],**{k:v[n,c] for k,v in result.items()}))
                prev=b
                if proto=='B':
                    if stream is not None:
                        stream.reveal(y)
                    h=y
                else:
                    h=p
    pd.DataFrame(records).to_csv(OUT/f'prob-{role}-{proto}.csv.gz',index=False)
    point.save(f'ts-{role}-{proto}')
    print('prob',role,proto,flush=True)


if __name__=='__main__':
    import sys
    from research.revealed_residual_ts.data import OUT as TS_OUT
    cfg=json.loads((TS_OUT/'fixed-lock.json').read_text())
    base=Bases()
    ts=selected('ts',42)
    for role in sys.argv[1:] or ROLES:
        for protocol in ('A','B'):
            run(base,ts,role,protocol,cfg)
