"""No-CNN trajectory-fold diagnostics for the two spatial hypotheses."""
from time import perf_counter
import numpy as np
import torch
from .data import OUT,atomic_json,subject,write
from .motion import displace,fields,transported


def run():
    start=perf_counter()
    s=subject()
    data=s.get('train')[0]
    rows=[]
    for i in range(0,len(data.cases),12):
        sl=slice(i,i+12)
        x,p,y,prev=(v[sl] for v in (data.x,data.p,data.y,data.previous_p))
        h=x-prev
        f=fields(x,p,h)
        r=(y-p).double()
        upper=displace(p,r.float(),p)
        choices=dict(zero=torch.zeros_like(p),phase=f['phase'],motion=f['motion'],
                     motion_reverse=transported(x,-f['velocity'])-p,
                     zero_displacement=x[:,:,-1:]-p,privileged_phase=upper)
        for name,value in choices.items():
            value=value.double()
            m=(r-value).square().mean((1,2,3,4))
            n=r.square().mean((1,2,3,4))
            c=(r*value).mean((1,2,3,4));u=value.square().mean((1,2,3,4))
            m1=(r-value).square().mean((1,3,4))
            assert torch.isfinite(m).all() and (n-m-(2*c-u)).abs().max()<1e-14
            for j,case in enumerate(data.cases[sl]):
                rows.append(dict(file=case['file'],start=case['start'],method=name,C=float(c[j]),U=float(u[j]),
                                 mse=float(m[j]),native=float(n[j]),first_two=float(m1[j,:2].mean())))
    write('motion_probe',rows)
    # Leave one trajectory group out when calibrating a scalar linear diagnostic.
    files=sorted({r['file'] for r in rows})
    summary=[]
    for method in choices:
        selected=[r for r in rows if r['method']==method]
        agg={f:{k:np.mean([r[k] for r in selected if r['file']==f]) for k in ('mse','native','C','U','first_two')} for f in files}
        outcomes=[]
        for fold in range(4):
            tr=[v for j,v in enumerate(agg.values()) if j%4!=fold]
            alpha=sum(v['C'] for v in tr)/max(sum(v['U'] for v in tr),1e-30)
            for j,v in enumerate(agg.values()):
                if j%4==fold:
                    outcomes.append(v['native']-2*alpha*v['C']+alpha**2*v['U'])
        mean={k:np.mean([v[k] for v in agg.values()]) for k in next(iter(agg.values()))}
        summary.append(dict(method=method,**mean,diagnostic_oof_scalar_risk=np.mean(outcomes)))
    write('motion_probe_summary',summary)
    atomic_json(OUT/'probe_timing.json',dict(seconds=perf_counter()-start,diagnostic_alpha_only=True))
    print('PROBE',summary,flush=True)


if __name__=='__main__':
    run()
