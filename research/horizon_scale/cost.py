"""Single-issue forward and supervised update timing on real validation histories."""
import time
import pandas as pd
import numpy as np
import torch
from .data import OUT,CFG,DEVICE,setup,get,read_json,sync
from .evaluate import restore,basepath
from .online import Stream
from .predict import forecast
from .train import delta
from research.structured_residual.core import Native


def timed(fn):
    sync();t=time.perf_counter();v=fn();sync()
    return v,1000*(time.perf_counter()-t)


def run():
    native=Native(device=DEVICE);rows=[];routes=[]
    for l in CFG['lengths']:
        (hh,bb,yy),_,_=get('selection',l)
        h,b,y=hh[:1],bb[:1],yy[:1]
        def raw():
            seq=[];ctx=h
            for _ in range(l//20):
                ctx=native(ctx);seq.append(ctx)
            return torch.stack(seq,1)
        raw();base_times=[timed(raw)[1] for _ in range(5)]
        defs=[('A-old',restore(basepath(l,'old')/'42'),False,0),('A-strong',restore(basepath(l,'direct')/'42'),False,0)]
        if l==200:
            defs.append(('frame',restore(OUT/'z-frame'/'42'),False,0))
        if l in (200,600):
            for closed in (False,True):
                for name,net,_,_ in defs[1:]:
                    issue=lambda:forecast(h,l,net,native,closed)
                    issue()
                    measurements=[timed(issue)[1] for _ in range(5)]
                    routes.append(dict(L=l,arm=name,closed=closed,total_ms=np.median(measurements),
                                       native_calls=l//20,head_calls=l//20 if closed else 1))
        if l in read_json(OUT/'selection.json')['C']:
            lr=read_json(OUT/'C-lock.json')['learning_rates'][str(l)]
            defs.extend((arm,restore(OUT/'C'/str(l)/arm/'42'),arm.endswith('1'),lr)
                        for arm in ('direct0','direct1','single1','dy1'))
        continuous=get('selection',l,True) if any(d[-1] for d in defs) else None
        for arm,net,m,lr in defs:
            s=Stream(net,m,lr);pt=[];ut=[]
            allocated=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            src,ids=(continuous[0],continuous[1]) if lr else ((hh,bb,yy),None)
            for i in range(8):
                # Benchmark consecutive complete labeled windows at this L.
                k=i%len(src[0]);h1,b1,y1=(v[k:k+1] for v in src)
                if lr and ids[k][2]==0:s.reset()
                if lr:
                    _,p=timed(lambda:s.predict(h1,b1));_,u=timed(lambda:s.reveal(y1))
                else:
                    with torch.no_grad():_,p=timed(lambda:delta(net,h1,b1))
                    u=0.
                if i>=3:pt.append(p);ut.append(u)
            rows.append(dict(L=l,arm=arm,batch=1,parameters=sum(v.numel() for v in net.parameters()),
                native_ms=np.median(base_times),head_ms=np.median(pt),update_ms=np.median(ut),
                cycle_ms=np.median(base_times)+np.median(pt)+np.median(ut),extra_peak_bytes=torch.cuda.max_memory_allocated()-allocated,
                native_calls=l//20,backwards=int(lr>0),device=torch.cuda.get_device_name()))
            del s,_
    pd.DataFrame(rows).to_csv(OUT/'cost.csv',index=False)
    pd.DataFrame(routes).to_csv(OUT/'route-cost.csv',index=False)


if __name__=='__main__':setup();run()
