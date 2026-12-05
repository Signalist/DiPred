import time
import numpy as np
import torch
from .core import *
from .fixed import Grid,update
from .model import identify,OutputLinear
from .train import restore


def measure(fn):
    for _ in range(5):fn()
    durations=[];peaks=[]
    for _ in range(50):
        w.sync();torch.cuda.reset_peak_memory_stats();before=torch.cuda.memory_allocated();tic=time.perf_counter()
        out=fn();w.sync();durations.append(1000*(time.perf_counter()-tic))
        peaks.append(torch.cuda.max_memory_allocated()-before);del out
    return np.median(durations),int(np.median(peaks))


@torch.no_grad()
def run():
    src=fc.stream('selection');p=Panel('selection',42,src);i=2
    history=History()
    for j in range(i+1):
        args=history.begin(p.h[j:j+1],p.b[j:j+1],float(p.t[j]))
        if j<i:history.reveal(p.y[j:j+1])
    ref=p.ref[i:i+1];e=p.e[i:i+1];cfg=w.read_json(OUT/'learned.json')
    grid=Grid();gprior=torch.zeros(1,64,device=w.DEVICE,dtype=torch.float64);rows=[]
    def add(a,op,fn,state_bytes,params=0):
        ms,peak=measure(fn);rows.append(dict(arm=a,operation=op,median_ms=ms,peak_temporary_bytes=peak,
                                    persistent_state_bytes=state_bytes,offline_parameters=params,reps=50))
    map_net=fc.chosen('map',42)
    add('map','increment given C0,B',lambda:predict_increment(map_net,*args),0)
    add('Q','features given map',lambda:feature(args,ref),0)
    lam=w.read_json(OUT/'grid.json')['ridge']
    for a in ('grid','cg','cgRidge'):
        add(a,'identify',lambda:update(grid,grid.rhs(e)[0],gprior[0],a,lam),512)
    for a in ('ordinary','cross','cosa','linear'):
        r=cfg['rank'] if a in ('ordinary','cross') else 16
        m=restore(a,r,42) if a!='linear' else OutputLinear(False).to(w.DEVICE)
        z=torch.ones(1,r,device=w.DEVICE);params=sum(v.numel() for v in m.parameters())
        inputs=p.items(slice(i,i+1));f=m(*inputs)
        add(a,'issue increment given Q',lambda:m(*inputs).apply(z),4*r,params)
        add(a,'identify cached response',lambda:identify(f.gram(),f.rhs(e),cfg['ridge'][a]),4*r,params)
    pd.DataFrame(rows).to_csv(OUT/'microcost.csv',index=False)


if __name__=='__main__':w.setup();run()
