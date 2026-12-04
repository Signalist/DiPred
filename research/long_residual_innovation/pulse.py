"""Switch one predicted correction at a time and apply the identical frozen SimpleRes tail."""
import numpy as np
import pandas as pd
import torch
from .core import *
from .data import measured
from .score import TRAINED,save_gzip
PULSES=OUT/'forks'
PULSES.mkdir(exist_ok=True)

@torch.no_grad()
def run(role,seed):
    configure()
    lock=json.loads((OUT/'study-lock.json').read_text())
    h,y,meta=measured(role,300)
    e=Engine(seed)
    names=list(dict.fromkeys(['mean318',lock['split'],lock['free'],lock['strong_direct'],'strong_split']+(['corr'] if seed==42 else [])))
    for name in names:
        path=PULSES/f'{role}-{name}-{seed}.csv.gz'
        if path.exists():continue
        net=load_net_fit(name,seed) if name in TRAINED else None
        rows=[]
        for s in range(0,len(h),5):
            x=h[s:s+5].cuda();truth=y[s:s+5].cuda();n=len(x)
            base_path=list(e.issue(x,10,name,net))
            for j,(_,b,f,m,p) in enumerate(base_path):
                if name=='mean318':
                    mean=m;dyn=torch.zeros_like(m)
                else:
                    d=p-f;mean=d.mean(2,keepdim=True);dyn=d-mean
                paths=torch.cat([f,f+mean,f+dyn,p])
                limit=max(5,9-j)
                for offset in range(limit+1):
                    target=truth[:,j+offset]
                    rr=target[None]-paths.reshape(4,n,*p.shape[1:])
                    r=rr.double();avg=r.mean(3,keepdim=True)
                    # Each record is a full physical 20-frame block on a particular fork.
                    mse=r.square().mean((3,4,5));cm=avg.square().mean((3,4,5));dv=(r-avg).square().mean((3,4,5))
                    gain=mse[0]-mse
                    peak=paths.reshape(4,n,*p.shape[1:]).abs().amax((3,4,5))
                    failed=(~peak.isfinite())|(peak>100*x.abs().amax((1,2,3,4))[None,:,None])
                    vals=torch.stack((mse,cm,dv,gain,peak,failed),-1).cpu().numpy()
                    for branch,arm in enumerate(('none','mean','dynamic','both')):
                        for i,case in enumerate(meta[s:s+n]):
                            for c,ch in enumerate(('u','v')):
                                stats=vals[branch,i,c]
                                rows.append((case['file'],case['start'],case['group'],j+1,offset,(j+offset)*20+1,arm,ch,*stats))
                    if offset<limit:paths=e.local(paths.contiguous())[1]
        frame=pd.DataFrame(rows,columns=['file','start','group','root','offset','first_lead','arm','channel','mse','mean','dyn','gain','peak','failed'])
        save_gzip(frame,path,'%.12g')
        print(role,name,seed,len(rows),flush=True)

if __name__=='__main__':
    import sys
    for role in sys.argv[1:] or ['selection','historical22','locked12']:
        for seed in SEEDS:run(role,seed)
