"""Measure prefix-to-future phase reliability and evaluate untrained components on source development."""
import numpy as np
import pandas as pd
import torch
from long_piv import backbone
from .data import dataset,array,OUT
from .memory import WakeMemory,load_bank,flatten,phases,wrapped

@torch.no_grad()
def probe():
    bank=load_bank()
    net=backbone.load('cylinder',42)
    out=[]; performance=[]
    for role in ('fit','dev'):
        rows=dataset(role)
        for i in range(0,len(rows),6):
            part=rows[i:i+6];x=array(part,'x');y=array(part,'y')
            names=[r['file'] for r in part]
            mems=[WakeMemory(x,bank,names,mix) for mix in [0,.25,.5,1.]]
            m=mems[1]
            arms=['native','standalone','complement','magnitude','phase','combo']
            hs={a:x for a in arms}
            for t in range(0,1200,20):
                target=y[:,:,t:t+20]
                z=m.project(flatten(target)/m.speed[:,None,None])
                for mix,mem in zip([0,.25,.5,1.],mems):
                    delta=wrapped(phases(z)-phases(mem.clock(t)))
                    score=(delta.cos().mean(2)*m.w).sum(1)
                    out.extend(dict(role=role,file=r['file'],start=r['start'],first=t+1,mix=mix,
                            cosine=float(s),misfit=float(e),slope=float(k)) for r,s,e,k in zip(part,score,m.misfit,m.slope_ratio))
                bs=net(torch.cat(list(hs.values()))).split(len(x))
                for (arm,h),b in zip(list(hs.items()),bs):
                    bg,sc,amp,angular=m.fields(b,t)
                    if arm=='native':v=b
                    if arm=='standalone':v=m.standalone(t)
                    if arm=='complement':v=b+.2*bg
                    if arm=='magnitude':v=b+.2*bg+.2*amp
                    if arm=='phase':v=b+.35*angular
                    if arm=='combo':v=b+.2*bg+.2*amp+.35*angular
                    e=v-target;avg=e.mean(2,keepdim=True)
                    scores=torch.stack([e.square().mean((1,2,3,4)),avg.square().mean((1,2,3,4)),(e-avg).square().mean((1,2,3,4))],1).cpu().numpy()
                    performance.extend(dict(role=role,file=r['file'],start=r['start'],arm=arm,first=t+1,mse=sc[0],mean_error=sc[1],fluct_error=sc[2]) for r,sc in zip(part,scores))
                    hs[arm]=v
    pd.DataFrame(out).to_csv(OUT/'clock_probe.csv.gz',index=False)
    pd.DataFrame(performance).to_csv(OUT/'direct_probe.csv.gz',index=False)
    d=pd.DataFrame(performance)
    for role in ('fit','dev'):
        for lo,hi in [(1,200),(161,200),(1,800),(761,800)]:
            s=d[(d.role==role)&d['first'].between(lo,hi)].groupby('arm').mse.mean()
            print(role,lo,hi,(100*(1-s/s.native)).round(2).to_dict(),flush=True)
    d=pd.DataFrame(out)
    print(d[d.role=='dev'].groupby(['first','mix']).cosine.mean().unstack().iloc[[0,4,9,19,39,59]],flush=True)
if __name__=='__main__':probe()
