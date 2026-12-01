"""Measure the actual variable-call implementation on source development after registration."""
import copy
import time
import numpy as np
import torch
from reliability.backbone import configure
from .data import OUT,WEIGHTS,cases,read,save
from .followup import ConditionalHandoff,verify
def main():
    verify();configure();net=ConditionalHandoff(42);orig=copy.deepcopy(net.cfg);rows=cases('forced_dev')
    selected={}
    for row in rows:
        x=read([row],0,20)
        _,count,_=net(x,400);selected.setdefault(int(count.item()),row)
        if len(selected)==2:break
    results=[]
    for mode in ('threshold','always_short','always_long'):
        for sign,row in selected.items():
            net.cfg=copy.deepcopy(orig)
            if mode!='threshold':
                net.cfg['model']['cut']=1e30 if mode=='always_short' else -1e30
            x=read([row],0,20)
            for H in (200,1200):
                net(x,H);times=[]
                for _ in range(7):
                    torch.cuda.synchronize();t=time.perf_counter();_,count,branch=net(x,H);torch.cuda.synchronize()
                    times.append(time.perf_counter()-t)
                results.append(dict(mode=mode,file=row['file'],start=row['start'],long_branch=bool(branch.item()),
                                    calls=int(count.item()),horizon=H,seconds=times))
    paths=[WEIGHTS/'fno_forced_42.pt',WEIGHTS/'analog_forced.pt',OUT/'stopping_forced_42.json']
    save(OUT/'stopping_cost.json',dict(seed=42,gpu=torch.cuda.get_device_name(),bytes=sum(p.stat().st_size for p in paths),rows=results))
if __name__=='__main__':main()
