"""Identify repeated physical issues, verify source manifests and record flow variation."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from .common import *


def run():
    outputs=[];roles={}
    for role in ('fit','selection','assessment','external','long'):
        (h,b,y),ids,prev,clock=stream(role)
        info={}
        if role=='long':
            for r in read_json(OUT/'long-cache.json')['files']:
                assert digest(CACHE/(r['file']+'.pt'))==r['sha']
                info[r['file']]=r['sha']
        else:
            for r in data.files(role):
                cachefile=data.CACHE/(r['file']+'.pt')
                assert digest(cachefile)==r['sha']
                info[r['file']]=r['sha']
            if role=='external':
                for r in read_json(data.OUT/'external-stream.json')['files']:
                    assert digest(data.CACHE/'external-stream'/(r['file']+'.pt'))==r['sha'] and r['parent']==info[r['file']]
        roles[role]=sorted(set(q[0] for q in ids))
        yflat=flat(y)
        for i,(f,group,start,_) in enumerate(ids):
            assert (int(prev[i])==i-1 if start else int(prev[i])==-1)
            if start:
                assert ids[i-1][0]==f and start-ids[i-1][2]==L and torch.equal(h[i],y[i-1,-1])
            movement=yflat[i].double().diff(dim=1,prepend=h[i,:,-1:].double()).square().mean()
            hold=(yflat[i]-h[i,:,-1:]).double().square().mean()
            outputs.append(dict(role=role,file=f,group=group,start=start,issue=float(clock[i]),
                reveal=float(clock[i])+DT*L,source=start-L if start else None,H=gpu_hash(h[i]),
                B=gpu_hash(b[i]),Y=gpu_hash(y[i]),cache_sha=info[f],step_energy=float(movement),persistence=float(hold)))
    assert all(set(names).isdisjoint(others) for i,names in enumerate(roles.values()) for others in list(roles.values())[i+1:])
    pd.DataFrame(outputs).to_csv(OUT/'sources.csv.gz',index=False)
    save_json(OUT/'source-config.json',dict(registration=roles,backbone=read_json(data.OUT/'fit-cache.json')['native'],
              fit_norm=read_json(data.OUT/'norm.json'),parent_locks={p:digest(data.OUT/p) for p in
                ('fit-cache.json','selection-cache.json','assessment-cache.json','external-cache.json','external-stream.json','selection.json','C-lock.json')}))

if __name__=='__main__':setup();run()
