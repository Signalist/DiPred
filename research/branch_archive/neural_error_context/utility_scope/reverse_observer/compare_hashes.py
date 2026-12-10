"""Compare each scored frame with registered peers and all available older projected windows."""
import hashlib
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from issued import HERE,bundle
from cohorts.ntnu.new_panel import ROLES, verified, iteration
from lineage import base_index,frameids
from dataset_v5 import pathset
from state_data import file_hash

def run():
    new={}
    for role in ROLES:
        verified(role)
        for inp,y,rows in iteration(role):
            for x,t,r in zip(inp['x'],y,rows):
                k=(role,r['file'])
                new.setdefault(k,{})[r['origin']]=torch.cat((x,t),1)
    if not new:raise RuntimeError('No eligible facility windows')
    reg={k:set().union(*(frameids(v[:,:20],v[:,20:]) for v in vs.values())) for k,vs in new.items()}
    reverse=defaultdict(set)
    for k,hs in reg.items():
        for h in hs:reverse[h].add(k)
    outside=defaultdict(set)
    def prior(h,old):
        for k in reverse.get(h,()):outside[k,old].add(h)
    for h,olds in base_index().items():
        if h in reverse:
            for old in olds:prior(h,str(tuple(old)))
    for role in ('sim_fit','sim_validation','confirmation','replication'):
        for p,r,_ in pathset(role):
            assert file_hash(p)==r['sha256']
            q=torch.load(p,map_location='cpu')
            for x,y in zip(q['x'],q['y']):
                for h in frameids(x,y):
                    if h in reverse:prior(h,role+'/'+r['file'])
    for role in ('train','valid','well_confirmation','well_replication','seoul','convection'):
        q=bundle(role);x,_,y=q['data']
        for a,b,r in zip(x,y,q['rows']):
            for h in frameids(a,b):
                if h in reverse:prior(h,role+'/'+r['file'])
    rows=[];drop=set()
    for (a,b),(k,l) in combinations(new,2):
        h=len(reg[a,b]&reg[k,l])
        av=torch.cat(list(new[a,b].values()),1)
        bv=torch.cat(list(new[k,l].values()),1)
        close=np.nan
        if av.shape==bv.shape:
            av,bv=av.double(),bv.double()
            close=float(((av-bv).square().mean()/(.5*(av.square()+bv.square()).mean()).clamp_min(1e-30)).sqrt())
        rows.append(dict(role=k,file=l,other_role=a,other_file=b,shared_frames=h,aligned_relative_rms=close))
        if h>=5:drop.add((k,l))
    for ((k,l),old),hs in outside.items():
        rows.append(dict(role=k,file=l,other_role='prior',other_file=old,shared_frames=len(hs)))
        if len(hs)>=5:drop.add((k,l))
    pd.DataFrame(rows).to_csv(HERE/'facility_overlap_pairs.csv',index=False)
    pd.DataFrame([dict(role=k,file=l,eligible_windows=len(new[k,l]),unique_projected_frames=len(reg[k,l]),content_screened=(k,l) not in drop) for k,l in new]).to_csv(HERE/'facility_overlap_files.csv',index=False)
    print(len(new),len(drop),max((len(x) for x in outside.values()),default=0))
if __name__=='__main__':run()
