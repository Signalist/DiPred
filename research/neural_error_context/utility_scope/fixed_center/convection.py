"""Issue and score the pre-registered frozen-center candidate on a new simulation system."""
import gzip
import json
import sys
from pathlib import Path
import pandas as pd
import torch
from issue_fixed import FixedSuite,ROOT
from score_panel import Suite
from fixed_history.core import FixedHistory
from cohorts.rayleigh.rb_panel import iteration,verified,REPO
from physical_metrics import rows as physical_rows
from fit_state import device
from common import legal
from queries import query
from scoring import empirical_crps
from state_data import file_hash

@torch.inference_mode()
def run():
    device();stamp=verified();original=Suite();fixed=FixedSuite();hist={s:FixedHistory(s) for s in (42,7,109)}
    leads=ROOT/'convection_point.csv.gz';prob=ROOT/'convection_probability.csv.gz'
    with gzip.open(str(leads)+'.partial','wt') as out,gzip.open(str(prob)+'.partial','wt') as qout:
        for i,(obs,y,rs) in enumerate(iteration()):
            x,b,v=(obs[k].cuda() for k in ('x','b','v'));y=y.cuda()
            former,laws=original.forward(obs,i);bank=original.bank(x,b,v)
            added=fixed(x,bank)
            for seed,net in hist.items():
                h,hc,_=net.from_bank(x,bank,details=True)
                added['fixed_history_'+str(seed)]=h
            added['fixed_history_center']=hc
            assert torch.equal(former['matched_affine_1200'],added['matched_affine_1200'])
            former.update(added)
            rows=[]
            for name,z in former.items():rows.extend(physical_rows(rs,name,z,y,former['matched_affine_1200']))
            pd.DataFrame(rows).to_csv(out,index=False,header=i==0)
            law=original.ev.priors['separable'];sigma=law.scale(legal(x,b,v))
            noise=law.sample(sigma,32,torch.Generator(device='cuda').manual_seed(18307+i))
            for name in ('fixed_signed_42','fixed_raw_42','fixed_power_42','fixed_history_42'):
                laws[name]=query(noise+(added[name]-v)[None])
            truth=query(y-v);original.ev.out=[]
            for name,qs in laws.items():
                lo,hi=torch.quantile(qs,qs.new_tensor([.05,.95]),dim=0)
                original.ev.scores(rs,name,32,truth,empirical_crps(qs,truth),lo,hi)
            pd.DataFrame(original.ev.out).to_csv(qout,index=False,header=i==0)
            print(rs[0]['file'],len(rs),len(rows),stamp,flush=True)
    for path in (leads,prob):Path(str(path)+'.partial').replace(path)
if __name__=='__main__':run()
