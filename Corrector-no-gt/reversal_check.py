"""Development-only post-freeze sensitivity: reverse time while retaining all lag-increment energies."""
import json
import numpy as np
import pandas as pd
import torch
from analog import features
from bridge import Bridged
from correct import stage
from distribution import MEMBERS
from flow import ROOT,RESULTS,Native,blocks,cases,fields,table
from motion_bank import Sampler


class Reversed(Bridged):
    def __call__(self,init,h,b,t):
        if t==0:
            self.current_seed=self.seed+65537*self.count
            self.count+=1
            self.ep=self.sampler.episode(init,self.current_seed)
        f=features('analogsplit',self.ep[0],init,h,b,self.sampler.bank)
        mean=torch.einsum('bctyxk,ck->bctyx',f,self.w[stage(t)])
        inc=self.sampler.innovation(self.ep,t,'resordered',self.current_seed)
        return mean+inc.flip(2)


def run():
    native=Native()
    sampler=Sampler()
    actions=[Reversed('bridgeoff',k,sampler) for k in MEMBERS]
    rows=cases('development',[400,40],400)
    out=[]
    max_diff=0
    for i in range(0,len(rows),6):
        batch=rows[i:i+6]
        init=fields(batch,0,20)
        ep=sampler.episode(init,11)
        z=sampler.innovation(ep,20,'resordered',11).double()
        rev=z.flip(2)
        for lag in range(1,20):
            delta=lambda x:(x[:,:,lag:]-x[:,:,:-lag]).square().mean(2)
            max_diff=max(max_diff,float((delta(z)-delta(rev)).abs().max()))
        paths=torch.stack([torch.cat([p for _,_,_,p in blocks(native,init,400,20,act)],2) for act in actions])
        y=fields(batch,20,400)
        for t in range(0,400,20):
            p=paths[:,:,:,t:t+20]
            obs=y[:,:,t:t+20]
            err=p-obs
            vals=dict(single_mse=err.square().mean((2,3,4,5)).mean(0),
                      ensemble_mse=(p.mean(0)-obs).square().flatten(1).mean(1))
            for lag in [1,5,10]:
                vp=(p[:,:,:,lag:]-p[:,:,:,:-lag]).abs().mean(0)
                vt=(obs[:,:,lag:]-obs[:,:,:-lag]).abs()
                vals[f'variogram{lag}']=(vp-vt).square().flatten(1).mean(1)
            jump=p[:,:,:,0]-(paths[:,:,:,t-1] if t else init[:,:,-1][None])
            measured=obs[:,:,0]-(y[:,:,t-1] if t else init[:,:,-1])
            vals['jump_mse']=(jump-measured).square().mean((2,3,4)).mean(0)
            for j,r in enumerate(batch):
                out.append(dict(arm='reversed',file=r['file'],start=r['start'],first=t+1,
                              **{k:float(v[j]) for k,v in vals.items()}))
    table(RESULTS/'development_reversal.csv',out)
    assert max_diff<1e-12
    d=pd.DataFrame(out)
    ref=pd.read_csv(RESULTS/'development_distribution_bridge.csv')
    ref=ref[(ref.arm=='bridgeoff')&(ref['first']<=200)].groupby('file').mean(numeric_only=True)
    rev=d[d['first']<=200].groupby('file').mean(numeric_only=True)
    effect={}
    for k in vals:
        a=ref[k].values
        b=rev[k].values
        ix=np.random.default_rng(413).integers(0,len(a),size=(5000,len(a)))
        ci=np.quantile(100*(1-a[ix].mean(1)/b[ix].mean(1)),[.025,.975])
        effect[k]=dict(gain_forward_vs_reverse=100*(1-a.mean()/b.mean()),low=ci[0],high=ci[1],wins=int((a<b).sum()))
    (RESULTS/'development_reversal_summary.json').write_text(json.dumps(dict(max_lag_energy_difference=max_diff,
            scope='Development only after final freeze. Same fields and within-block lag energies. Whole-rollout differences also include reordering at window edges.',
            effects=effect),indent=2)+'\n')
    print(effect)


if __name__=='__main__':
    with torch.no_grad():
        run()
