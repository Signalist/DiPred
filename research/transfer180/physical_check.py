"""Independently reconstruct state provenance, direction constraints and physical scores."""
import numpy as np
import pandas as pd
from .separate import *

@torch.no_grad()
def run():
    lock=load(HERE/'protocol/deploy.json')['A'];verified=[]
    for name,row in lock['arms'].items():
        if row['spec']['family']!='separate':continue
        for seed in SEEDS:
            setup(seed);m=PhysicalHeads(seed,row['spec'],HERE/row['checkpoints'][str(seed)]['path'])
            folder=CACHE/'outer/A'/name/str(seed);rc=pd.read_csv(folder/'receipts.csv.gz')
            fields=np.memmap(folder/'fields.f32','f4','r').reshape(-1,2,2,20,32,64)
            states=np.memmap(folder/'states.f32','f4','r').reshape(-1,2,20,32,64)
            ms=np.load(folder/'leads.npz')['metrics'];n=0;small=10.;large=-10.
            for i,r in enumerate(episodes('outer')):
                obs=Observations(r);h=a=obs.h;st=torch.zeros_like(h);last=r['initial']
                for k in range(9):
                    j=9*i+k;b,z=fields[j];s=states[j];rec=rc.iloc[j]
                    assert (rec.file,rec.start,rec.k,rec.h,rec.revealed)==(r['file'],r['start'],k,last,0)
                    assert rec.issue_frame==20+20*k and abs(rec.issue_time-r['issue_time']-20*k*r['dt'])<1e-6
                    assert sha(b.tobytes())==rec.b and sha(z.tobytes())==rec.z and sha(s.tobytes())==rec.next_state
                    last=rec.next_state
                    tb=torch.from_numpy(b.copy()).cuda()[None]
                    oz,os=m.fields(h,tb,a,st,k)
                    assert sha(host(oz).tobytes())==rec.z and sha(host(os).tobytes())==last
                    c=host(m.parent.delta(h,tb,a,st,k))[0].astype('d')
                    sel=np.abs(c)>1e-3
                    if np.any(sel):
                        scale=(s.astype('d')-b)[sel]/c[sel]
                        small=min(small,scale.min());large=max(large,scale.max())
                    y=host(obs.label(k))[0].astype('d');err=y-b;dz=z.astype('d')-b
                    actual=np.stack([v.mean((-1,-2)) for v in (err**2,(y-z)**2,2*err*dz,dz**2)],-1)
                    np.testing.assert_allclose(actual,ms[j],rtol=1e-10,atol=1e-15)
                    st=os-tb;h=os;n+=1
            assert .4999<=small<=large<=1.5001
            verified.append(dict(arm=name,seed=seed,blocks=n,min_state_gain=small,max_state_gain=large))
    save(RESULTS/'A/feedback-verification.json',verified)

if __name__=='__main__':run()
