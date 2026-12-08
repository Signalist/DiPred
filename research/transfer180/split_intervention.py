"""Cancel publication or physical feedback separately at each window of the selected dual design."""
import numpy as np
import pandas as pd
from .separate import *
from .mechanisms import mse
from .diagnose import contrasts

@torch.no_grad()
def run():
    task='A';name='split_dual'
    cfg=load(HERE/'protocol/deploy.json')[task]['arms'][name];rows=[]
    for seed in SEEDS:
        setup(seed);net=PhysicalHeads(seed,cfg['spec'],HERE/cfg['checkpoints'][str(seed)]['path']);nat=Native()
        folder=CACHE/'outer'/task/name/str(seed)
        fields=np.memmap(folder/'fields.f32','f4','r').reshape(-1,9,2,2,20,32,64)
        for i,r in enumerate(episodes('outer')):
            obs=Observations(r);a=obs.h;truth=[obs.label(j) for j in range(9)]
            b,z=[torch.from_numpy(fields[i,:,j].copy()).cuda() for j in (0,1)]
            actual=[mse(y,z[j:j+1]) for j,y in enumerate(truth)]
            for cut in range(9):
                h=b[cut:cut+1];st=torch.zeros_like(h)
                for k in range(cut,9):
                    if k==cut:
                        pub=mse(truth[k],h);feed=actual[k]
                    else:
                        base=nat(h);issued,h=net.fields(h,base,a,st,k);st=h-base
                        pub=actual[k];feed=mse(truth[k],issued)
                    rows.append(dict(domain=r['domain'],file=r['file'],start=r['start'],seed=seed,
                                      cut=cut,k=k,applied=actual[k],no_publication=pub,no_feedback=feed))
    out=pd.DataFrame(rows);out.to_csv(RESULTS/'A/split-intervention.csv.gz',index=False)
    out['horizon']=np.where(out.k==out.cut,'current','future')
    summary=[]
    for key in ('no_publication','no_feedback'):
        contrasts(out,['cut','horizon'],'applied',key,key,summary)
    pd.DataFrame(summary).to_csv(RESULTS/'A/split-intervention-summary.csv',index=False)

if __name__=='__main__':run()
