"""Diagnostic-only multi-step learning conditional on ONE known initial residual."""
import numpy as np
import pandas as pd
import torch
from .record import OUT,SEEDS,experiment
from .state import State
from .state_train import dataset
from research.temporal_residual.data import simple


def rollout(net,x,t,known):
    c,init=net.prepare(x)
    p=t[:,:,0] if known else init[:,0]
    out=[p]
    for j in range(1,20):
        p=net.advance(c[:,j],p);out.append(p)
    return torch.stack(out,2),init[:,0]


def main():
    seed=271;spec=simple(SEEDS[seed]);fit=dataset("fit",spec);val=dataset("calibration",spec)
    for kind in ("S-LR","S-NR"):
        with experiment("ANCH-"+kind,kind+"-271-1000","Does a clean initial state during multi-step training retain memory?",dict(seed=seed,simple_seed=42,batch=6,steps=1000,lr=.001,known_training_state="first frame only")) as stat:
            torch.manual_seed(seed);net=State(kind).cuda()
            gen=torch.Generator().manual_seed(10000+seed);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
            for _ in range(1000):
                ids=torch.randint(len(fit[0]),(6,),generator=gen)
                p,ini=rollout(net,fit[0][ids],fit[1][ids],True)
                e=fit[1][ids]
                l=((p[:,:,1:]-e[:,:,1:]).square().mean()*19+(ini-e[:,:,0]).square().mean())/20
                opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            rows=[]
            with torch.no_grad():
                for i in range(0,len(val[0]),6):
                    x,t,m=val[0][i:i+6],val[1][i:i+6],val[2][i:i+6]
                    for known in (False,True):
                        p,_=rollout(net,x,t,known)
                        errors=(p-t).square().mean((1,3,4))*.02**2
                        base=t.square().mean((1,3,4))*.02**2
                        for meta,err,ref in zip(m,errors.tolist(),base.tolist()):
                            for j,(a,b) in enumerate(zip(err,ref),1):
                                rows.append((meta["file"],meta["start"],known,j,a,b))
            dest=OUT/"oracle"/f"OFFLINE-anchor-{kind}.csv.gz"
            pd.DataFrame(rows,columns="file start true_init lead mse simple_mse".split()).to_csv(dest,index=False)
            torch.save(net.state_dict(),OUT/"oracle"/f"anchor-{kind}.pt");stat["result"]=dest.name

if __name__=="__main__":main()
