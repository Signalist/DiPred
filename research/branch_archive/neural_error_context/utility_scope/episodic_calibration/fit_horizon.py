"""Train the signed readout with the differentiable within-window response."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from calibrator import strip_context
from fit_calibrator import coverage_weights, term
from fit_probe import SampleWindows, relative_energy, retained
from fit_proposal import CENTER, SCOPES, SEEDS
from fit_readout import combine, rows
from horizon_data import horizon_cache
from horizon_model import ARMS,HorizonResponse
from kinematics_data import device, digest
from readout_data import FIT, VALID, load_data
from support_data import HERE


def packed(features, context, roles):
    for r in roles:
        assert features[r]["meta"]==context[r]["meta"]
    p=combine(CENTER,roles,features)
    p["feat"]=strip_context(p["feat"])
    for field in ("norm","target"):
        p[field]=p[field][...,:2]
    for k in ("key","aligned","misplaced"):
        p[k]=torch.cat([context[r][k] for r in roles]).cuda()
    return p,rows(roles,features).assign(prior=p["risk"].cpu().numpy())


def subnet(net,p,ix,arm):
    return net(p["feat"][ix],p["scale"][ix],p["key"][ix],p["aligned"][ix],p["misplaced"][ix],arm)


@torch.no_grad()
def valid(net,va,rows,ids,arm):
    net.eval()
    values=[]
    for i in range(0,len(ids),32):
        ix=ids[i:i+32]
        c,_,_=subnet(net,va,ix,arm)
        values.extend((va["risk"][ix]+term(va,ix,c).sum(-1).mean((1,2))).cpu().tolist())
    return relative_energy(values,rows.iloc[ids])


def fit(scope,seed,budget,tr,va,tm,vm,identities,arms):
    train,verify=(retained(m,scope) for m in (tm,vm))
    w=coverage_weights(tm,train)
    folder=HERE/f"horizon_{scope}_{seed}"
    folder.mkdir(exist_ok=True)
    width=tr["feat"].shape[-1]
    for arm in arms:
        torch.manual_seed(seed)
        n=HorizonResponse(width).cuda()
        opt=torch.optim.AdamW(n.parameters(),lr=.0015,weight_decay=.0005)
        s=SampleWindows(tm,train,seed)
        best=float("inf")
        log=[]
        seen=hashlib.sha256()
        path=folder/f"{arm}.pt"
        for step in range(budget+1):
            row=dict(step=step)
            if step%150==0:
                value=valid(n,va,vm,verify,arm)
                row["selection"]=value
                if value<best:
                    best,selected=value,step
                    torch.save(dict(width=width,arm=arm,state=n.state_dict(),
                                    parameters=sum(p.numel() for p in n.parameters())),path)
            if step<budget:
                n.train()
                ix=s.draw()
                seen.update(ix.tobytes())
                amp,attention,moment=subnet(n,tr,ix,arm)
                risk=term(tr,ix,amp).sum(-1).mean((1,2))
                loss=(risk/w[ix]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(n.parameters(),3)
                opt.step()
                row.update(risk=float((tr["risk"][ix]+risk).mean()),loss=float(loss.detach()),
                           grad=float(grad),body_grad=float(n.encoder[0].weight.grad.norm()),
                           attention=float(attention.amax(-1).mean()), moments=float(moment.abs().mean()),
                           amplitude=float(amp.square().mean().sqrt()))
            log.append(row)
        assert log[0]["amplitude"]==0 and max(x["body_grad"] for x in log[1:6])>0 and np.isfinite(best)
        pd.DataFrame(log).to_csv(folder/f"{arm}_training.csv",index=False)
        desc=dict(scope=scope,arm=arm,seed=seed,steps=budget,selected=selected,validation=best,
                  sha=digest(path),training_windows=len(train),selected_windows=len(verify),
                  model=digest(HERE/"horizon_model.py"),fitter=digest(HERE/"fit_horizon.py"),
                  sampler=seen.hexdigest(),data=identities)
        path.with_suffix(".json").write_text(json.dumps(desc,indent=2)+"\n")
        print(scope,seed,arm,selected,round(best,7),flush=True)


def run(scopes,seeds,steps,arms):
    device()
    torch.backends.cuda.matmul.allow_tf32=False
    features={r:load_data(r,None) for r in FIT+VALID}
    context={r:horizon_cache(r) for r in FIT+VALID}
    identity={r:dict(query=features[r]["identity"],context=context[r]["identity"]) for r in FIT+VALID}
    (tr,tm),(va,vm)=(packed(features,context,r) for r in (FIT,VALID))
    for scope in scopes:
        for seed in seeds:
            fit(scope,seed,steps,tr,va,tm,vm,identity,arms)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scopes",nargs="+",choices=SCOPES,default=SCOPES)
    p.add_argument("--seeds",nargs="+",choices=SEEDS,type=int,default=(42,))
    p.add_argument("--steps",type=int,default=1200)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    a=p.parse_args()
    run(a.scopes,a.seeds,a.steps,a.arms)
