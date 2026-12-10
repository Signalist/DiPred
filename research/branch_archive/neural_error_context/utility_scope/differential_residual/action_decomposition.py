"""Check whether an issued update adds more than changing candidate weights."""
import argparse

import numpy as np
import pandas as pd
import torch

from differential_data import HERE,VALID,prepare,bundle,device,minibatch
from differential_model import DefectField,kinematics
from train_differential import AMP
from support_span import span_projection

NAMES = ("base","alignment","energy","utility","fraction_orthogonal")


def physical_cost(e,d,base):
    power=lambda x:x.square().mean(-1)
    alignment = (e*d).mean(-1)
    energy = power(d)
    return torch.stack((power(e),alignment,energy,2*alignment-energy,energy/base.clamp_min(1e-20)),1)


@torch.inference_mode()
def run(arms,budget,seed):
    device()
    models={}
    for arm in arms:
        case=DefectField(arm).cuda().eval()
        from_file=torch.load(HERE/f"{arm}_{seed}_{budget}.pt",map_location="cpu")
        case.load_state_dict(from_file["weights"])
        models[arm]=case
    out=[]
    for role in VALID:
        pack=prepare(role)
        old=bundle(role)
        assert pack["meta"]==old["rows"] and torch.equal(pack["y"],old["data"][2])
        fields=old["data"][1]
        for i in range(0,len(fields),8):
            idx=slice(i,i+8)
            f,y=minibatch(pack,idx,"potential")
            z=fields[idx].cuda()
            base=f[3]
            alternatives=z-base[:,:,None]
            n=len(y)
            for arm,model in models.items():
                with torch.autocast(device_type="cuda",dtype=AMP):
                    p,coarse,local,_=model(*f,details=True)
                update=p-base
                for scale,pre in (("all",lambda a:a),("mean",lambda a:a.mean(2,keepdim=True)),
                                  ("dynamic",lambda a:a-a.mean(2,keepdim=True))):
                    def matrix(v):
                        return pre(v).reshape(n,-1).double()
                    e=matrix(y-base)
                    candidate=torch.stack([matrix(v) for v in alternatives.unbind(2)],-1)
                    d=matrix(update)
                    residual=span_projection(candidate[:,None],d[:,None,:,None])[:,0,:,0]
                    parallel=d-residual
                    acts={"issued":d,"candidate_span":parallel,"orthogonal":residual,
                          "coarse_only":matrix(coarse),"local_only":matrix(local)}
                    power=d.square().mean(-1)
                    direct=(e.square()-(e-d).square()).mean(-1)
                    assert torch.allclose(direct,physical_cost(e,d,power)[:,3],atol=1e-8,rtol=1e-5)
                    for name,v in acts.items():
                        stats=physical_cost(e,v,power).cpu().numpy()
                        for row,metrics in zip(pack["meta"][idx],stats):
                            out.append(dict(row,role=role,model=arm,scale=scale,part=name,**dict(zip(NAMES,metrics))))
        print(role,len(fields),flush=True)
    raw=pd.DataFrame(out)
    raw.to_csv(HERE/"action_windows.csv.gz",index=False)
    labels=["role","domain","rate","model","scale","part"]
    groups=raw.groupby(labels+["file"])[list(NAMES)].mean().groupby(level=labels).mean()
    groups["gain"]=100*groups.utility/groups.base
    groups.to_csv(HERE/"action_domains.csv")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms",nargs="+",default=["potential","direct"])
    p.add_argument("--budget",type=int,default=900)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    run(a.arms,a.budget,a.seed)
