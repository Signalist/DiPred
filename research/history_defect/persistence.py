"""Post-assessment falsification. No fitting or selection on the external trajectories."""
import torch
import numpy as np
import pandas as pd
from .score import data,network,check_lock,ROLES
from .train import CFG,OUT,DEVICE,setup
from .observer import defects
from .analyze import pair
from research.residual_mechanism.score import metric,Writer
from research.residual_mechanism.analyze import reductions


@torch.inference_mode()
def run(proto):
    h,b,y=data(proto,"fit")[0]
    direction=(h[:,:,-1:].double()-b.double())
    coef=float(((y.double()-b.double())*direction).sum()/direction.square().sum())
    folder=OUT/proto
    nets={s:network(proto,s,"Response-physical") for s in CFG["seeds"]}
    paired=[]
    for role in ROLES[proto]:
        (h,b,y),cases=data(proto,role)
        path=folder/(role+"-persistence.csv.gz")
        writer=Writer(path)
        for i in range(0,len(h),4):
            sl=slice(i,i+4)
            a,bb,yy=[v[sl].to(DEVICE) for v in (h,b,y)]
            e=yy.double()-bb.double()
            pull=a[:,:,-1:].double()-bb.double()
            stationary=-torch.diff(bb,dim=2,prepend=a[:,:,-1:])
            descriptor=defects(a.double(),bb.double()).to(bb)
            writer.add("last-observation",0,cases[sl],metric(e,pull))
            writer.add("fit-scalar-pull",0,cases[sl],metric(e,coef*pull))
            for seed,net in nets.items():
                head,resp=net.components(a,bb,descriptor)
                writer.add("zero-local-dynamics",seed,cases[sl],metric(e,head+net.response(stationary)))
                delta=(head+resp).double()
                # Orthogonal split of the issued correction, using H,B and its own output only.
                beta=(pull*delta).sum((1,2,3,4),keepdim=True)/pull.square().sum((1,2,3,4),keepdim=True).clamp_min(1e-28)
                writer.add("pull-component",seed,cases[sl],metric(e,beta*pull))
                writer.add("orthogonal-component",seed,cases[sl],metric(e,delta-beta*pull))
        writer.close()
        stats=reductions(path)[0]
        ref=pd.read_csv(folder/"trajectory.csv.gz")
        ref=ref[(ref.role==role)&ref.arm.isin(["Native","Response-physical"])]
        paired.append(pair(pd.concat([stats,ref]),["Native","Response-physical"]).assign(role=role,fit_coef=coef))
    pd.concat(paired).to_csv(folder/"persistence-paired.csv",index=False)


if __name__=="__main__":
    setup();check_lock()
    for proto in ROLES:
        run(proto)
