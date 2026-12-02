"""Test whether changing cross-frame precision creates a useful waveform beyond optimal amplitude."""
import argparse

import pandas as pd
import torch

from .data import ROOT
from .error_chain import ResidualChain, TAG, paths, sequence, solve
from .residual_change_data import cache_path


@torch.inference_mode()
def evaluate(seed,width,role):
    net=ResidualChain(width,"joint").eval()
    ck=torch.load(paths("joint",seed,width)[0],map_location="cpu")
    net.load_state_dict(ck["model"])
    ds=torch.load(cache_path(seed,role),map_location="cpu")
    assert ds["config"]["pool"]==ck["config"]["pool"]
    rows=[]
    for i in range(0,len(ds["x"]),4):
        x,e,base=(ds[k][i:i+4] for k in ("x","e","mse"))
        n,t=e.shape[:2]
        v,(u,b,a,w)=sequence(net,x)
        incoming=torch.cat((torch.zeros_like(v[:,:1,:,:1]),v[:,:-1,:,-1:]),1).flatten(0,1)
        u,b,a,w=(z.flatten(0,1) for z in (u,b,a,w))
        target=e.flatten(0,1)-u
        def direction(scale):
            off,coef=solve(u,b,a,w*scale,"joint")
            return off+coef*incoming-u
        nominal=direction(1)
        def optimal_gain(d,nonnegative):
            dot=(target.double()*d).mean(2)
            energy=d.double().square().mean(2)
            alpha=dot/energy.clamp_min(1.e-20)
            if nonnegative:alpha=alpha.clamp_min(0)
            return 2*alpha*dot-alpha.square()*energy
        scalar=optimal_gain(nominal,True)
        unconstrained=optimal_gain(nominal,False)
        menu=[direction(s) for s in (.25,1.,4.,16.)]
        best=torch.stack([optimal_gain(d,True) for d in menu]).amax(0)
        magnitude_and_sign=torch.stack([optimal_gain(d,False) for d in menu]).amax(0)
        menu_gain=torch.stack([(2*target.double()*d-d.double().square()).mean(2) for d in menu]).amax(0).clamp_min(0)
        assert torch.all(best>=scalar-1.e-11)
        values=torch.stack([z.mean((1,2,3)).view(n,t) for z in (scalar,best,unconstrained,magnitude_and_sign,menu_gain)],2)
        for ep,power,row in zip(ds["config"]["episodes"][i:i+4],base.tolist(),values.tolist()):
            for j,(den,vals) in enumerate(zip(power,row)):
                rows.append(dict(file=ep[0],origin=ep[1],condition=ep[2],t=20*j,base=den,
                     **dict(zip(("nominal_magnitude","joint_magnitude","nominal_signed","joint_signed","menu_only"),vals))))
    d=pd.DataFrame(rows);summary=[]
    for lo,hi in ((1,20),(21,40),(21,200),(161,200)):
        by=d[(d.t>=lo-1)&(d.t<hi)].groupby(["condition","file"]).mean(numeric_only=True).groupby(level=0).mean()
        for cond,s in [("equal_Re",by.mean()),*by.iterrows()]:
            summary.append(dict(lo=lo,hi=hi,condition=cond,nominal_magnitude_gain_pp=100*s.nominal_magnitude/s.base,
                         menu_only_gain_pp=100*s.menu_only/s.base,direction_pp=100*(s.joint_magnitude-s.nominal_magnitude)/s.base,
                         signed_direction_pp=100*(s.joint_signed-s.nominal_signed)/s.base))
    stem=ROOT/"results"/f"{TAG}_direction_w{width}_{seed}_{role}"
    d.to_csv(str(stem)+".csv.gz",index=False)
    pd.DataFrame(summary).to_csv(str(stem)+"_summary.csv",index=False)


if __name__=="__main__":
    torch.set_num_threads(2)
    p=argparse.ArgumentParser();p.add_argument("--seeds",nargs="+",type=int,default=[42,7]);p.add_argument("--width",type=int,default=12)
    a=p.parse_args()
    for s in a.seeds:evaluate(s,a.width,"dev")
