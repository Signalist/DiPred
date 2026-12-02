"""Constrain truth-selected waveform amplitude to a measured source scale and share it across spatial tiles."""
import argparse

import pandas as pd
import torch
from torch.nn.functional import avg_pool2d

from .data import ROOT
from .error_chain import ResidualChain, paths, sequence, solve
from .residual_change_data import cache_path


@torch.inference_mode()
def test(seed):
    net=ResidualChain(12,"joint")
    ck=torch.load(paths("joint",seed,12)[0],map_location="cpu")
    net.load_state_dict(ck["model"]);net.eval()
    train=torch.load(cache_path(seed,"fit"),map_location="cpu")
    # One fixed physical RMS per seed from measured five-frame source errors; average files within Re first.
    re=torch.tensor([ep[2] for ep in train["config"]["episodes"]])
    mean_sq=train["e"].square().mean((1,2,3,4,5))
    rms=float(torch.stack([mean_sq[re==c].mean() for c in re.unique()]).mean().sqrt())
    del train
    dev=torch.load(cache_path(seed,"dev"),map_location="cpu")
    assert ck["config"]["pool"]==dev["config"]["pool"]
    all_rows=[]
    for i in range(0,len(dev["x"]),4):
        x,e,base=(dev[k][i:i+4] for k in ("x","e","mse"))
        n,t=e.shape[:2]
        z,parts=sequence(net,x)
        parent=torch.cat((torch.zeros_like(z[:,:1,:,:1]),z[:,:-1,:,-1:]),1).flatten(0,1)
        u,b,a,w=(v.flatten(0,1) for v in parts)
        target=e.flatten(0,1)-u
        dirs=[]
        for s in (.25,1.,4.,16.):
            bias,fac=solve(u,b,a,w*s,"joint")
            d=(bias+fac*parent-u).double()
            k=d/(d.square().mean(2,keepdim=True)+1.e-4).sqrt()
            dirs.append(torch.cat(((2*target*d-d.square()).mean(2),
                                   ((target-d)*k).mean(2),k.square().mean(2)),1))
        for side in (1,4,8,16):
            pooled=torch.stack([avg_pool2d(v,side) for v in dirs])
            default,cov,energy=pooled.chunk(3,dim=2)
            for fraction in (.05,.25,1.):
                amp=(cov/energy.clamp_min(1e-20)).clamp(-rms*fraction,rms*fraction)
                vals=default+2*amp*cov-amp.square()*energy
                nominal=vals[1].mean((1,2,3)).reshape(n,t)
                best=vals.amax(0).mean((1,2,3)).reshape(n,t)
                assert (best>=nominal-1e-10).all()
                for ep,br,one,menu in zip(dev["config"]["episodes"][i:i+4],base.tolist(),nominal.tolist(),best.tolist()):
                    for j,(den,orig,new) in enumerate(zip(br,one,menu)):
                        all_rows.append(dict(seed=seed,file=ep[0],origin=ep[1],condition=ep[2],t=20*j,rms=rms,tile=side,
                                             cap_rms=fraction,base=den,nominal_gain=orig,shape_gain=new))
    rows=pd.DataFrame(all_rows)
    rows.to_csv(ROOT/"results"/f"error_chain_limits_{seed}.csv.gz",index=False)
    sums=[]
    for (tile,cap),d in rows.query('20<=t<200').groupby(["tile","cap_rms"]):
        by=d.groupby(["condition","file"])[["base","nominal_gain","shape_gain"]].mean().groupby(level=0).mean()
        for cond,v in [("equal_Re",by.mean()),*by.iterrows()]:
            sums.append(dict(seed=seed,condition=cond,tile=tile,cap_rms=cap,source_rms=rms,
                             nominal_pp=100*v.nominal_gain/v.base,shape_pp=100*v.shape_gain/v.base,
                             direction_pp=100*(v.shape_gain-v.nominal_gain)/v.base))
    pd.DataFrame(sums).to_csv(ROOT/"results"/f"error_chain_limits_{seed}_summary.csv",index=False)


if __name__=="__main__":
    torch.set_num_threads(2)
    p=argparse.ArgumentParser();p.add_argument("--seeds",type=int,nargs="+",default=[42,7]);args=p.parse_args()
    for seed in args.seeds:test(seed)
