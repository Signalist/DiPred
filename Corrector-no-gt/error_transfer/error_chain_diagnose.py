"""Separate prediction of signed residual changes from selection of how strongly to trust them."""
import argparse

import pandas as pd
import torch
from torch.nn import functional as F

from .data import ROOT
from .error_chain import TAG, actual_change, build, paths, sequence, solve
from .residual_change import dataset


@torch.inference_mode()
def measure(seed,width,role):
    f,last,_=paths("joint",seed,width)
    assert torch.load(last,map_location="cpu")["step"]==480
    net=build("joint",seed,width);net.load_state_dict(torch.load(f,map_location="cpu")["model"])
    d=dataset(seed,role)
    rows=[]
    for j in range(0,len(d["x"]),4):
        x,e,base=(d[k][j:j+4] for k in ("x","e","mse"))
        n,t=e.shape[:2]
        v,(level,change,node,edge)=sequence(net,x)
        true=actual_change(e).flatten(0,1);issued=v.flatten(0,1)
        parent=torch.cat((torch.zeros_like(v[:,:1,:,:1]),v[:,:-1,:,-1:]),1).flatten(0,1)
        u,b,a,w=(z.flatten(0,1) for z in (level,change,node,edge))
        target=e.flatten(0,1)
        def apply(update,weights):
            bias,coef=solve(u,update,a,weights,"joint")
            return bias+coef*parent
        same=apply(b,w)
        assert torch.allclose(issued,same,rtol=3.e-5,atol=2.e-6)
        direct=u
        cases={"as_trained":same,"direct_levels":direct,"no_signed_change":apply(b*0,w),
               "true_change_sign":apply(true.sign()*b.abs(),w),
               "true_change_size":apply(b.sign()*true.abs(),w),"true_change":apply(true,w)}
        # Select the best among five edge strengths at each tile, holding incoming estimates fixed.
        # This upper envelope covers only this finite menu and these frozen histories.
        menu=torch.stack([apply(b,w*s) for s in (0.,.25,1.,4.,16.)])
        for side in (1,4):
            score=(menu-target[None]).square().flatten(0,2)
            if side!=1:score=F.avg_pool3d(score[:,None],(1,side,side))[:,0]
            choice=score.unflatten(0,(len(menu),len(target),2)).argmin(0)
            choice=choice.repeat_interleave(side,-1).repeat_interleave(side,-2)
            cases[f"oracle_precision_menu_tile{side}"]=menu.gather(0,choice[None]).squeeze(0)
        for name,out in cases.items():
            mean=lambda z:z.mean((1,2,3,4))
            g=mean(2*out*target-out.square())
            gain_vs_level=mean((direct-target).square()-(out-target).square())
            gain_vs_trained=mean((issued-target).square()-(out-target).square())
            delta=gain_vs_level.view(n,t)
            values=torch.stack((base,g.view(n,t),delta,gain_vs_trained.view(n,t)),2).tolist()
            for episode,items in zip(d["config"]["episodes"][j:j+4],values):
                for index,vals in enumerate(items):
                    rows.append(dict(file=episode[0],origin=episode[1],condition=episode[2],t=index*20,action=name,
                                     **dict(zip(("base","gain","vs_level","vs_trained"),vals))))
    df=pd.DataFrame(rows);summaries=[]
    for lo,hi in ((1,20),(21,40),(21,200),(161,200)):
        keys=["base","gain","vs_level","vs_trained"]
        files=df[(df.t>=lo-1)&(df.t<hi)].groupby(["action","condition","file"])[keys].mean()
        per=files.groupby(level=[0,1]).mean()
        for action,rr in per.groupby(level=0):
            rr=rr.droplevel(0)
            for cond,m in [("equal_Re",rr.mean()),*rr.iterrows()]:
                summaries.append(dict(action=action,condition=cond,lo=lo,hi=hi,gain_pct=100*m.gain/m.base,
                                      vs_level_pp=100*m.vs_level/m.base,vs_trained_pp=100*m.vs_trained/m.base))
    stem=ROOT/"results"/f"{TAG}_diagnose_w{width}_{seed}_{role}"
    df.to_csv(str(stem)+".csv.gz",index=False)
    pd.DataFrame(summaries).to_csv(str(stem)+"_summary.csv",index=False)


if __name__=="__main__":
    from reliability.backbone import configure
    configure();p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7]);p.add_argument("--width",type=int,default=12)
    a=p.parse_args()
    for seed in a.seeds:measure(seed,a.width,"dev")
