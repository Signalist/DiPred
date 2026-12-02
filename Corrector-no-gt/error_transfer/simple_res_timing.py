"""Test if a time shift of the issued sequence recovers the signed local increment."""
import argparse

import numpy as np
import pandas as pd
import torch

from flow import Native, sha
from .data import Episodes, ROOT
from .full_residual_train import atomic_save
from .simple_res_dynamics import SCALE, initial, paths
from .simple_res_local_signal import PERIODS, Projection, TAG as LOCAL, pool

TAG="simple_res_timing"
OFFSETS=(0,-1,1,-2,2,-3,3,-4,4,-5,5,-6,6)
DEN=2*20*16*32


def project_seq(grid,x):
    b,c,t,h,w=x.shape
    return grid.local(x.transpose(1,2).reshape(b*t,c,h,w)).reshape(b,t,-1)


def align(series,early,target):
    # series[:, 10] is the first forecast frame. The selector sees the six
    # changes ending at forecast frames 2 through 7. The target ends at frame 10.
    offsets=torch.tensor(OFFSETS,device=series.device)
    idx=10+torch.arange(1,7,device=series.device)[None]+offsets[:,None]
    observed=series[:,idx]-series[:,idx-1]
    idx=19+offsets
    future=series[:,idx]-series[:,idx-1]
    batch=torch.arange(len(series),device=series.device)
    prefix=((observed-early[:,None]).square().mean((2,3))).argmin(1)
    oracle=((future-target[:,None]).square().mean(2)).argmin(1)
    zeros=torch.zeros_like(prefix)
    return {mode:(future[batch,i],offsets[i]) for mode,i in (("unshifted",zeros),("early",prefix),("target",oracle))}


def audit():
    gen=torch.Generator(device="cuda").manual_seed(811)
    seq=torch.randn(2,30,7,device="cuda",generator=gen)
    early=seq[:,13:19]-seq[:,12:18]
    pred0=align(seq,early,seq[:,21]-seq[:,20])["early"]
    pred1=align(seq,early,torch.zeros_like(seq[:,0]))["early"]
    assert torch.equal(pred0[0],seq[:,21]-seq[:,20]) and torch.equal(pred0[1],torch.full_like(pred0[1],2))
    assert torch.equal(pred0[0],pred1[0]) and torch.equal(pred0[1],pred1[1])


@torch.inference_mode()
def collect(ds,role,seed,net,native,grid,weights):
    base=weights["base"].cuda()
    clean,op=(v.cuda() for v in weights["measured"])
    cases=ds.cases(200,"fit" if role=="source" else "dev",seed)
    rows=[]
    for file in sorted({q["file"] for q in cases}):
        batch=[q for q in cases if q["file"]==file]
        seq=ds.load(batch,200)
        h=seq[:,:,:20].contiguous()
        for j in range(10):
            b=native(h)
            p=(b+SCALE*net((h-native.mean)/native.std,(b-native.mean)/native.std)).contiguous()
            if j>0:
                y=seq[:,:,20*(j+1):20*(j+2)]
                history,issued,backbone,truth=(project_seq(grid,pool(z)) for z in (h,p,b,y))
                delta=lambda z:z[:,9]-z[:,8]
                known=torch.cat((history[:,-1]-history[:,-2],delta(issued),delta(backbone)-delta(issued)),1)
                target=grid.late(pool(y-p))-known@base
                fixed=(-delta(issued)-known@clean)@op
                truth,backbone,history,issued=(z@op for z in (truth,backbone,history,issued))
                future=delta(truth)
                true_early=truth[:,1:7]-truth[:,:6]
                native_early=backbone[:,1:7]-backbone[:,:6]
                series=torch.cat((history[:,-10:],issued),1)
                options={}
                for name,trajectory in (("own",series),("other",series.roll(len(batch)//2,0))):
                    for k,v in align(trajectory,true_early,future).items():
                        options[name+"_"+k]=v
                options["own_native_early"]=align(series,native_early,future)["early"]
                options["measured"]=(future,torch.zeros(len(batch),device=future.device))
                mse=(y-p).square().mean((1,2,3,4))
                for arm,(estimate,shift) in options.items():
                    z=torch.stack((fixed,estimate,target),1)
                    gram=(z@z.mT/DEN).cpu().numpy()
                    metrics=torch.stack((future.square().sum(1),estimate.square().sum(1),(estimate*future).sum(1),
                                         shift.abs(),mse),1).cpu().numpy()
                    for r,g,vals in zip(batch,gram,metrics):
                        d=dict(role=role,file=file,condition=r["re"],origin=r["start"],window=j+1,arm=arm)
                        d.update(dict(zip(("reference","power","dot","abs_shift","mse"),vals)))
                        d.update({f"g{a}{b}":g[a,b] for a in range(3) for b in range(a,3)})
                        rows.append(d)
            h=p
    return pd.DataFrame(rows)


def calibrate(df):
    g=np.zeros((len(df),3,3))
    for a in range(3):
        for b in range(a,3):
            g[:,a,b]=g[:,b,a]=df[f"g{a}{b}"]
    tr=df[df.role=="source"]
    w=1/(tr.groupby("condition").file.transform("nunique")*tr.groupby("file").file.transform("size"))
    m=np.average(g[df.role=="source"],axis=0,weights=w)
    coeff={}
    for k in (1,2):
        d=np.maximum(m.diagonal()[:k],1e-20)
        a=np.linalg.solve(m[:k,:k]+np.diag(.02*d+.0001*d.mean()),m[:k,2])
        coeff[k]=a
        df=df.assign(**{f"gain{k}":2*g[:,:k,2]@a-np.einsum("i,nij,j->n",a,g[:,:k,:k],a)})
    return df.assign(extra=df.gain2-df.gain1),coeff


def analyze(d,seed,source_sha):
    groups=[];weights={}
    for (arm,stage),part in d.groupby(["arm",d.window.clip(upper=3)]):
        sub,weights[arm,stage]=calibrate(part)
        groups.append(sub)
    d=pd.concat(groups,ignore_index=True)
    scores=[]
    for lo,hi in PERIODS:
        q=d[(d.role=="dev")&((d.window-1)*20>=lo-1)&(d.window*20<=hi)]
        values=["gain1","gain2","extra","reference","power","dot","abs_shift","mse"]
        by=q.groupby(["arm","condition","file"])[values].mean().groupby(["arm","condition"]).mean()
        equal=by.groupby("arm").mean().assign(condition="equal_Re").set_index("condition",append=True)
        s=pd.concat((by,equal)).reset_index()
        scores.append(s.assign(lo=lo,hi=hi,added_pct=100*s.extra/s.mse,
                               cosine=s["dot"]/np.sqrt(s.reference*s.power)))
    out=pd.concat(scores,ignore_index=True)
    stem=f"{TAG}_{seed}"
    d.to_csv(ROOT/"results"/(stem+"_windows.csv.gz"),index=False)
    out.to_csv(ROOT/"results"/(stem+"_summary.csv"),index=False)
    atomic_save(dict(coeff=weights,transfer_sha256=source_sha,offsets=OFFSETS),ROOT/"weights"/(stem+".pt"))
    print(seed,out.query('condition=="equal_Re" and lo==21 and hi==200')[["arm","added_pct","cosine","abs_shift"]].to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    args=p.parse_args()
    native=Native();grid=Projection();audit()
    src,dev=(Episodes("dipred",role) for role in ("fit","dev"))
    for seed in args.seeds:
        path=ROOT/"weights"/f"{LOCAL}_{seed}.pt"
        ck=torch.load(path,map_location="cpu");model_path=paths("simple",seed)[0]
        assert ck["model_sha256"]==sha(model_path)
        net=initial(seed)
        net.load_state_dict(torch.load(model_path,map_location="cpu")["model"]);net.eval()
        rows=[collect(ds,role,seed,net,native,grid,ck["readouts"]) for ds,role in ((src,"source"),(dev,"dev"))]
        analyze(pd.concat(rows,ignore_index=True),seed,sha(path))
