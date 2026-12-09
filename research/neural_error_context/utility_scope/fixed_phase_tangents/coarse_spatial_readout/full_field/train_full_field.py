"""Fit matched full-field correctors and score physical source and transfer windows."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_assay import long_rows, measures
from stage_refinement_fields import filestamp

from field_data import HERE, SPATIAL_REPLAY, development, numerical_source
from spatial_model import ARMS, SpatialCorrector


OUT=HERE/"results"
STEPS=(128,384)
PRIMARY="signed_recurrent"
SEEDS=(42,7,109)


def risk(a):
    return a.square().mean((1,3,4))


def readout(net,pack,arm,idx):
    _,recurrent,pure=ARMS[arm]
    ref="history_center" if pure else "center"
    h=pack[ref][idx]
    v,u=net(pack["query"][arm][idx],pack["scale"][idx],recurrent)
    return h+v,v,u


def draws(table,seed,n):
    rng=np.random.default_rng(seed)
    groups=[part.index.to_numpy() for _,part in table.groupby("file")]
    order=rng.integers(0,len(groups),size=(n,4))
    return np.array([[rng.choice(groups[j]) for j in row] for row in order])


def unpack_loss(m):
    return torch.stack((m.mean(),m[:,0].mean(),m[:,:5].mean(),m[:,-5:].mean()))


def gradient(module):
    return torch.stack([p.grad.detach().square().sum() for p in module.parameters() if p.grad is not None]).sum().sqrt()


@torch.no_grad()
def assess(net,pack,arm):
    rows=[]
    for i in range(0,len(pack["meta"]),8):
        ix=slice(i,i+8)
        out,delta,state=readout(net,pack,arm,ix)
        scored=risk(out-pack["truth"][ix])
        terms=torch.cat((unpack_loss(scored),torch.stack((risk(delta).mean(),state.var()))))
        rows.append(dict(n=len(out),mse=terms[0].item(),first=terms[1].item(),early5=terms[2].item(),
                         late5=terms[3].item(),energy=terms[4].item(),state=terms[5].item()))
    data=pd.DataFrame(rows)
    return dict((name,float(np.average(data[name],weights=data.n))) for name in data if name!="n")


def train(arm,seed,source,held,order,points):
    torch.manual_seed(seed)
    net=SpatialCorrector().cuda()
    optim=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.002)
    key="history_center" if ARMS[arm][-1] else "center"
    unit=float(risk(source["truth"]-source[key]).mean().clamp_min(1e-10))
    path=OUT/"fits"/str(seed)/arm
    with torch.no_grad():
        pred,d,_=readout(net,source,arm,slice(0,3))
        assert torch.count_nonzero(d)==0 and torch.equal(pred,source[key][:3])
    track,states=[],{}
    val=[dict(update=0,**assess(net,held,arm))]
    start=perf_counter()
    for t,picks in enumerate(order,1):
        ix=torch.as_tensor(picks,device="cuda")
        optim.zero_grad(set_to_none=True)
        pred,d,state=readout(net,source,arm,ix)
        m=risk(pred-source["truth"][ix])
        (m.mean()/unit).backward()
        g=torch.stack((gradient(net),gradient(net.spatial),gradient(net.cell),gradient(net.read)))
        assert torch.isfinite(g).all()
        if t==2:
            assert (g>0).all(),g
        vals=torch.cat((unpack_loss(m),torch.stack((risk(d).mean(),state.var())),g)).detach().cpu().tolist()
        track.append((t,*vals))
        optim.step()
        if t in points or t%64==0:
            val.append(dict(update=t,**assess(net,held,arm)))
        if t in points:
            states[t]={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    if points!=[6]:
        path.mkdir(exist_ok=True,parents=True)
        pd.DataFrame(track,columns=("update","mse","first","early5","late5","energy","state",
                    "gradient","encoder_gradient","state_gradient","decoder_gradient")).to_csv(path/"train.csv",index=False)
        pd.DataFrame(val).to_csv(path/"validation.csv",index=False)
        for step,weights in states.items():
            torch.save(weights,path/f"step{step}.pt")
        save(path,arm=arm,seed=seed,source_files=source["meta"].file.nunique(),
             source_windows=len(source["truth"]),held_windows=len(held["truth"]),
             f32_physical_scale=unit,updates=len(order),seconds=perf_counter()-start,
             parameters=sum(p.numel() for p in net.parameters()),new_native_denoises=0,new_confirmation_opened=0)
    print("fit",seed,arm,round(perf_counter()-start,2),val[-1],flush=True)
    return states


@torch.no_grad()
def issued(pack,model,step):
    model_out={}
    net=SpatialCorrector().cuda()
    for arm in model:
        net.load_state_dict(model[arm][step])
        chunks=[]
        for i in range(0,len(pack["meta"]),8):
            p,d,_=readout(net,pack,arm,slice(i,i+8))
            chunks.append(p.cpu())
        model_out[arm]=torch.cat(chunks)
    return {**pack["references"],**model_out}


def output(name,pack,points,seed,steps,former=None):
    y=pack["truth"].cpu()
    m=pack["meta"][["file","group","rate","origin","boundary"]]
    b=pack["center"].cpu()
    out=[]
    for step in steps:
        for arm,v in points[step].items():
            weights=torch.ones_like(y[:,:1])
            stats=measures(y,v,weights,b,v-b)
            r=y-v
            from spatial_model import haar
            bands=haar(r).square().mean((3,4)).transpose(1,2)
            stats["coarse"]=bands[:,:,:2].sum(-1)/8
            stats["detail"]=bands[:,:,2:].sum(-1)/8
            torch.testing.assert_close(stats["mse"],stats["coarse"]+stats["detail"],rtol=4e-6,atol=4e-9)
            out.append(long_rows(m,seed,name,arm,stats).assign(checkpoint=step))
    data=pd.concat(out,ignore_index=True)
    assert not data.duplicated(["file","group","rate","origin","boundary","arm","seed","checkpoint","lead"]).any()
    if former is not None:
        check_base(data,former,name,steps[0])
    loc=OUT/"scores"/str(seed)/name
    loc.mkdir(exist_ok=True,parents=True)
    data.to_csv(loc/"leads.csv.gz",index=False,compression=GZIP)
    save(loc,seed=seed,scope=name,windows=len(m),files=m.file.nunique(),target_identity=pack["hash"],
         code=filestamp(__file__),new_native_denoises=0,new_confirmation_opened=0)
    print("scored",name,len(m),flush=True)


def check_base(data,former,name,step):
    if name.startswith("numeric_"):
        prior=trusted(SPATIAL_REPLAY,"leads.csv.gz")
        p=pd.read_csv(SPATIAL_REPLAY/"leads.csv.gz")
        target="strong_space" if name=="numeric_strong" else "weak_space"
        q=p[p.arm.eq(target)].copy()
        current="frozen_spatial" if name=="numeric_strong" else "midpoint_spatial"
    else:
        old=pd.read_csv(former)
        q=old[old.panel.eq(name)&old.arm.eq("midpoint_space")]
        current="frozen_spatial"
    s=data[data.checkpoint.eq(step)&data.arm.eq(current)]
    pair=s.merge(q,on=["file","rate","origin","boundary","lead"],validate="one_to_one")
    assert len(pair)==len(s)==len(q)
    np.testing.assert_allclose(pair.mse_x,pair.mse_y,rtol=1.3e-5,atol=6e-9)


def lineage(source,test):
    assert not set(source["meta"].file)&set(test["meta"].file)
    if "y_sha" in test["meta"]:
        assert not set(source["meta"].y_sha)&set(test["meta"].y_sha)
        assert not set(source["meta"].x_sha)&set(test["meta"].x_sha)


def run():
    from field_data import FORECAST
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("smoke","fit"))
    a.add_argument("--seeds",nargs="+",default=[42],choices=SEEDS,type=int)
    cmd=a.parse_args()
    setup()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(4)
    helper=Support()
    source=numerical_source("fit",helper)
    held=numerical_source("source_held",helper)
    lineage(source,held)
    assert not set(source["meta"].group)&set(held["meta"].group)
    steps=[6] if cmd.stage=="smoke" else STEPS
    old=FORECAST/"smoothing_scope"/"physical_leads.csv.gz"
    for seed in cmd.seeds:
        order=draws(source["meta"],seed,steps[-1])
        arms=(PRIMARY,"signed_nonrecurrent") if cmd.stage=="smoke" else ARMS
        models={arm:train(arm,seed,source,held,order,steps) for arm in arms}
        if cmd.stage=="smoke":
            continue
        path=OUT/"fits"/str(seed)
        pd.DataFrame(order).to_csv(path/"draws.csv",index=False,header=False)
        save(path,source_groups=sorted(map(int,source["meta"].group.unique())),
             held_groups=sorted(map(int,held["meta"].group.unique())),
             source_hash=source["hash"],held_hash=held["hash"],source_files=sorted(source["meta"].file.unique()),
             oof_source_anchor=True,scripts={f:filestamp(HERE/f) for f in (
                 "train_full_field.py","field_data.py","spatial_model.py","PROTOCOL.md")},
             new_native_denoises=0,new_confirmation_opened=0)
        output("source_held",held,{s:issued(held,models,s) for s in steps},seed,steps,old)
        replay=numerical_source("registered_replay",helper)
        lineage(source,replay)
        output("registered_replay",replay,{s:issued(replay,models,s) for s in steps},seed,steps,old)
        for tag,pack in development(helper):
            lineage(source,pack)
            output("numeric_"+tag,pack,{s:issued(pack,models,s) for s in steps},seed,steps,old)


if __name__=="__main__":
    run()
