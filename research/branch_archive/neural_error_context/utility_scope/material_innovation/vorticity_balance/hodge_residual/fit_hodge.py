"""Train matched residual heads with orthogonal velocity-space outputs."""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire import save
from acquire_poitiers import sha_file,write
from clock_model import ClockReadout
from episode_data import Support
from fit_smoother import pattern
from hodge_dataset import load
from hodge_oracle import OUT as ORACLE
from hodge_projector import adjoint,bounded,metric,part
from issue_centres import OUTPUT as ARCHIVE
from observed_attention import rows as measure
from physical_inputs import support
from ridge_data import FOLDS,SCALE,fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from scale_screen import feature_views
from score_external import GZIP,METRICS
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"fit"
LOCK=ROOT/"fit_definition.json"
STEPS=(160,320)
SEEDS=(42,7,109)
ARMS=("direct","transverse","gradient","rotated","zero_transverse")
BASE_REFS=("frozen_base","native","simple_refit","ordinary_ridge","strong_direct","full","strict_full","empirical","fit_blend")
PAIRS=tuple((a,b) for a in ("transverse","gradient") for b in (*ARMS,*BASE_REFS,"zero_native_total") if a!=b)
PAIRS+=tuple(("direct",b) for b in ("frozen_base","zero_native_total","native","simple_refit","full"))


@torch.no_grad()
def make(x,history,proxy,native,rates,helper,legal=None):
    fs=feature_views(x,history,proxy,native,rates)
    k,e,_,time=support(x,rates,helper,True) if legal is None else legal
    def format(key):
        return fs[key],k,e,time,rates
    return format("raw"),format("zero_native")


@torch.no_grad()
def prepare():
    panels,meta=load()
    helper=Support()
    for p in panels.values():
        r=torch.tensor([row["rate"] for row in p.rows],device=p.x.device)
        vocab=[make(p.x[j:j+8].contiguous(),p.history[j:j+8],p.proxy[j:j+8],p.native[j:j+8],r[j:j+8],helper)
               for j in range(0,len(r),8)]
        p.current=tuple(tuple(torch.cat([v[k][j] for v in vocab]) for j in range(5)) for k in range(2))
        assert torch.equal(p.current[1][0][:8],feature_views(p.x[:8],p.history[:8],p.proxy[:8],
                                      p.native[:8].neg().roll(2,dims=2),r[:8])["zero_native"])
    return panels,meta


def dataset(panels,ids,arm):
    which=int(arm=="zero_transverse")
    def read(key):
        return torch.cat([key(p)[ids[d]] for d,p in panels.items()])
    return tuple(read(lambda p:p.current[which][j]) for j in range(5)),read(lambda p:p.base),read(lambda p:p.target),read(lambda p:p.spacing)


def forward(net,x,spacing,arm):
    d,state,_=net(*x)
    z=d if arm=="direct" else part(d.double(),spacing,arm).to(d.dtype)
    return z,state


def train(data,arm,order,folder,seed):
    note=folder/"receipt.json"
    if note.exists():
        r=read_json(note)
        assert r["lock"]==sha_file(LOCK) and read_json(folder/"order.json")==order
        assert all(sha_file(folder/k)==h for k,h in r["products"].items())
        return
    folder.mkdir(exist_ok=True)
    z,base,target,spacing=data
    torch.manual_seed(seed)
    net=ClockReadout().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=1e-4)
    track=[]
    for step,i in enumerate(order,1):
        update,state=forward(net,tuple(o[i] for o in z),spacing[i],arm)
        if step==1:
            assert update.abs().max()==0
        e=((base[i]+update-target[i])/SCALE).square()
        opt.zero_grad(set_to_none=True)
        e.mean().backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1)
        grad=net.query.weight.grad.norm()
        obs=net.value.weight.grad.norm()
        opt.step()
        if step in (1,2) or step%20==0:
            track.append(tuple(float(v) for v in (step,e.mean(),e[:,:,:1].mean(),e[:,:,:5].mean(),e[:,:,-5:].mean(),
                                                   norm,grad,obs,state.var(),update.square().mean())))
        if step in STEPS:
            save(net.state_dict(),folder/f"step{step}.pt")
    assert np.isfinite(track).all() and min(track[1][6],track[1][7])>0
    with (folder/"training.csv").open("w") as f:
        w=csv.writer(f)
        w.writerow(("step","scaled_mse","first","early5","late5","gradient","query_grad","support_grad","state_var","increment_energy"))
        w.writerows(track)
    write(folder/"order.json",order)
    write(note,dict(lock=sha_file(LOCK),parameters=sum(v.numel() for v in net.parameters()),
          steps=len(order),examples=sum(len(x) for x in order),products={p.name:sha_file(p) for p in folder.iterdir()}))


@torch.no_grad()
def inference(x,spacing,folder,arm,step):
    r=read_json(folder/"receipt.json")
    p=folder/f"step{step}.pt"
    assert r["lock"]==sha_file(LOCK) and r["products"][p.name]==sha_file(p)
    net=ClockReadout().cuda().eval()
    net.load_state_dict(torch.load(p,map_location="cuda",weights_only=True))
    d,_=forward(net,x,spacing,arm)
    temporal=d.mean(2).abs().max()
    assert temporal<1e-6 and d.isfinite().all(), (arm,float(temporal))
    if arm in ("transverse","zero_transverse"):
        defect=adjoint(d,metric(d,spacing)).abs().max()
        assert defect<5e-6,(arm,float(defect))
    if arm=="gradient":
        assert (d-bounded(d.double(),spacing).to(d.dtype)).abs().max()<5e-6
    return d.cpu()


def summary(raw,out):
    lead=raw[(raw.rate.eq(1)&raw.lead.mod(2).eq(0))|(raw.rate.eq(2)&raw.lead.le(10))].copy()
    lead["physical_lead"]=np.where(lead.rate.eq(1),lead.lead//2,lead.lead)
    assert lead.groupby(["modality","file","boundary","seed","arm","checkpoint","physical_lead"]).rate.nunique().eq(2).all()
    lead.to_csv(out/"shared_leads.csv.gz",index=False,compression=GZIP)
    result=[]
    for scope,q,measures in (("all",raw,(*METRICS,"mse_interior")),("shared",lead,("mse",))):
        for (domain,rate,step),b in pd.concat((q,q.assign(rate=0))).groupby(["modality","rate","checkpoint"]):
            for seed,w in ((0,b),*b.groupby("seed")):
                for metric in measures:
                    p=w.groupby(["group","file","arm"])[metric].mean().unstack()
                    assert len(p)==16
                    for a,ref in PAIRS:
                        result.append(dict(domain=domain,rate=rate,checkpoint=step,seed=seed,scope=scope,metric=metric,
                                           arm=a,reference=ref,**boot(p[[a,ref]],gain)))
    t=pd.DataFrame(result)
    t.to_csv(out/"paired.csv",index=False)
    print(t.query('rate==0 and checkpoint==320 and seed==0 and metric in ["mse","dynamic"] and reference in ["frozen_base","direct","gradient","rotated","zero_transverse"]')
          [["domain","scope","metric","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,action="append",choices=SEEDS)
    a=p.parse_args()
    seeds=a.seed or [42]
    out=OUT/("screen" if seeds==[42] else "multi")
    out.mkdir(exist_ok=True,parents=True)
    configure()
    torch.set_num_threads(4)
    panels,proof=prepare()
    stamp=dict(code=sha_file(__file__),projection=sha_file(ROOT/"hodge_projector.py"),
               parameters=sha_file(ROOT/"hodge_dataset.py"),protocol=sha_file(ROOT/"PROTOCOL.md"),issue=sha_file(ARCHIVE),
               oracle=sha_file(ORACLE/"receipt.json"),source=proof,projection_precision="float64",arms=list(ARMS),steps=list(STEPS),folds=[list(f) for f in FOLDS])
    if LOCK.exists():
        assert read_json(LOCK)==stamp
    else:
        write(LOCK,stamp)
    raw,features=[],[]
    for fold,group in enumerate(FOLDS):
        splits={d:fold_arrays(p.rows,group) for d,p in panels.items()}
        src={d:v[0] for d,v in splits.items()}
        for seed in seeds:
            order=pattern(tuple(len(i) for i in src.values()),seed,"mixed")
            for arm in ARMS:
                train(dataset(panels,src,arm),arm,order,out/f"{fold}_{seed}_{arm}",seed)
            for domain,p in panels.items():
                test=splits[domain][1]
                y=p.target[test].cpu()
                meta=SimpleNamespace(rows=[p.rows[i] for i in test],target=y,mask=torch.ones_like(y[:,0],dtype=torch.bool))
                for step in STEPS:
                    pred={k:v[test] for k,v in p.refs.items()}
                    for arm in ARMS:
                        inputs=tuple(q[test] for q in p.current[int(arm=="zero_transverse")])
                        d=inference(inputs,p.spacing[test],out/f"{fold}_{seed}_{arm}",arm,step)
                        pred[arm]=p.base[test].cpu()+d
                        if arm=="zero_transverse":
                            pred["zero_native_total"]=p.pure[test].cpu()+d
                        dp=d.to(p.spacing)
                        g=bounded(dp.double(),p.spacing[test]).to(dp.dtype)
                        components=torch.stack((dp.square().mean((1,2,3,4)),g.square().mean((1,2,3,4))),dim=1)
                        for i,v in zip(test,components.cpu().tolist()):
                            labels={z:p.rows[i][z] for z in ("file","group","rate","origin")}
                            features.append(dict(domain=domain,seed=seed,checkpoint=step,arm=arm,**labels,
                                                 update_energy=v[0],gradient_energy=v[1]))
                    scores=measure(meta,pred,seed,step)
                    crop={k:(v-y).square()[...,2:-2,2:-2].mean((1,3,4)) for k,v in pred.items()}
                    for j,q in enumerate(scores):
                        i=j//20%len(test)
                        raw.append(dict(q,modality=domain,boundary=meta.rows[i]["boundary"],
                                        mse_interior=float(crop[q["arm"]][i,q["lead"]-1])))
        print("fold",fold,"scored",flush=True)
    t=pd.DataFrame(raw)
    identity=["modality","file","rate","origin","checkpoint","seed","arm"]
    assert not t.duplicated([*identity,"lead"]).any() and t.groupby(identity).lead.nunique().eq(20).all()
    t=t.assign(first=t.mse.where(t.lead.eq(1)),early5=t.mse.where(t.lead.le(5)),late5=t.mse.where(t.lead.ge(16)))
    t.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(features).to_csv(out/"component_actions.csv",index=False)
    summary(t,out)
    fits={p.parent.name:sha_file(p) for p in out.glob("*/receipt.json")}
    write(out/"receipt.json",dict(lock=sha_file(LOCK),rows=len(t),models=len(fits),updates=len(fits)*STEPS[-1],
          seeds=seeds,new_native_denoises=0,fits=fits,products={k.name:sha_file(k) for k in out.glob("*.csv*")}))


if __name__=="__main__":
    main()
