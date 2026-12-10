"""Train the physical-time latent rotation and its matched 20-frame controls."""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file,write
from episode_data import Support
from issue_centres import CHOICES,OUTPUT as ARCHIVE,observed
from observed_attention import rows as physical_rows
from physical_inputs import support
from ridge_data import FOLDS,SCALE,features,fold_arrays
from rotating_model import ARMS,GRID,PAIRS,RotatingState,spin
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_external import GZIP,METRICS
from spectral_phase_data import load
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"fit"
LOCK=ROOT/"definition.json"
STEPS=(160,320)
SEEDS=(42,7,109)
MODE="k4"
FIXED="fixed_point"
REFS=(FIXED,"pure_point","native","simple_refit","strong_direct","ordinary_ridge","full","strict_full","empirical","fforma6")
PAIRS_SCORE=tuple(("k4",v) for v in (*ARMS[1:],*REFS,"history_same_base"))
PAIRS_SCORE+=tuple((q,v) for q in ("k1","parallel","rotate_input","history") for v in (FIXED,"pure_point","parallel") if q!=v)


@torch.no_grad()
def model_input(x,base,proxy,native,r,helper):
    k,e,_,_=support(x,r,helper,True)
    past=F.avg_pool2d(x.flatten(1,2),4)/SCALE
    error=F.avg_pool2d(e.flatten(1,2),2)
    shape=F.avg_pool2d(k.mean(2),2)
    h=torch.cat((past.asinh(),error,shape),1)
    q=F.avg_pool3d(features(x,base,proxy,native,r),(1,2,2)).asinh()
    assert h.shape[1:]==(64,*GRID) and q.shape[1:]==(16,20,*GRID)
    return q,h,r


@torch.no_grad()
def prepare():
    data,meta=load()
    helper=Support()
    for d,p in data.items():
        feed,_=observed(d)
        assert torch.equal(p.x.cpu(),feed["x"])
        p.fixed=p.base if d=="measured" else feed["pred"]["42"]["full"].cuda()
        rates=torch.tensor([r["rate"] for r in p.rows],device=p.x.device)
        compiled=[]
        for tag in (False,True):
            anchor=p.pure if tag else p.fixed
            b=p.proxy if tag else p.native
            chunks=[model_input(p.x[j:j+8].contiguous(),anchor[j:j+8],p.proxy[j:j+8],b[j:j+8],rates[j:j+8],helper)
                    for j in range(0,len(rates),8)]
            compiled.append(tuple(torch.cat(v) for v in zip(*chunks)))
        p.inp=tuple(compiled)
        p.refs[FIXED]=p.fixed.cpu()
        p.refs["pure_point"]=p.pure.cpu()
        meta[d]["anchor_seed"]=42
    return data,meta


def collect(p,arm,ids):
    flag=int(arm=="history")
    return tuple(v[ids] for v in p.inp[flag]),(p.pure if flag else p.fixed)[ids],p.target[ids]


def sample_orders(rows,ids,seed,steps):
    rng=np.random.default_rng(seed)
    files={}
    for j,i in enumerate(ids):
        files.setdefault(rows[i]["file"],[]).append(j)
    return [[int(rng.choice(files[k])) for k in rng.choice(list(files),size=8,replace=False).tolist()]
            for _ in range(steps)]


def train(arm,data,order,seed,folder,smoke=False):
    folder.mkdir(exist_ok=True,parents=True)
    stamp=folder/"receipt.json"
    if stamp.exists():
        v=read_json(stamp)
        assert v["definition"]==sha_file(LOCK) and read_json(folder/"order.json")==order
        assert all(sha_file(folder/k)==a for k,a in v["products"].items())
        return
    x,base,target=data
    torch.manual_seed(seed)
    m=RotatingState().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0007,weight_decay=1e-4)
    log=[]
    for step,i in enumerate(order,1):
        out,h,w,rho=m(*[u[i] for u in x],arm)
        if step==1:
            assert out.count_nonzero()==0
            u=h[:1,:,0]
            angle=w[:1,:,0]+.53
            after=spin(u,angle.cos(),angle.sin())
            torch.testing.assert_close(after.square().sum(1),u.square().sum(1),rtol=1e-6,atol=1e-7)
            assert rho.min()>0 and rho.max()<=1
        e=((base[i]+out-target[i])/SCALE).square()
        opt.zero_grad(set_to_none=True)
        e.mean().backward()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        gd=m.dynamics.weight.grad
        gs=m.initial.weight.grad.norm()
        gr=gd[:PAIRS].norm()
        gt=gd[PAIRS:].norm()
        go=m.proposal.weight.grad.norm()
        if step==2:
            assert min(gs,gr,gt,go)>0,(arm,float(gs),float(gr),float(gt),float(go))
        opt.step()
        log.append(tuple(float(v) for v in (step,e.mean(),e[:,:,:1].mean(),e[:,:,:5].mean(),e[:,:,-5:].mean(),
                                           norm,gs,gr,gt,go,h.var(),out.square().mean(),w.abs().mean(),rho.mean())))
        if step in STEPS and not smoke:
            torch.save(m.state_dict(),folder/f"step{step}.pt")
    assert np.isfinite(log).all()
    log_file=folder/"training.csv"
    with log_file.open("w") as f:
        w=csv.writer(f)
        w.writerow(("step","scaled_mse","first","early5","late5","gradient","initial_grad","rotation_grad","decay_grad",
                    "proposal_grad","state_variance","increment_energy","mean_abs_rotation","mean_state_keep"))
        w.writerows(log)
    write(folder/"order.json",order)
    if smoke:
        assert log[-1][1]<log[0][1],(arm,log[0][1],log[-1][1])
        print("four real windows",arm,"initial and last scaled MSE",log[0][1],log[-1][1],flush=True)
    write(stamp,dict(definition=sha_file(LOCK),updates=len(order),examples=sum(len(v) for v in order),
                     parameters=sum(v.numel() for v in m.parameters()),
                     products={p.name:sha_file(p) for p in folder.iterdir() if p.name!="receipt.json"}))


def model(folder,step):
    f=folder/f"step{step}.pt"
    r=read_json(folder/"receipt.json")
    assert r["definition"]==sha_file(LOCK) and r["products"][f.name]==sha_file(f)
    m=RotatingState().cuda().eval()
    m.load_state_dict(torch.load(f,map_location="cuda",weights_only=True))
    return m


def summarize(q,location):
    shared=q[(q.rate.eq(1)&q.lead.mod(2).eq(0))|(q.rate.eq(2)&q.lead.le(10))].copy()
    shared["physical_lead"]=np.where(shared.rate.eq(1),shared.lead//2,shared.lead)
    assert shared.groupby(["modality","file","boundary","seed","arm","checkpoint","physical_lead"]).rate.nunique().eq(2).all()
    shared.to_csv(location/"shared_leads.csv.gz",index=False,compression=GZIP)
    pair=[]
    for scope,a,metrics in (("all",q,METRICS),("common",shared,("mse",))):
        for (domain,step,rate),x in pd.concat((a,a.assign(rate=0))).groupby(["modality","checkpoint","rate"]):
            for seed,v in ((0,x),*x.groupby("seed")) if x.seed.nunique()>1 else ((0,x),):
                for name in metrics:
                    z=v.groupby(["group","file","arm"])[name].mean().unstack()
                    assert len(z)==16
                    for a,r in PAIRS_SCORE:
                        pair.append(dict(domain=domain,step=step,rate=rate,seed=seed,scope=scope,metric=name,
                                         arm=a,reference=r,**boot(z[[a,r]],gain)))
    t=pd.DataFrame(pair)
    t.to_csv(location/"paired.csv",index=False)
    print(t.query("seed==0 and rate==0 and scope=='all' and metric in ['mse','dynamic'] and reference in ['k1','parallel','rotate_input','history','fixed_point'] and arm=='k4'")[
         ["domain","step","metric","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--seed",action="append",type=int,choices=SEEDS)
    args=parser.parse_args()
    seeds=args.seed or [42]
    location=ROOT/"smoke" if args.smoke else OUT/("screen" if seeds==[42] else "multi")
    location.mkdir(exist_ok=True,parents=True)
    configure()
    torch.set_num_threads(4)
    panels,meta=prepare()
    stamp=dict(code=sha_file(__file__),model=sha_file(ROOT/"rotating_model.py"),protocol=sha_file(ROOT/"PROTOCOL.md"),
               issue=sha_file(ARCHIVE),sources=meta,arms=list(ARMS),folds=[list(f) for f in FOLDS],steps=list(STEPS))
    if LOCK.exists():
        assert read_json(LOCK)==stamp
    else:
        write(LOCK,stamp)
    if args.smoke:
        for d,p in panels.items():
            ids,_=fold_arrays(p.rows,FOLDS[0])
            selected=list({p.rows[i]["file"]:i for i in ids}.values())[:4]
            assert len(selected)==4
            train("k4",collect(p,"k4",selected),[list(range(4))]*24,42,location/d,True)
        write(location/"receipt.json",dict(definition=sha_file(LOCK),windows_per_modality=4,updates=48,new_denoises=0))
        return
    raw=[]
    for domain,p in panels.items():
        for fold,held_groups in enumerate(FOLDS):
            train_ids,test=fold_arrays(p.rows,held_groups)
            target=p.target[test].cpu()
            ar=SimpleNamespace(rows=[p.rows[i] for i in test],target=target,mask=torch.ones_like(target[:,0],dtype=torch.bool))
            for seed in seeds:
                order=sample_orders(p.rows,train_ids,seed,STEPS[-1])
                for arm in ARMS:
                    train(arm,collect(p,arm,train_ids),order,seed,location/f"{domain}_{fold}_{seed}_{arm}")
                with torch.no_grad():
                    for step in STEPS:
                        series={k:p.refs[k][test] for k in REFS}
                        for arm in ARMS:
                            i,b,_=collect(p,arm,test)
                            net=model(location/f"{domain}_{fold}_{seed}_{arm}",step)
                            d,_,_,_=net(*i,arm)
                            assert d.isfinite().all() and d.double().mean(2).abs().max()<5e-7
                            series[arm]=(b+d).cpu()
                            if arm=="history":
                                series["history_same_base"]=(p.fixed[test]+d).cpu()
                        r=physical_rows(ar,series,seed,step)
                        raw.extend(dict(v,modality=domain,fold=fold,boundary=ar.rows[l//20%len(test)]["boundary"])
                                   for l,v in enumerate(r))
            print(domain,fold,"scored",flush=True)
    q=pd.DataFrame(raw)
    identity=["modality","file","rate","origin","seed","arm","checkpoint"]
    assert not q.duplicated([*identity,"lead"]).any() and q.groupby(identity).lead.nunique().eq(20).all()
    q=q.assign(first=q.mse.where(q.lead.eq(1)),early5=q.mse.where(q.lead.le(5)),late5=q.mse.where(q.lead.ge(16)))
    q.to_csv(location/"physical_leads.csv.gz",index=False,compression=GZIP)
    summarize(q,location)
    fits={p.parent.name:sha_file(p) for p in location.glob("*/receipt.json")}
    write(location/"receipt.json",dict(definition=sha_file(LOCK),seeds=seeds,models=len(fits),rows=len(q),
          updates=len(fits)*STEPS[-1],new_denoises=0,fits=fits,
          products={v.name:sha_file(v) for v in location.glob("*.csv*")}))


if __name__=="__main__":
    main()
