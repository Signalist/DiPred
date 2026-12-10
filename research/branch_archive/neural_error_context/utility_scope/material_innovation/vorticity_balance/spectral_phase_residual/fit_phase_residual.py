"""Compare a locally learned unitary phase action with matched controls."""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire import save
from acquire_poitiers import sha_file,write
from episode_data import Support
from fit_smoother import pattern
from issue_centres import OUTPUT as ISSUED
from neural_phase import ARMS,PhaseReadout,apply,forward,inputs
from observed_attention import rows as measurements
from phase_oracle import OUT as DIAGNOSTIC
from phase_transform import BANDS,band_scores,positive,rotate,spectrum
from ridge_data import FOLDS,SCALE,fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_external import GZIP,METRICS
from spectral_phase_data import load
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"fit"
LOCK=ROOT/"fit_definition.json"
STEPS=(160,320)
SEEDS=(42,7,109)
REFS=(*ARMS[1:],"frozen_base","zero_native_total","native","simple_refit","strong_direct","ordinary_ridge","empirical","fforma6",
      "full","strict_full","fit_blend","source_phase")


@torch.no_grad()
def load_inputs(panels):
    helper=Support()
    for p in panels.values():
        r=torch.tensor([q["rate"] for q in p.rows],device="cuda")
        chunks=[inputs(p.x[i:i+4].contiguous(),p.history[i:i+4],p.native[i:i+4],p.carrier[i:i+4],r[i:i+4],helper)
                for i in range(0,len(r),4)]
        p.features={arm:tuple(torch.cat([q[arm][j] for q in chunks]) for j in range(3)) for arm in ARMS}
        extra=inputs(p.x[:4].contiguous(),p.history[:4],p.native[:4].roll(4,dims=2).neg(),p.carrier[:4],r[:4],helper)
        assert all(torch.equal(a[:4],b) for a,b in zip(p.features["zero_native"],extra["zero_native"]))


def gathered(panels,sections,arm):
    def select(key):
        return torch.cat([key(p)[sections[domain]] for domain,p in panels.items()])
    return tuple(select(lambda q:q.features[arm][j]) for j in range(3)),select(lambda q:q.base),select(lambda q:q.target)


def train(data,arm,order,folder,seed):
    folder.mkdir(exist_ok=True)
    values,base,y=data
    note=folder/"receipt.json"
    if note.exists():
        registered=read_json(note)
        assert registered["lock"]==sha_file(LOCK) and read_json(folder/"order.json")==order
        assert all(sha_file(folder/k)==v for k,v in registered["products"].items())
        return
    torch.manual_seed(seed)
    m=PhaseReadout(values[0].shape[1]).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=1e-4)
    rows=[]
    for step,i in enumerate(order,1):
        pred,coeff,_=forward(m,tuple(v[i] for v in values),arm)
        if step==1:
            assert pred.abs().max()==0
        error=((base[i]+pred-y[i])/SCALE).square()
        opt.zero_grad(set_to_none=True)
        error.mean().backward()
        g=torch.nn.utils.clip_grad_norm_(m.parameters(),1)
        state=m[0].weight.grad.norm()
        opt.step()
        if step in (1,2) or step%20==0:
            rows.append(tuple(float(j) for j in (step,error.mean(),error[:,:,:1].mean(),error[:,:,:5].mean(),
                         error[:,:,-5:].mean(),g,state,coeff.var(),pred.square().mean())))
        if step in STEPS:
            save(m.state_dict(),folder/f"step{step}.pt")
    assert np.isfinite(rows).all() and rows[1][6]>0
    with (folder/"training.csv").open("w") as f:
        w=csv.writer(f)
        w.writerow(("step","scaled_mse","first","early5","late5","gradient","hidden_gradient","coefficient_var","energy"))
        w.writerows(rows)
    write(folder/"order.json",order)
    write(note,dict(lock=sha_file(LOCK),parameters=sum(q.numel() for q in m.parameters()),steps=len(order),
          examples=sum(len(q) for q in order),products={k.name:sha_file(k) for k in folder.iterdir()}))


@torch.no_grad()
def source(p,ids):
    _,base,angle=(u[ids] for u in p.features["native_phase"])
    c=positive(base)
    y=positive(spectrum(p.target[ids]))
    names=[p.rows[i]["file"] for i in ids]
    w=y.real.new_tensor([1/names.count(i) for i in names])
    grid=torch.linspace(-1,1,21,device=c.device)
    cost=[]
    for a in grid:
        values=(y-rotate(c,a*angle)).abs().square()
        v=band_scores(values,lambda f:f.mean((1,2,3,4,5,6)))
        cost.append((v*w[:,None]).sum(0))
    coeff=grid[torch.stack(cost,dim=1).argmin(1)]
    return coeff


@torch.no_grad()
def inference(features,folder,step,arm):
    p=folder/f"step{step}.pt"
    r=read_json(folder/"receipt.json")
    assert r["lock"]==sha_file(LOCK) and r["products"][p.name]==sha_file(p)
    m=PhaseReadout(features[0].shape[1]).cuda().eval()
    m.load_state_dict(torch.load(p,map_location="cuda",weights_only=True))
    v,b,after=forward(m,features,arm)
    assert v.mean(2).abs().max()<1e-7 and v.isfinite().all()
    amplitude=(after.abs()-positive(features[1]).abs()).abs().max().item()
    if arm!="radial":
        assert amplitude<5e-6,amplitude
    return v.cpu(),b.var().item(),amplitude


def report(raw,where):
    shared=raw[(raw.rate.eq(1)&raw.lead.mod(2).eq(0))|(raw.rate.eq(2)&raw.lead.le(10))].copy()
    shared["physical_lead"]=np.where(shared.rate.eq(1),shared.lead//2,shared.lead)
    assert shared.groupby(["modality","file","boundary","seed","arm","checkpoint","physical_lead"]).rate.nunique().eq(2).all()
    shared.to_csv(where/"shared_leads.csv.gz",index=False,compression=GZIP)
    table=[]
    for scope,q,metrics in (("all",raw,METRICS),("shared",shared,("mse",))):
        for (domain,rate,step),f in pd.concat((q,q.assign(rate=0))).groupby(["modality","rate","checkpoint"]):
            for seed,frame in ((0,f),*f.groupby("seed")):
                for metric in metrics:
                    r=frame.groupby(["group","file","arm"])[metric].mean().unstack()
                    assert len(r)==16
                    for ref in REFS:
                        table.append(dict(domain=domain,scope=scope,rate=rate,checkpoint=step,seed=seed,metric=metric,
                                          arm="native_phase",reference=ref,**boot(r[["native_phase",ref]],gain)))
    pairs=pd.DataFrame(table)
    pairs.to_csv(where/"paired.csv",index=False)
    print(pairs.query('rate==0 and checkpoint==320 and seed==0 and metric in ["mse","dynamic"] and reference in ["radial","source_phase","frozen_base","shifted_phase","zero_native","full"]')
          [["domain","scope","metric","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,action="append",choices=SEEDS)
    a=parser.parse_args()
    seeds=a.seed or [42]
    location=OUT/("screen" if seeds==[42] else "multi")
    location.mkdir(exist_ok=True,parents=True)
    configure()
    torch.set_num_threads(4)
    panels,notes=load()
    load_inputs(panels)
    contract=dict(code=sha_file(__file__),architecture=sha_file(ROOT/"neural_phase.py"),protocol=sha_file(ROOT/"PROTOCOL.md"),
                  data=sha_file(ROOT/"spectral_phase_data.py"),transform=sha_file(ROOT/"phase_transform.py"),
                  frozen_issuance=sha_file(ISSUED),oracle=sha_file(DIAGNOSTIC/"receipt.json"),details=notes,
                  arms=list(ARMS),steps=list(STEPS),folds=[list(g) for g in FOLDS])
    if LOCK.exists():
        assert read_json(LOCK)==contract
    else:
        write(LOCK,contract)
    raw,checks,calibration=[],[],[]
    for fold,re in enumerate(FOLDS):
        split={k:fold_arrays(p.rows,re) for k,p in panels.items()}
        src={k:v[0] for k,v in split.items()}
        for seed in seeds:
            order=pattern(tuple(len(x) for x in src.values()),seed,"mixed")
            for arm in ARMS:
                train(gathered(panels,src,arm),arm,order,location/f"{fold}_{seed}_{arm}",seed)
            for domain,p in panels.items():
                test=split[domain][1]
                y=p.target[test].cpu()
                methods={k:v[test] for k,v in p.refs.items()}
                q=SimpleNamespace(rows=[p.rows[i] for i in test],target=y,mask=torch.ones_like(y[:,0],dtype=torch.bool))
                coef=source(p,src[domain])
                calibration.append(dict(domain=domain,fold=fold,seed=seed,first=float(coef[0]),middle=float(coef[1]),last=float(coef[2])))
                _,cf,ca=(u[test] for u in p.features["native_phase"])
                control=apply(cf,ca,coef[None,None,None,:].expand(len(test),4,8,3),"native_phase")[0].cpu()
                methods["source_phase"]=p.base[test].cpu()+control
                for step in STEPS:
                    for arm in ARMS:
                        z=tuple(x[test] for x in p.features[arm])
                        d,v,error=inference(z,location/f"{fold}_{seed}_{arm}",step,arm)
                        methods[arm]=p.base[test].cpu()+d
                        if arm=="zero_native":
                            methods["zero_native_total"]=p.pure[test].cpu()+d
                        checks.append(dict(arm=arm,seed=seed,checkpoint=step,fold=fold,domain=domain,var=v,max_abs_amplitude_change=error))
                    raw.extend(dict(r,modality=domain,boundary=q.rows[j//20%len(y)]["boundary"])
                               for j,r in enumerate(measurements(q,methods,seed,step)))
        print(fold,"phase fit scored",flush=True)
    t=pd.DataFrame(raw)
    id=["modality","file","rate","origin","arm","seed","checkpoint"]
    assert not t.duplicated([*id,"lead"]).any() and t.groupby(id).lead.nunique().eq(20).all()
    t=t.assign(first=t.mse.where(t.lead.eq(1)),early5=t.mse.where(t.lead.le(5)),late5=t.mse.where(t.lead.ge(16)))
    t.to_csv(location/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(checks).to_csv(location/"amplitude_audit.csv",index=False)
    pd.DataFrame(calibration).to_csv(location/"source_calibration.csv",index=False)
    report(t,location)
    models={x.parent.name:sha_file(x) for x in location.glob("*/receipt.json")}
    write(location/"receipt.json",dict(lock=sha_file(LOCK),rows=len(t),seeds=seeds,models=len(models),
          updates=len(models)*STEPS[-1],new_native_denoises=0,fits=models,
          products={x.name:sha_file(x) for x in location.glob("*.csv*")}))


if __name__=="__main__":
    main()
