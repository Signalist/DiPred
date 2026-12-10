"""Test matched recurrent and parallel residuals under narrow and broad source coverage."""
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from clean_direct import OUT as ANCHOR,issue
from coverage_data import Banks,Orders,PLAN,ROOT,SEED
from episode_data import Support
from fit_rotating import model_input
from observed_attention import rows as physical_rows
from prepare_coverage import CACHE,HELD,key,load_raw
from ridge_data import SCALE
from rotating_model import PAIRS,RotatingState
from run_innovations import read_json
from score_external import GZIP,METRICS
from train_prefix import configure

OUT=ROOT/"fit"
DEFINITION=ROOT/"fit_definition.json"
SCOPES=("narrow","broad")
ARMS=("k4","parallel","rotate_input","history")
STEPS=(320,640)
SEEDS=(42,7,109)
BASE="native_direct"
PURE="history_direct"


@torch.no_grad()
def prepare(banks):
    f=CACHE/"feature_bank.pt"
    proof=CACHE/"feature_bank.json"
    identity=dict(code=sha_file(__file__),anchors=sha_file(ANCHOR/"receipt.json"),source=sha_file(ROOT/"coverage_source.json"),
                  groups=sha_file(PLAN))
    if proof.exists():
        r=read_json(proof)
        assert r["identity"]==identity and r["hash"]==sha_file(f)
        return torch.load(f,map_location="cpu",weights_only=False)
    data={}
    helper=Support()
    for label,pack in banks.panels.items():
        rows,x,ref=pack
        anchor=issue(pack,BASE)
        history=issue(pack,PURE)
        assert anchor.shape==history.shape==x["y"].shape
        v={}
        for kind in (BASE,PURE):
            t=[]
            for j in range(0,len(rows),8):
                k=slice(j,j+8)
                observed=x["x"][k].cuda()
                b=ref["native"][k].cuda() if kind==BASE else history[k].cuda()
                base=anchor[k].cuda() if kind==BASE else history[k].cuda()
                rate=torch.tensor(rows.iloc[k].rate.tolist(),device="cuda")
                coded=model_input(observed,base,history[k].cuda(),b,rate,helper)
                t.append(tuple(z.cpu() for z in coded))
            v[kind]=tuple(torch.cat(k) for k in zip(*t))
        data[label]=dict(query=v,native_direct=anchor,history_direct=history)
        print(label,len(rows),"legal inputs encoded",flush=True)
    p=f.with_suffix(".part")
    torch.save(data,p)
    p.replace(f)
    write(proof,dict(identity=identity,hash=sha_file(f),target_values_in_features=0,new_denoises=0))
    return data


def choose(bank,arm,i,target):
    mode=PURE if arm=="history" else BASE
    return tuple(v[i].cuda() for v in bank["query"][mode]),bank[mode][i].cuda(),target[i].cuda()


def train(arm,bank,target,order,root,seed):
    root.mkdir(exist_ok=True,parents=True)
    proof=root/"receipt.json"
    if proof.is_file():
        values=read_json(proof)
        assert values["binding"]==sha_file(DEFINITION) and read_json(root/"order.json")==order
        assert all(sha_file(root/n)==s for n,s in values["products"].items())
        return
    torch.manual_seed(seed)
    m=RotatingState().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0007,weight_decay=1e-4)
    metrics=[]
    for step,i in enumerate(order,1):
        args,base,y=choose(bank,arm,i,target)
        d,z,w,r=m(*args,arm)
        if step==1:
            assert not d.count_nonzero()
        error=((base+d-y)/SCALE).square()
        opt.zero_grad(set_to_none=True)
        error.mean().backward()
        g=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        p=m.dynamics.weight.grad
        rgrad=p[:PAIRS].norm()
        rdecay=p[PAIRS:].norm()
        if step==2:
            assert min(rgrad,rdecay,m.initial.weight.grad.norm())>0.
        opt.step()
        metrics.append([float(v) for v in (step,error.mean(),error[:,:,:1].mean(),error[:,:,:5].mean(),error[:,:,-5:].mean(),
                                           g,rgrad,rdecay,z.var(),d.square().mean())])
        if step in STEPS:
            torch.save(m.state_dict(),root/f"step{step}.pt")
    assert np.isfinite(metrics).all()
    path=root/"train.csv"
    with path.open("w") as f:
        w=csv.writer(f)
        w.writerow(("step","scaled_mse","first","early5","late5","gradient","phase_gradient",
                    "decay_gradient","state_var","increment_energy"))
        w.writerows(metrics)
    write(root/"order.json",order)
    write(proof,dict(binding=sha_file(DEFINITION),updates=len(order),parameters=sum(x.numel() for x in m.parameters()),
                     products={p.name:sha_file(p) for p in root.iterdir() if p.name!="receipt.json"}))


def model(directory,step):
    f=directory/f"step{step}.pt"
    reg=read_json(directory/"receipt.json")
    assert reg["binding"]==sha_file(DEFINITION) and reg["products"][f.name]==sha_file(f)
    m=RotatingState().cuda().eval()
    m.load_state_dict(torch.load(f,map_location="cuda",weights_only=True))
    return m


@torch.no_grad()
def score_fit(label,arm,root,target,bank,metadata,step,seed):
    m=model(root,step)
    y=[]
    actions=[]
    for start in range(0,len(metadata),8):
        slots=list(range(start,min(len(metadata),start+8)))
        x,base,truth=choose(bank,arm,slots,target)
        d=m(*x,arm)[0]
        assert d.isfinite().all() and d.double().mean(2).abs().max()<5e-7
        move=d.cpu()
        result=base.cpu()+move
        original=(truth-base).cpu()
        metrics=torch.stack((original.square().mean((1,2,3,4)),(truth.cpu()-result).square().mean((1,2,3,4)),
                              (original*move).mean((1,2,3,4)),move.square().mean((1,2,3,4))),1).tolist()
        actions.extend(metrics)
        y.append(result)
    return torch.cat(y),[dict(metadata[i],phase=label,arm=arm,step=step,scope=root.parent.name,seed=seed,
                             baseline=x[0],mse=x[1],dot=x[2],energy=x[3]) for i,x in enumerate(actions)]


def directions(row_bank):
    # Published linear forecasts were unavailable for some original archives.
    loaded={}
    for role in HELD:
        b,note,_=load_raw(role)
        for j,row in enumerate(b["meta"]):
            a=b["refs"][j,note["refs"].index("linear")]
            if a.isfinite().all():
                loaded[key(row)]=a.clone()
        del b
    return loaded


def records(meta,pre,grow,arm,step,seed):
    for j,row in enumerate(physical_rows(meta,{arm:pre},seed,step)):
        k=j//20
        given=meta.rows[k]
        yield dict(row,domain=given["domain"],member=given["member"],scope=grow,boundary=given.get("boundary",int(given["origin"])+19*int(given["rate"])),
                   actual_dt_s=given.get("dt",float("nan")),has_physical_dt="dt" in given)


def score():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    dataset=Banks()
    data=prepare(dataset)
    sha_cache=sha_file(CACHE/"feature_bank.json")
    selector=dict(code=sha_file(__file__),method=sha_file(Path(__file__).resolve().parent.parent/"rotating_residual_state/rotating_model.py"),
                  protocol=sha_file(ROOT/"PROTOCOL.md"),source=sha_file(ROOT/"coverage_source.json"),
                  anchors=sha_file(ANCHOR/"receipt.json"),features=sha_cache,groups=sha_file(PLAN),
                  stages=list(STEPS),training_seed=SEED,arms=list(ARMS),scopes=list(SCOPES))
    if DEFINITION.exists():
        assert read_json(DEFINITION)==selector
    else:
        write(DEFINITION,selector)
    trains,target,_=dataset.panels["train"]
    held,y,refs=dataset.panels["held"]
    metadata=held.to_dict("records")
    # Table exports represent missing physical seconds explicitly.
    for row in metadata:
        if pd.isna(row.get("dt")):
            row.pop("dt",None)
        if pd.isna(row.get("boundary")):
            row.pop("boundary",None)
        row["actual_dt_s"]=float(row.get("dt",float("nan")))
        row["source_equivalent_dt_s"]=row["actual_dt_s"]
        row["case"]=str(row["group"])
    labels=y["y"]
    fixture=SimpleNamespace(rows=metadata,target=labels,mask=torch.ones_like(labels[:,0],dtype=torch.bool))
    raw=[]
    utility=[]
    new_weights={}
    for scope in SCOPES:
        seed=SEED
        pool=Orders(trains,dataset,scope,seed)
        order=[pool.draw() for _ in range(STEPS[-1])]
        sub=OUT/scope
        sub.mkdir(exist_ok=True)
        for arm in ARMS:
            d=sub/arm
            train(arm,data["train"],target["y"],order,d,seed)
            new_weights[f"{scope}/{arm}"]=sha_file(d/"receipt.json")
            for step in STEPS:
                forecast,diagnostics=score_fit("held",arm,d,labels,data["held"],metadata,step,seed)
                utility.extend(diagnostics)
                raw.extend(records(fixture,forecast,scope,arm,step,seed))
                seen=sorted({j for ids in order for j in ids})
                own=data["train"]
                local=dict(query={k:tuple(v[seen] for v in q) for k,q in own["query"].items()},
                           native_direct=own[BASE][seen],history_direct=own[PURE][seen])
                _,stats=score_fit("source",arm,d,target["y"][seen],local,trains.iloc[seen].to_dict("records"),step,seed)
                utility.extend(stats)
            print(scope,arm,"scored",flush=True)
    predictors={**refs,BASE:data["held"][BASE],PURE:data["held"][PURE]}
    for step in STEPS:
        for k,v in predictors.items():
            raw.extend(records(fixture,v,"reference",k,step,0))
    linear=directions(held)
    if linear:
        ids=[i for i,r in enumerate(metadata) if key(r) in linear]
        if ids:
            p=torch.stack([linear[key(metadata[i])] for i in ids])
            t=SimpleNamespace(rows=[metadata[i] for i in ids],target=labels[ids],mask=fixture.mask[ids])
            for step in STEPS:
                raw.extend(records(t,p,"reference","linear",step,0))
    q=pd.DataFrame(raw)
    key_= ["domain","file","origin","rate","member","scope","arm","checkpoint"]
    assert not q.duplicated([*key_,"lead"]).any() and q.groupby(key_).lead.nunique().eq(20).all()
    q=q.assign(first=q.mse.where(q.lead.eq(1)),early5=q.mse.where(q.lead.le(5)),late5=q.mse.where(q.lead.ge(16)))
    q.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(OUT/"utility.csv.gz",index=False,compression=GZIP)
    write(OUT/"receipt.json",dict(definition=sha_file(DEFINITION),fits=new_weights,updates=len(new_weights)*STEPS[-1],
          physical_rows=len(q),new_native_denoises=0,products={p.name:sha_file(p) for p in OUT.glob("*.csv.gz")}))


if __name__=="__main__":
    score()
