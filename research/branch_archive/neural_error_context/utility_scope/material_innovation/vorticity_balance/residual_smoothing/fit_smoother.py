"""Grouped measured and numerical fits on a fixed window-mean point forecast."""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire import fingerprint,save
from acquire_poitiers import sha_file,write
from episode_data import Support
from issue_centres import CHOICES,OUTPUT,ROOT,load_centres,observed
from issue_prospective_band import paths as numerical_paths
from matched_modality import paths as measured_paths
from observed_attention import rows as physical_rows,support_fields
from ridge_data import FOLDS,REAL_TARGET,REFS,SCALE,SIM_TARGET,fold_arrays,identity,verify_unique
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from scale_screen import feature_views
from score_external import GZIP,METRICS
from smoother_model import ARMS,Smoother,scan
from train_prefix import configure

OUT=ROOT/"fit"
LOCK=OUT/"definition.json"
SEEDS=(7,42,109)
STEPS=(160,320)
REFERENCES=(*ARMS[1:],"frozen_mean","frozen_history","frozen_history_mean","zero_native_total","native","simple_refit",
            "strong_direct","full","fit_blend","strict_full","ordinary_ridge","empirical","fforma6")


@torch.no_grad()
def preparation(x,baseline,proxy,native,rate,helper):
    queries=feature_views(x,baseline,proxy,native,rate)
    keys,values=support_fields(x,helper)
    return queries["raw"],queries["zero_native"],torch.cat((keys,values),1)


def targets(domain):
    real=domain=="measured"
    _,path=measured_paths() if real else numerical_paths()
    note=REAL_TARGET if real else SIM_TARGET
    assert sha_file(path)==read_json(note)["tensor"]
    return torch.load(path,map_location="cpu",weights_only=True)["y"],sha_file(note)


def actual_clock(x,y,rows):
    by={(r["file"],int(r["boundary"]),int(r["rate"])):i for i,r in enumerate(rows)}
    for f,b,rate in by:
        if rate==1:
            a,c=by[f,b,1],by[f,b,2]
            assert abs(float(rows[a]["dt"])*2-float(rows[c]["dt"]))<1e-7
            assert torch.equal(x[a,:,1::2],x[c,:,10:])
            assert torch.equal(y[a,:,1::2],y[c,:,:10])


def load():
    panels={}
    meta={}
    seen=[]
    engine=Support()
    for domain in CHOICES:
        blob,_=observed(domain)
        base=load_centres(domain)
        assert base["rows"]==blob["rows"] and base["observations"]==[fingerprint(x) for x in blob["x"]]
        rows=blob["rows"]
        target,note=targets(domain)
        actual_clock(blob["x"],target,rows)
        seen.append(verify_unique(blob["x"],target,rows))
        metadata=[dict(r,case=str(r["group"]),actual_dt_s=float(r["dt"]),source_equivalent_dt_s=float(r["dt"])) for r in rows]
        assert [identity(r) for r in metadata]==[identity(r) for r in rows]
        x,h,b=blob["x"].cuda(),base["anchor"].cuda(),blob["shared"]["native"].cuda()
        strict=torch.stack([z["strict_full"] for z in blob["pred"].values()]).mean(0).cuda()
        refs={k:blob["shared"][k].cpu() for k in REFS}
        for arm in ("full","fit_blend","strict_full"):
            refs[arm]=torch.stack([z[arm] for z in blob["pred"].values()]).mean(0).cpu()
        ref=h+base["mean_native"].cuda()
        refs.update(frozen_history=h.cpu(),frozen_mean=ref.cpu(),
                    frozen_history_mean=(h+base["mean_history"].cuda()).cpu())
        rates=torch.tensor([r["rate"] for r in rows],device=x.device)
        blocks=list(range(0,len(x),8))
        chunks=[preparation(x[j:j+8].contiguous(),h[j:j+8],strict[j:j+8],b[j:j+8],rates[j:j+8],engine)
                for j in blocks]
        other=feature_views(x[:8],h[:8],strict[:8],b[:8].roll(4,2).neg(),rates[:8])["zero_native"]
        assert torch.equal(chunks[0][1],other)
        inp=tuple(torch.cat([c[k] for c in chunks]) for k in range(3))
        panels[domain]=SimpleNamespace(rows=metadata,base=ref,target=target.cuda(),fields=refs,inp=inp)
        meta[domain]=dict(label_receipt=note,windows=len(target),originals=len({r["file"] for r in rows}))
    assert not set(seen[0])&set(seen[1])
    assert [identity(r) for r in panels["measured"].rows]==[identity(r) for r in panels["numerical"].rows]
    return panels,meta


def train_data(panels,indices,arm):
    q=int(arm=="zero_native")
    def cat(getter):
        return torch.cat([getter(p)[indices[k]] for k,p in panels.items()])
    return cat(lambda p:p.inp[q]),cat(lambda p:p.inp[2]),cat(lambda p:p.base),cat(lambda p:p.target)


def pattern(sizes,seed,scope):
    rng=np.random.default_rng(seed)
    n,m=sizes
    if scope=="measured":
        return [rng.choice(n,8,replace=False).tolist() for _ in range(STEPS[-1])]
    return [rng.choice(n,4,replace=False).tolist()+(n+rng.choice(m,4,replace=False)).tolist() for _ in range(STEPS[-1])]


def scan_audit(query):
    gate=(query[:1,:3,:5,:4,:4].double().sigmoid()*.8+.1).detach()
    val=query[:1,4:7,:5,:4,:4].double().detach()
    initial=val[:,:,:1].neg()
    states=[]
    h=initial
    for i in range(gate.shape[2]):
        a=gate[:,:,i:i+1]
        h=a*h+(1-a)*val[:,:,i:i+1]
        states.append(h)
    z=(scan(gate,val,initial)-torch.cat(states,2)).abs().max().item()
    assert z<1e-11
    return z


def fit(data,order,arm,seed,folder):
    folder.mkdir(exist_ok=True)
    note=folder/"receipt.json"
    if note.exists():
        q=read_json(note)
        assert q["lock"]==sha_file(LOCK) and read_json(folder/"order.json")==order
        assert all(sha_file(folder/k)==a for k,a in q["products"].items())
        return
    torch.manual_seed(seed)
    m=Smoother().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=1e-4)
    log=[]
    for j,ix in enumerate(order,1):
        z,s,b,y=[x[ix] for x in data]
        d,h=m(z,s,arm)
        if j==1:
            assert d.abs().max()==0
        e=((b+d-y)/SCALE).square()
        opt.zero_grad(set_to_none=True)
        e.mean().backward()
        grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1).item()
        evidence=m.evidence.weight.grad.norm().item()
        opt.step()
        if j in (1,2) or j%20==0:
            log.append((j,e.mean().item(),e[:,:,:1].mean().item(),e[:,:,:5].mean().item(),
                        e[:,:,-5:].mean().item(),grad,evidence,h.var().item(),d.square().mean().item()))
        if j in STEPS:
            save(m.state_dict(),folder/f"step{j}.pt")
    assert np.isfinite(log).all() and log[1][6]>0
    with (folder/"training.csv").open("w") as f:
        rec=csv.writer(f)
        rec.writerow(("step","scaled_mse","first","early5","late5","gradient","evidence_gradient","state_var","increment_energy"))
        rec.writerows(log)
    write(folder/"order.json",order)
    write(note,dict(lock=sha_file(LOCK),updates=len(order),parameters=sum(p.numel() for p in m.parameters()),
          examples=sum(len(i) for i in order),products={p.name:sha_file(p) for p in folder.iterdir()}))


@torch.no_grad()
def predict(q,s,base,folder,arm,step):
    path=folder/f"step{step}.pt"
    r=read_json(folder/"receipt.json")
    assert r["lock"]==sha_file(LOCK) and r["products"][path.name]==sha_file(path)
    m=Smoother().cuda().eval()
    m.load_state_dict(torch.load(path,map_location="cuda",weights_only=True))
    d,_=m(q,s,arm)
    assert d.mean(2).abs().max()<1e-7
    return (base+d).cpu()


def summary(raw,out):
    table=[]
    for (domain,rate,step),bucket in pd.concat((raw,raw.assign(rate=0))).groupby(["modality","rate","checkpoint"]):
        for seed,frame in ((0,bucket),*bucket.groupby("seed")):
            for metric in METRICS:
                wide=frame.groupby(["group","file","arm"])[metric].mean().unstack()
                assert len(wide)==16
                for arm in ("bidirectional","frozen_mean"):
                    for ref in REFERENCES:
                        if arm!=ref:
                            table.append(dict(domain=domain,rate=rate,checkpoint=step,seed=seed,metric=metric,arm=arm,
                                              reference=ref,**boot(wide[[arm,ref]],gain)))
    effects=pd.DataFrame(table)
    effects.to_csv(out/"paired.csv",index=False)
    print(effects.query('rate==0 and checkpoint==320 and seed==0 and metric in ["mse","dynamic"]')
          .query('(arm=="bidirectional" and reference in ["parallel","causal","zero_native","frozen_mean","full"]) or (arm=="frozen_mean" and reference=="frozen_history")')
          [["domain","metric","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,action="append")
    p.add_argument("--scope",choices=("mixed","measured"),default="mixed")
    args=p.parse_args()
    out=OUT/args.scope
    out.mkdir(parents=True,exist_ok=True)
    seeds=args.seed or [42]
    configure()
    torch.set_num_threads(4)
    panels,details=load()
    contract=dict(code=sha_file(__file__),model=sha_file(ROOT/"smoother_model.py"),protocol=sha_file(ROOT/"PROTOCOL.md"),
                  folds=[list(g) for g in FOLDS],issued=sha_file(OUTPUT),data=details,arms=list(ARMS),steps=list(STEPS))
    if LOCK.exists():
        assert read_json(LOCK)==contract
    else:
        write(LOCK,contract)
    error=scan_audit(panels["measured"].inp[0])
    raw=[]
    for fold,g in enumerate(FOLDS):
        choice={k:fold_arrays(parts.rows,g) for k,parts in panels.items()}
        fit_indices={k:inds[0] for k,inds in choice.items()}
        counts=tuple(len(v) for v in fit_indices.values())
        train={arm:train_data(panels,fit_indices,arm) for arm in ARMS}
        for seed in seeds:
            order=pattern(counts,seed,args.scope)
            for arm in ARMS:
                fit(train[arm],order,arm,seed,out/f"{fold}_{seed}_{arm}")
            for domain,b in panels.items():
                ids=choice[domain][1]
                target=b.target[ids].cpu()
                part=SimpleNamespace(rows=[b.rows[i] for i in ids],target=target,mask=torch.ones_like(target[:,0],dtype=torch.bool))
                for step in STEPS:
                    issued={label:t[ids] for label,t in b.fields.items()}
                    for arm in ARMS:
                        q=b.inp[int(arm=="zero_native")][ids]
                        issued[arm]=predict(q,b.inp[2][ids],b.base[ids],out/f"{fold}_{seed}_{arm}",arm,step)
                    issued["zero_native_total"]=issued["zero_native"]-issued["frozen_mean"]+issued["frozen_history_mean"]
                    raw.extend(dict(r,modality=domain,boundary=part.rows[j//20%len(ids)]["boundary"])
                               for j,r in enumerate(physical_rows(part,issued,seed,step)))
        print(args.scope,"fold",fold,"complete",flush=True)
    values=pd.DataFrame(raw)
    id=["modality","file","origin","rate","checkpoint","seed","arm"]
    assert not values.duplicated([*id,"lead"]).any() and values.groupby(id).lead.nunique().eq(20).all()
    values=values.assign(first=values.mse.where(values.lead.eq(1)),early5=values.mse.where(values.lead.le(5)),
                         late5=values.mse.where(values.lead.ge(16)))
    values.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    summary(values,out)
    chosen=[*values[values.rate.eq(1)&values.lead.mod(2).eq(0)].index.to_list(),
            *values[values.rate.eq(2)&values.lead.le(10)].index.to_list()]
    shared=values.loc[chosen].copy()
    shared["physical_lead"]=np.where(shared.rate.eq(1),shared.lead//2,shared.lead)
    assert shared.groupby(["modality","file","boundary","arm","seed","checkpoint","physical_lead"]).rate.nunique().eq(2).all()
    shared.to_csv(out/"shared_clock.csv.gz",index=False,compression=GZIP)
    write(out/"receipt.json",dict(lock=sha_file(LOCK),models=len(seeds)*len(FOLDS)*len(ARMS),
          steps=len(seeds)*len(FOLDS)*len(ARMS)*STEPS[-1],rows=len(values),scan_audit_max=error,new_native_denoises=0,
          seeds=seeds,scope=args.scope,shared_clock_rows=len(shared),
          fits={p.parent.name:sha_file(p) for p in out.glob("*/receipt.json")},
          products={p.name:sha_file(p) for p in out.glob("*.csv*")}))


if __name__=="__main__":
    main()
