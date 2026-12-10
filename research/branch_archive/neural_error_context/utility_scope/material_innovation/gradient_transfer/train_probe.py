"""Same-window gradient transfer probe for the frozen material readout."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from fit_material import ANCHOR, HISTORY, LABELS, METRICS, banks, inputs, model_from, output, set_device
from fit_modal import schedule
from kinematics_data import digest
from material import Innovation
from physical_metrics import rows

HERE=Path(__file__).resolve().parent
ARMS=("mixed","fixed_weight","projected")
MEASURED="source"
CHECKS=(180,360)
REFERENCES=("native",ANCHOR,"prior_final",HISTORY,"selected_720")


def parts(pools,tabs,ids,scales):
    aspects=[torch.cat(q) for q in zip(*(inputs(p,j,"native_material") for p,j in zip(pools,ids)))]
    s,y=[torch.cat([p[k][i] for p,i in zip(pools,ids)]) for k in (ANCHOR,"y")]
    labels=np.concatenate([tab.domain.iloc[i].to_numpy() for tab,i in zip(tabs,ids)])
    mask=torch.as_tensor(labels==MEASURED,device="cuda")
    sigma=torch.as_tensor([scales[k] for k in labels],device="cuda",dtype=torch.float32)
    assert mask.any() and not mask.all()
    return aspects,s,y,mask,sigma


def gradients(model,packet):
    f,s,y,mask,sigma=packet
    quantity,*_=output(model,f,"native_material")
    deviance=(s+quantity-y).square().mean((1,2,3,4))
    norm=deviance/sigma
    primary=norm.masked_fill(~mask,0).mean()
    secondary=norm.masked_fill(mask,0).mean()
    u=torch.autograd.grad(primary,tuple(model.parameters()),retain_graph=True)
    v=torch.autograd.grad(secondary,tuple(model.parameters()))
    full_u,full_v=[torch.cat([z.flatten() for z in grad]) for grad in (u,v)]
    product=(full_u*full_v).sum()
    factor=(-(product)/full_u.square().sum().clamp_min(1e-20)).clamp(min=0)
    cosine=product/(full_u.norm()*full_v.norm()).clamp_min(1e-20)
    return u,v,factor,cosine,full_u.norm(),full_v.norm(),primary.detach(),secondary.detach()


def fit(destination,path,actual,pools,tabs,scales,draws):
    model=Innovation().cuda()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0005)
    tracking=[]
    ledger=hashlib.sha256()
    snapshots={}
    first=0.
    for step,ids in enumerate(draws,1):
        for idx in ids:
            ledger.update(idx.astype(np.int64).tobytes())
        info=parts(pools,tabs,ids,scales)
        u,v,factor,cosine,lm,ls,ms,ss=gradients(model,info)
        coefficient=0. if actual=="mixed" else FIXED if actual=="fixed_weight" else float(factor)
        optimizer.zero_grad(set_to_none=True)
        for weight,a,b in zip(model.parameters(),u,v):
            weight.grad=(1+coefficient)*a+b
        g=torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        optimizer.step()
        current=[step,float(factor),float(cosine),float(lm),float(ls),float(ms),float(ss),float(g),coefficient]
        assert np.isfinite(current).all()
        tracking.append(current)
        if step in CHECKS:
            save=destination/f"{actual}_{step}.pt"
            torch.save(model.state_dict(),save)
            snapshots[str(step)]=digest(save)
            print(actual,step,round(float(cosine),4),round(coefficient,4),flush=True)
    df=pd.DataFrame(tracking,columns=["step","projected_factor","group_cosine","measured_norm","numerical_norm",
                                      "measured_loss","numerical_loss","combined_norm","applied_extra_measured"])
    df.to_csv(destination/f"{actual}_training.csv",index=False)
    return dict(weights=snapshots,batches=ledger.hexdigest(),steps=len(draws),
                conflict_fraction=float(df.group_cosine.lt(0).mean()),parameters=sum(p.numel() for p in model.parameters()))


@torch.inference_mode()
def evaluate(root,dev,indices,prev):
    output_rows=[]
    for step in CHECKS:
        models={arm:model_from(root/f"{arm}_{step}.pt") for arm in ARMS}
        models["selected_720"]=model_from(prev)
        for data,index in zip(dev,indices):
            for j in range(0,len(index),12):
                ix=np.arange(j,min(len(index),j+12))
                s,y=data[ANCHOR][ix],data["y"][ix]
                tags=index.iloc[ix].to_dict("records")
                for sf in REFERENCES[:-1]:
                    output_rows.extend(dict(r,checkpoint=step) for r in rows(tags,sf,data[sf][ix],y,s))
                features=inputs(data,ix,"native_material")
                for arm,model in models.items():
                    d,*_=output(model,features,"native_material")
                    output_rows.extend(dict(r,checkpoint=step) for r in rows(tags,arm,s+d,y,s))
    return pd.DataFrame(output_rows)


def reports(root,res):
    res.to_csv(root/"physical_leads.csv.gz",index=False)
    k=["panel","checkpoint","domain","stratum","role","file","rate","arm"]
    table=res.assign(first=res.mse.where(res.lead.eq(1)),early5=res.mse.where(res.lead.le(5)),
                     late5=res.mse.where(res.lead.ge(16)))
    files=table.groupby([*k,"member","origin"])[list(METRICS)].mean().groupby(level=k).mean().reset_index()
    files.to_csv(root/"files.csv.gz",index=False)
    out=[]
    for key,g in files.groupby(k[:4]):
        for ref in sorted(set(g.arm)-{"projected"}):
            for metric in ("mse","dynamic","first","early5","late5","lag1","lag4"):
                try_ = paired(g[g.arm.isin(("projected",ref))],metric,"arm","projected",ref)
                if try_:
                    out.append(dict(zip(k[:4],key),reference=ref,metric=metric,**try_))
    pd.DataFrame(out).to_csv(root/"paired.csv",index=False)
    labels=dict(LABELS,mixed="Ordinary continuation",fixed_weight="Fixed reweighting",
                projected="Projected continuation",selected_720="Frozen original 720")
    v=res[res.checkpoint.eq(360)].groupby(["panel","domain","stratum","file","rate","arm","lead"]).mse.mean()
    v=v.groupby(level=["panel","domain","stratum","file","arm","lead"]).mean()
    v=v.groupby(level=["panel","domain","stratum","arm","lead"]).mean().reset_index()
    for key,g in v.groupby(["panel","domain","stratum"]):
        m=g.pivot(index="lead",columns="arm",values="mse")
        render(m,{name:labels[name] for name in ("native",ANCHOR,"prior_final","selected_720",*ARMS)},
               root/("_".join(key)))


def main():
    global FIXED
    set_device()
    root=HERE/"screen42"
    root.mkdir(exist_ok=True)
    pools,tabs,sources=banks()
    prior=HERE.parent/"replication"/"42"
    m=json.loads((prior/"receipt.json").read_text())
    initial=prior/"native_material_360.pt"
    final=prior/"native_material_720.pt"
    assert digest(initial)==m["training"]["native_material"]["weights"]["360"]
    assert digest(final)==m["training"]["native_material"]["weights"]["720"]
    assert sources==m["upstream"]
    sampler=schedule(tabs[0],tabs[1],720,42)
    assert all(len(i)>0 and len(j)>0 for i,j in sampler)
    draws=sampler[360:]
    w=m["fixed_training_mse_scale"]
    first=Innovation().cuda()
    first.load_state_dict(torch.load(initial,map_location="cpu",weights_only=True))
    small=[]
    for i,ids in enumerate(draws[:32]):
        _,_,factor,cosine,lm,ls,_,_=gradients(first,parts(pools[:2],tabs[:2],ids,w))
        small.append(dict(batch=i+361,coeff=float(factor),cosine=float(cosine),measured_norm=float(lm),numeric_norm=float(ls)))
    check=pd.DataFrame(small)
    FIXED=float(check.coeff.mean())
    check.to_csv(root/"frozen_gradients.csv",index=False)
    print("Frozen conflict fraction",float(check.cosine.lt(0).mean()),"matched fixed coefficient",FIXED,flush=True)
    runs={name:fit(root,initial,name,pools[:2],tabs[:2],w,draws) for name in ARMS}
    assert len({v["batches"] for v in runs.values()})==1
    evidence=evaluate(root,pools[2:],tabs[2:],final)
    reports(root,evidence)
    (root/"receipt.json").write_text(json.dumps(dict(code=digest(Path(__file__)),source=sources,steps=360,seed=42,
        initial=digest(initial),original_full_budget=digest(final),fixed_train_only_coefficient=FIXED,
        weights=runs,physics_rows=len(evidence),optimizer_reset_matched=True,
        training_domains_not_used_at_issue=True,reserved_files_opened=0,extra_native_denoises=0),indent=2)+"\n")
    print("Completed",len(evidence),"actual lead scores for the matched gradient experiment.",flush=True)


if __name__=="__main__":
    main()
