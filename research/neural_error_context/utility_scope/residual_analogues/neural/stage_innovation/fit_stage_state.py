"""Fit a free Haar decoder with paired stage and final-physical controls."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from bind_stage_archive import OUT as BINDING
from fit_material import METRICS, set_device
from kinematics_data import digest
from measured_attention import ID, batches
from neural_archive import POINT_FIELDS, canonical_bank
from physical_metrics import rows
from stage_directions import BASE, HERE, group
from band_basis import tile
from stage_state import ARMS, StageState, common_span, decode, input_fields

OUT=HERE/"state"
STEPS=(240,480)
REFS=(*POINT_FIELDS,"linear","persistence","past_mean")
LABELS=dict(native="Native",simple_refit="SimpleRes",ordinary_logit="Ordinary combination",midpoint="Fixed midpoint",
            ordered="Ordered stage state",time_wrong="Lead mismatch",space_wrong="Space mismatch",
            physical="Final physical state",parallel_ordered="Parallel stage head")


def restore(root,arm,step,stamp):
    path=root/f"{arm}_{step}.pt"
    assert digest(path)==stamp["weights"][str(step)]
    m=StageState().cuda()
    m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return m.eval()


def fit(root,arm,data,plan,scale,seed):
    torch.manual_seed(seed)
    net=StageState().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0005)
    steps,weights=[],{}
    for k,ix in enumerate(plan,1):
        obs={name:v[ix] for name,v in data.items() if name!="y"}
        mid=.5*(obs[BASE]+obs["ordinary_logit"])
        a,b=input_fields(obs,arm)
        coeff,mem=net(a,b,arm=="parallel_ordered")
        update=decode(coeff,common_span(obs))
        estimate=mid+update
        if k==1:
            assert torch.equal(estimate,mid)
        err=estimate-data["y"][ix]
        per=err.square().mean((1,3,4))
        loss=per.mean()/scale
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g=torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        basegrad=net.local.weight.grad.norm()
        stategrad=net.state.weight_hh_l0.grad.norm()
        if k==4:
            assert min(basegrad.item(),stategrad.item())>0
        opt.step()
        with torch.no_grad():
            vals=torch.stack((loss,per.mean(),per[:,0].mean(),per[:,:5].mean(),per[:,-5:].mean(),
                              (err-err.mean(2,keepdim=True)).square().mean(),update.square().mean(),mem.var(dim=2).mean(),
                              g,basegrad,stategrad)).cpu().tolist()
        assert np.isfinite(vals).all()
        steps.append((k,*vals))
        if k in STEPS:
            save=root/f"{arm}_{k}.pt"
            torch.save(net.state_dict(),save)
            weights[str(k)]=digest(save)
            print(arm,k,"training physical MSE",round(vals[1],9),flush=True)
    names=("update","loss","mse","first","early5","late5","dynamic","correction_energy","state_variance","grad","input_grad","state_grad")
    pd.DataFrame(steps,columns=names).to_csv(root/f"{arm}_training.csv",index=False)
    return dict(weights=weights,parameters=sum(p.numel() for p in net.parameters()),zero_update_start=True,
                input_grad_step4=steps[3][-2],state_grad_step4=steps[3][-1])


@torch.inference_mode()
def predict(model,bank,arm):
    out=[]
    for offset in range(0,len(bank["x"]),12):
        obs={k:v[offset:offset+12] for k,v in bank.items() if k!="y"}
        a,b=input_fields(obs,arm)
        d,_=model(a,b,arm=="parallel_ordered")
        basis=common_span(obs)
        delta=decode(d,basis)
        v=group(tile(delta)).double()
        assert torch.isfinite(v).all()
        for q in basis:
            ratio=(q*v).sum(-1).abs()/v.square().sum(-1).clamp_min(1e-16).sqrt()
            assert ratio.max()<2e-5
        out.append(delta)
    return torch.cat(out)


def evaluate(root,bank,label,metadata):
    p,y=bank[BASE],bank["y"]
    middle=.5*(p+bank["ordinary_logit"])
    ready=label[[*ID,"shift"]].to_dict("records")
    fixed={k:bank[k] for k in REFS}
    fixed["midpoint"]=middle
    line=[]
    for arm,g in fixed.items():
        exact=rows(ready,arm,g,y,p)
        for step in STEPS:
            line.extend(dict(r,checkpoint=step) for r in exact)
    for arm in ARMS:
        for it in STEPS:
            model=restore(root,arm,it,metadata[arm])
            z=middle+predict(model,bank,arm)
            line.extend(dict(r,checkpoint=it) for r in rows(ready,arm,z,y,p))
    return pd.DataFrame(line)


def report(raw,root):
    assert not raw.duplicated([*ID,"shift","arm","checkpoint","lead"]).any()
    assert raw.groupby([*ID,"shift","arm","checkpoint"]).lead.nunique().eq(20).all()
    raw.to_csv(root/"physical_leads.csv.gz",index=False)
    t=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),late5=raw.mse.where(raw.lead.ge(16)))
    names=["panel","stratum","checkpoint","role","domain","file","rate","arm"]
    f=t.groupby(names)[list(METRICS)].mean().reset_index()
    f.to_csv(root/"physical_files.csv",index=False)
    results=[]
    for i,g in f.groupby(names[:3]):
        for arm in ("ordered","parallel_ordered","physical"):
            for ref in sorted(set(g.arm)-{arm}):
                for metric in METRICS[:8]:
                    delta=paired(g[g.arm.isin((arm,ref))],metric,"arm",arm,ref)
                    results.append(dict(zip(names[:3],i),arm=arm,ref=ref,metric=metric,**delta))
    pd.DataFrame(results).to_csv(root/"paired.csv",index=False)
    curve=t.groupby([*names,"lead"]).mse.mean().groupby(level=[*names[:3],"arm","lead"]).mean().reset_index()
    curve.to_csv(root/"curves.csv",index=False)
    for (panel,stratum),g in curve[curve.checkpoint.eq(STEPS[-1])].groupby(names[:2]):
        pivot=g.pivot(index="lead",columns="arm",values="mse")
        assert list(pivot.index)==list(range(1,21))
        render(pivot,LABELS,root/f"{panel}_{stratum}")


def main(seed):
    set_device()
    root=OUT/str(seed)
    root.mkdir(parents=True,exist_ok=True)
    (train,index),(valid,label),identity=canonical_bank()
    sequence=batches(index,seed,STEPS[-1])
    target=train["y"]-.5*(train[BASE]+train["ordinary_logit"])
    scale=float(target.square().mean())
    for arm in ARMS:
        mini={k:v[:2] for k,v in train.items()}
        later=dict(mini,y=mini["y"].flip(0)+33.)
        assert all(torch.equal(a,b) for a,b in zip(input_fields(mini,arm),input_fields(later,arm)))
    archive={arm:fit(root,arm,train,sequence,scale,seed) for arm in ARMS}
    assert len({r["parameters"] for r in archive.values()})==1
    small=pd.read_csv(BINDING/"matched_windows.csv")
    small=small[small.role.eq("source_selection") & small.binding.eq("verified_context_target_and_native")]
    ids=label.reset_index().merge(small[["file","origin"]],on=["file","origin"],validate="one_to_one")["index"].to_numpy()
    assert len(ids)==15
    held=evaluate(root,valid,label,archive)
    small=evaluate(root,{k:v[ids] for k,v in valid.items()},label.iloc[ids].assign(panel="bound_start",stratum="bound"),archive)
    both=pd.concat((held,small),ignore_index=True)
    report(both,root)
    manifest=dict(code=digest(HERE/"fit_stage_state.py"),archiver=digest(HERE/"neural_archive.py"),model=digest(HERE/"stage_state.py"),
                  identity=identity,seed=seed,training_count=len(index),training_files=index.file.nunique(),
                  held_count=len(label),held_files=label.file.nunique(),bound_subset_count=len(ids),training_scale=scale,
                  snapshots=STEPS,schedule=hashlib.sha256(np.stack(sequence).tobytes()).hexdigest(),weights=archive,
                  physical_leads=len(both),native_followup_calls=0,independent_confirmation_opened=0)
    (root/"receipt.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("Verified",len(both),"held lead errors on canonical and nested bound issues",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    main(p.parse_args().seed)
