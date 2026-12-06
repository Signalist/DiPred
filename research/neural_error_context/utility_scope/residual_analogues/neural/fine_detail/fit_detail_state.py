"""Test recurrent and matched controls with true 20-frame full-grid MSE."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from detail_state import ARMS, BASE, DetailState, encode_inputs, haar_pack, physical
from episode_data import Support
from fit_material import METRICS, REFERENCES, banks, set_device
from kinematics_data import digest
from measured_attention import ID, batches, choose
from physical_metrics import rows
from projected_phase import short_issues
from revision_data import load_roles
from revision_refs import compare_simple

HERE=Path(__file__).resolve().parent
OUT=HERE/"neural"
STEPS=(300,600)
EXTRA=("linear","strong_direct","ordinary_ridge")
DISPLAY=dict(native="Native DiPred",simple_refit="SimpleRes",ordinary_logit="Ordinary",midpoint="Fixed 50/50",
             state_native="Native signed state",parallel_native="Parallel",state_history="History query",
             state_motion="Motion support",state_mispaired="Mismatched support")


def select(bank, ix):
    return {k:v[ix] for k,v in bank.items()}


def build_model():
    return DetailState().cuda()


def restore(root,arm,step,lock):
    path=root/f"{arm}_{step}.pt"
    assert digest(path)==lock["weights"][str(step)]
    net=build_model()
    net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return net.eval()


def fit(root,arm,bank,schedule,scale,seed):
    torch.manual_seed(seed)
    net=build_model()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0005)
    records,weights=[],{}
    for step,indices in enumerate(schedule,1):
        chunk=select(bank,indices)
        mid=.5*(chunk[BASE]+chunk["ordinary_logit"])
        evidence,query=encode_inputs(chunk,arm)
        proposed,state=net(evidence,query,arm=="parallel_native")
        physical_update=physical(proposed)
        forecast=mid+physical_update
        if step==1:
            assert torch.equal(forecast,mid)
        residual=forecast-chunk["y"]
        per=residual.square().mean((1,3,4))
        loss=per.mean()/scale
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        obs=net.observed.weight.grad.norm()
        core=net.state.weight_hh_l0.grad.norm()
        if step==4:
            assert min(obs.item(),core.item())>0
            assert physical_update.isfinite().all()
        opt.step()
        with torch.no_grad():
            vals=torch.stack((loss,per.mean(),per[:,0].mean(),per[:,:5].mean(),per[:,-5:].mean(),
                              (residual-residual.mean(2,keepdim=True)).square().mean(),physical_update.square().mean(),
                              state.var(dim=2).mean(),grad,obs,core)).cpu().tolist()
        assert np.isfinite(vals).all()
        records.append((step,*vals))
        if step in STEPS:
            snap=root/f"{arm}_{step}.pt"
            torch.save(net.state_dict(),snap)
            weights[str(step)]=digest(snap)
            print(arm,step,"physical training MSE",round(vals[1],9),flush=True)
    cols=("update","loss","mse","first","early5","late5","dynamic","correction_energy","state_variance","grad","observed_grad","state_grad")
    pd.DataFrame(records,columns=cols).to_csv(root/f"{arm}_training.csv",index=False)
    return dict(weights=weights,parameters=sum(p.numel() for p in net.parameters()),zero_update_start=True,
                observed_grad_step4=records[3][-2],state_grad_step4=records[3][-1])


@torch.inference_mode()
def predict(net,bank,arm):
    preds=[]
    for start in range(0,len(bank["x"]),12):
        chunk={k:v[start:start+12] for k,v in bank.items() if k!="y"}
        e,q=encode_inputs(chunk,arm)
        bands,_=net(e,q,arm=="parallel_native")
        px=physical(bands)
        assert torch.isfinite(px).all() and (haar_pack(px)[:,-2:].abs().max()<1e-7)
        preds.append(px)
    return torch.cat(preds)


def evaluate(root,bank,index,info,archive):
    y,s,o=(bank[k] for k in ("y",BASE,"ordinary_logit"))
    midpoint=.5*(s+o)
    meta=index[[*ID,"shift"]].to_dict("records")
    table=[]
    references={k:bank[k] for k in (*REFERENCES,*(EXTRA if archive else ())) }
    references["midpoint"]=midpoint
    for arm,p in references.items():
        raw=rows(meta,arm,p,y,s)
        for ckpt in STEPS:
            table.extend(dict(r,checkpoint=ckpt) for r in raw)
    for arm in ARMS:
        for ckpt in STEPS:
            net=restore(root,arm,ckpt,info[arm])
            field=midpoint+predict(net,bank,arm)
            table.extend(dict(r,checkpoint=ckpt) for r in rows(meta,arm,field,y,s))
    return pd.DataFrame(table)


def report(root,raw):
    assert not raw.duplicated([*ID,"shift","arm","checkpoint","lead"]).any()
    assert raw.groupby([*ID,"shift","arm","checkpoint"]).lead.nunique().eq(20).all()
    raw.to_csv(root/"physical_leads.csv.gz",index=False)
    a=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),late5=raw.mse.where(raw.lead.ge(16)))
    fields=["panel","stratum","checkpoint","role","domain","file","rate","arm"]
    f=a.groupby(fields)[list(METRICS)].mean().reset_index()
    f.to_csv(root/"physical_files.csv",index=False)
    compare=[]
    for key,part in f.groupby(fields[:3]):
        for arm in ARMS:
            for ref in sorted(set(part.arm)-{arm}):
                ones=part[part.arm.isin((arm,ref))]
                for metric in METRICS[:8]:
                    row=paired(ones,metric,"arm",arm,ref)
                    compare.append(dict(zip(fields[:3],key),arm=arm,reference=ref,metric=metric,**row))
    pd.DataFrame(compare).to_csv(root/"paired.csv",index=False)
    line=a.groupby([*fields,"lead"]).mse.mean().groupby(level=[*fields[:3],"arm","lead"]).mean().reset_index()
    line.to_csv(root/"curves.csv",index=False)
    for (panel,stratum),g in line[line.checkpoint.eq(STEPS[-1])].groupby(fields[:2]):
        m=g.pivot(index="lead",columns="arm",values="mse")
        assert list(m.index)==list(range(1,21))
        render(m,DISPLAY,root/f"{panel}_{stratum}")


def main(seed):
    set_device()
    root=OUT/str(seed)
    root.mkdir(parents=True,exist_ok=True)
    known,labels,history=banks()
    train,index=choose(known,labels,"fit")
    dev,registered=choose(known,labels,"development")
    spare,indices,archive=load_roles(("source_selection",),["x","y",*REFERENCES,*EXTRA])
    compare_simple(spare)
    spare["support"]=short_issues(spare["x"],Support())
    indices=indices.assign(panel="staggered",stratum="all")
    assert set(registered.file)==set(indices.file) and set(index.file).isdisjoint(indices.file)
    schedule=batches(index,seed,STEPS[-1])
    e=train["y"]-.5*(train[BASE]+train["ordinary_logit"])
    scale=float(e.square().mean())
    xi={k:v[:2] for k,v in train.items()}
    xi_hat=dict(xi,y=123.+xi["y"].flip(0))
    for candidate in ARMS:
        assert all(torch.equal(a,b) for a,b in zip(encode_inputs(xi,candidate),encode_inputs(xi_hat,candidate)))
    info={arm:fit(root,arm,train,schedule,scale,seed) for arm in ARMS}
    assert len({r["parameters"] for r in info.values()})==1
    raw=pd.concat((evaluate(root,dev,registered.assign(shift=-1),info,False),
                   evaluate(root,spare,indices,info,True)),ignore_index=True)
    report(root,raw)
    rec=dict(code=digest(HERE/"fit_detail_state.py"),network=digest(HERE/"detail_state.py"),registry=history,
             staggered_archive=archive,training_windows=len(index),original_fit_files=index.file.nunique(),
             original_held_files=registered.file.nunique(),held_ordinary_windows=len(registered),held_staggered_windows=len(indices),
             weights=info,seed=seed,training_scale=scale,updates=STEPS[-1],snapshots=STEPS,
             same_sample_schedule=hashlib.sha256(np.stack(schedule).tobytes()).hexdigest(),
             scored_physical_leads=len(raw),independent_confirmation_opened=0,native_followup_calls=0,
             objective="full coarse-grid physical future MSE",original_grid_used_in_training=False)
    (root/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
    print("Verified",len(raw),"physically held lead scores",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    main(p.parse_args().seed)
