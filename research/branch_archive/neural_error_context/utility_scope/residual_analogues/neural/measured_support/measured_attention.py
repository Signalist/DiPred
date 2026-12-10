"""Forecast residuals by querying legal observed hindcast errors at each lead."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from analyze_alignment import paired, render
from fit_material import METRICS, REFERENCES, banks, set_device
from kinematics_data import digest
from learned_basis import ANCHOR, HISTORY, field_from, tiles
from physical_metrics import rows
from projected_phase import CUTS
from residual_neural import frame_matrix
from state_data import CHECKPOINT

HERE=Path(__file__).resolve().parent
OUT=HERE/"screen"
ARMS=("signed_native","motion_native","mispaired_native","signed_parallel","signed_history")
WIDTH=24
HEAD=ARMS[0]
ID=("panel","role","domain","file","member","origin","rate","stratum")


def available(bank,arm):
    x,h,e=(bank[k] for k in ("x",HISTORY,"support"))
    last=x[:,:,-1:]
    patches=tiles(x-x.mean(2,keepdim=True)).flatten(1,2).flatten(2)
    unit=patches.square().mean(-1,keepdim=True).sqrt().clamp_min(5e-5)
    scale=unit[:,:,None]
    histogram=(frame_matrix(x-last)/scale).asinh().flatten(2)
    anchor=(frame_matrix(last)/scale).asinh().flatten(2)
    x_input=torch.cat((histogram,anchor,(unit.log()+6.).clamp(-7,7)),dim=-1)
    e_cases=e.split(4,dim=2)
    x_cases=[x[:,:,c:c+4] for c in CUTS]
    past=[x[:,:,c-1:c] for c in CUTS]
    predictions=[m-v for m,v in zip(x_cases,e_cases)]
    shift=[p-x0 for p,x0 in zip(predictions,past)]
    velocity=[p-torch.cat((x0,p[:,:,:-1]),dim=2) for p,x0 in zip(predictions,past)]
    condition=torch.cat(tuple(frame_matrix(torch.cat(q,dim=2)) for q in (shift,velocity)),dim=-1)
    condition=(condition/scale).asinh()
    hloc=torch.linspace(.25,1,4,device=x.device).repeat(3)
    condition=torch.cat((condition,hloc[None,None,:,None].expand(len(x),16,-1,-1)),dim=-1)
    value=frame_matrix(e)
    if arm=="motion_native":
        motion = [p-torch.cat((x0,p[:,:,:-1]),dim=2) for p,x0 in zip(x_cases,past)]
        delta=frame_matrix(torch.cat(motion,dim=2))
        value=F.normalize(delta,dim=-1,eps=1e-10)*value.norm(dim=-1,keepdim=True)
    if arm=="mispaired_native":
        value=value.roll(4,dims=2)
    q=bank["empirical"] if arm=="signed_history" else bank["native"]
    qdiff=q-torch.cat((last,q[:,:,:-1]),dim=2)
    hdiff=h-torch.cat((last,h[:,:,:-1]),dim=2)
    query=torch.cat([frame_matrix(u) for u in (q-h,qdiff,h-last,hdiff)],dim=-1)
    return x_input,(query/scale).asinh(),condition,(value/scale).asinh(),scale


class StateReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.obs=nn.Linear(337,WIDTH)
        self.global_query=nn.Linear(20*64,WIDTH)
        self.query=nn.Linear(64,WIDTH)
        self.key=nn.Linear(33,WIDTH)
        self.value=nn.Linear(16,WIDTH)
        self.join=nn.Linear(2*WIDTH,WIDTH)
        self.state=nn.GRUCell(WIDTH,WIDTH)
        self.decoder=nn.Linear(4*WIDTH+1,WIDTH)
        self.physical=nn.Linear(WIDTH,256)
        nn.init.zeros_(self.physical.weight)
        nn.init.zeros_(self.physical.bias)

    def forward(self,observation,query,keys,values,scale,arm):
        n,patch,t,_=query.shape
        obs=self.obs(observation.flatten(0,1))
        initial=(obs+self.global_query(query.flatten(2).flatten(0,1))).tanh()
        q=self.query(query.flatten(0,1)).tanh()
        k=self.key(keys.flatten(0,1)).tanh()
        v=self.value(values.flatten(0,1)).tanh()
        scores=(q+obs[:,None]).bmm(k.transpose(1,2))*(WIDTH**-.5)
        attention=scores.softmax(dim=-1)
        summary=attention.bmm(v)
        driving=self.join(torch.cat((q,summary),dim=-1)).tanh()
        if arm=="signed_parallel":
            z=self.state(driving.flatten(0,1),initial.repeat_interleave(t,dim=0)).unflatten(0,(n*patch,t))
        else:
            state=initial
            states=[]
            for ft in driving.unbind(1):
                state=self.state(ft,state)
                states.append(state)
            z=torch.stack(states,dim=1)
        lead=torch.linspace(.05,1,t,device=q.device)[None,:,None].expand(n*patch,-1,-1)
        layer=torch.cat((q,z,summary,initial[:,None].expand(-1,t,-1),lead),dim=-1)
        result=self.physical(F.silu(self.decoder(layer))).reshape(n,patch,t,256)*scale
        return field_from(result.reshape(n,4,4,t,2,8,16).transpose(3,4)),z,attention


def choose(packs,ids,split):
    labels=pd.concat([x.assign(split="fit" if j<2 else "development") for j,x in enumerate(ids)],ignore_index=True)
    mask=labels.domain.eq("source")&labels.split.eq(split)
    if split=="fit":
        mask&=~labels.duplicated(["domain","file","origin","rate","member"],keep="first")
    values={r:torch.cat([p[r] for p in packs])[mask.to_numpy()] for r in (*REFERENCES,"x","y","support")}
    return values,labels[mask].reset_index(drop=True)


def batches(index,seed,steps):
    rng=np.random.default_rng(seed)
    pool={k:[g.index.to_numpy() for _,g in v.groupby("panel")] for k,v in index.groupby("file")}
    files=sorted(pool)
    return [np.array([rng.choice(pool[f][rng.integers(len(pool[f]))]) for f in
                      rng.choice(files,12,replace=False)]) for _ in range(steps)]


def train(root,arm,fields,simple,y,draws,seed,training_scale,snapshots):
    torch.manual_seed(seed)
    model=StateReadout().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0005)
    trace,weights=[],{}
    signature=hashlib.sha256()
    start=perf_counter()
    for step,idx in enumerate(draws,1):
        signature.update(idx.astype(np.int64).tobytes())
        d,z,a=model(*(f[idx] for f in fields),arm)
        prediction=simple[idx]+d
        if step==1:
            assert torch.equal(prediction,simple[idx])
        errors=(prediction-y[idx]).square().mean((1,3,4))
        loss=errors.mean()/training_scale
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        support_gradient=model.key.weight.grad.norm()
        state_gradient=model.state.weight_hh.grad.norm()
        if step==3:
            assert min(float(support_gradient),float(state_gradient))>0
        opt.step()
        with torch.no_grad():
            entropy=-(a*a.clamp_min(1e-10).log()).sum(-1).mean()
            vals=torch.stack((loss,grad,support_gradient,state_gradient,z.var(dim=1).mean(),entropy,
                              d.square().mean(),errors.mean(),errors[:,0].mean(),errors[:,:5].mean(),
                              errors[:,-5:].mean())).cpu().tolist()
        assert np.isfinite(vals).all()
        trace.append((step,*vals))
        if step in snapshots:
            file=root/f"{arm}_{step}.pt"
            torch.save(model.state_dict(),file)
            weights[str(step)]=digest(file)
            print(arm,step,"physical training error",vals[7],"elapsed",round(perf_counter()-start,2),flush=True)
    labels=("update","loss","grad","support_grad","state_grad","state_var","attention_entropy",
            "energy","mse","first","early5","late5")
    pd.DataFrame(trace,columns=labels).to_csv(root/f"{arm}_training.csv",index=False)
    return dict(weights=weights,samples_drawn=sum(map(len,draws)),draws_sha256=signature.hexdigest(),
                parameters=sum(p.numel() for p in model.parameters()),exact_zero_initial_prediction=True,
                step3_support_and_state_gradient=[trace[2][3],trace[2][4]])


@torch.inference_mode()
def score(root,bank,index,fields,snaps,receipts):
    table=[]
    for step in snaps:
        models={}
        for arm in ARMS:
            filename=root/f"{arm}_{step}.pt"
            assert digest(filename)==receipts[arm]["weights"][str(step)]
            m=StateReadout().cuda().eval()
            m.load_state_dict(torch.load(filename,map_location="cpu",weights_only=True))
            models[arm]=m
        for pos in range(0,len(index),12):
            j=np.arange(pos,min(pos+12,len(index)))
            y,v=(bank[k][j] for k in ("y",ANCHOR))
            meta=index.iloc[j].to_dict("records")
            for name in REFERENCES:
                table.extend(dict(q,checkpoint=step) for q in rows(meta,name,bank[name][j],y,v))
            for arm,model in models.items():
                d,_,_=model(*(f[j] for f in fields[arm]),arm)
                table.extend(dict(q,checkpoint=step) for q in rows(meta,arm,v+d,y,v))
    return pd.DataFrame(table)


def report(raw,root):
    assert not raw.duplicated([*ID,"checkpoint","lead","arm"]).any()
    assert raw.groupby([*ID,"checkpoint","arm"]).lead.size().eq(20).all()
    raw.to_csv(root/"physical_leads.csv.gz",index=False)
    t=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                 late5=raw.mse.where(raw.lead.ge(16)))
    keys=["panel","stratum","checkpoint","role","domain","rate","file","arm"]
    per=t.groupby(keys)[list(METRICS)].mean().reset_index()
    per.to_csv(root/"physical_files.csv",index=False)
    evidence=[]
    view=keys[:3]
    for (panel,stratum,step),g in per.groupby(view):
        for ref in [x for x in (*ARMS,*REFERENCES) if x!=HEAD]:
            subset=g[g.arm.isin((HEAD,ref))]
            for metric in ("mse","dynamic","mean_field","lag1","lag4","first","early5","late5"):
                stat=paired(subset,metric,"arm",HEAD,ref)
                means=subset.groupby("arm")[metric].mean()
                evidence.append(dict(panel=panel,stratum=stratum,checkpoint=step,reference=ref,metric=metric,
                                     absolute=means[HEAD],reference_absolute=means[ref],**stat))
    pd.DataFrame(evidence).to_csv(root/"paired.csv",index=False)
    keys=["panel","stratum","checkpoint","file","lead","arm"]
    curve=t.groupby(keys).mse.mean().groupby(level=[k for k in keys if k!="file"]).mean().reset_index()
    curve.to_csv(root/"curves.csv",index=False)
    labels=dict(native="Native DiPred",simple_refit="Frozen SimpleRes",prior_final="Previous strong point",
                signed_native="Aligned signed support",motion_native="Matched motion",
                mispaired_native="Mispaired support",signed_history="History query",signed_parallel="Matched parallel")
    for (panel,stratum),g in curve[curve.checkpoint.eq(curve.checkpoint.max())].groupby(["panel","stratum"]):
        render(g.pivot(index="lead",columns="arm",values="mse"),labels,root/f"{panel}_{stratum}")


def main(seed,steps):
    set_device()
    root=OUT/str(seed)
    root.mkdir(parents=True,exist_ok=True)
    all_data,index,src=banks()
    train_bank,train_meta=choose(all_data,index,"fit")
    held_bank,held_meta=choose(all_data,index,"development")
    assert len(train_meta)==961 and len(held_meta)==90
    assert train_meta.file.nunique()==31 and held_meta.file.nunique()==15
    assert set(train_meta.file).isdisjoint(set(held_meta.file))
    f={k:available(train_bank,k) for k in ARMS}
    h={k:available(held_bank,k) for k in ARMS}
    poison=dict(held_bank,y=torch.full_like(held_bank["y"],float("nan")),
                 simple_refit=torch.full_like(held_bank[ANCHOR],float("nan")))
    for arm in ARMS:
        assert all(torch.equal(x,y) for x,y in zip(h[arm],available(poison,arm)))
    nopoison=dict(held_bank,native=torch.full_like(held_bank["native"],float("nan")))
    assert all(torch.equal(x,y) for x,y in zip(h["signed_history"],available(nopoison,"signed_history")))
    assert all(torch.equal(x,y) for x,y in zip(h[HEAD][:3],h["mispaired_native"][:3]))
    assert torch.equal(h[HEAD][3].roll(4,dims=2),h["mispaired_native"][3])
    fixed=(train_bank["y"]-train_bank[ANCHOR]).square().mean((1,2,3,4)).cpu().numpy()
    variance=float(train_meta.assign(v=fixed).groupby("file").v.mean().mean())
    sched=batches(train_meta,seed,steps)
    snaps=tuple(sorted({steps,*[a for a in (360,) if a<steps]}))
    fitted={k:train(root,k,f[k],train_bank[ANCHOR],train_bank["y"],sched,seed,variance,snaps) for k in ARMS}
    receipt=dict(code=digest(Path(__file__)),backbone=digest(CHECKPOINT),sources=src,seed=seed,steps=steps,
                 checkpoints=snaps,fit_windows=len(train_meta),fit_files=train_meta.file.nunique(),
                 held_windows=len(held_meta),held_files=held_meta.file.nunique(),training_risk_scale=variance,
                 frozen_center=ANCHOR,training=fitted,raw_files_disjoint=True,past_labels_only_in_features=True,
                 future_target_poison_invariance=True,history_native_poison_invariance=True,
                 confirmation_files_opened=0, native_calls_for_train_or_score=0)
    (root/"fit.json").write_text(json.dumps(receipt,indent=2)+"\n")
    data=score(root,held_bank,held_meta,h,snaps,fitted)
    report(data,root)
    receipt["physical_lead_rows"]=len(data)
    (root/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("Scored",len(data),"physical lead rows on 15 measured original files.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--steps",type=int,default=720)
    args=cli.parse_args()
    main(args.seed,args.steps)
