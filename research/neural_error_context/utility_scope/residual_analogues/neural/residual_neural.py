"""Single-issue local neural increments supervised with true 20-frame residuals."""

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

from analogue import DOMAINS, ID, coarsened, features
from analyze_alignment import paired, render
from fit_material import METRICS, REFERENCES, banks, set_device
from kinematics_data import digest
from learned_basis import HISTORY, field_from, tiles
from physical_metrics import rows
from state_data import CHECKPOINT

HERE = Path(__file__).resolve().parent
OUT = HERE/"screen"
ARMS = ("native_recurrent","native_parallel","history_recurrent","displaced_recurrent")
STRONG = "prior_final"
WIDTH = 24


def frame_matrix(x):
    grid = coarsened(x).flatten(1,2).permute(0,1,3,2,4,5)
    return grid.flatten(3)


def frame_context(bank, arm, shared):
    x, h = bank["x"], bank[HISTORY]
    last = x[:,:,-1:]
    fluct = tiles(x-x.mean(2,keepdim=True)).flatten(1,2).flatten(2).square().mean(-1,keepdim=True)
    s = fluct.sqrt().clamp_min(5e-5)
    amp = s[:,:,None]
    if arm=="history_recurrent":
        q = bank["empirical"]-h
    else:
        q = bank["native"]-h
    if arm=="displaced_recurrent":
        q = q.roll((8,16),(-2,-1))
    previous = F.pad(q[:,:,:-1],(0,0,0,0,1,0))
    lag = h-torch.cat((last,h[:,:,:-1]),dim=2)
    query = (torch.cat([frame_matrix(v) for v in (q,q-previous,h-last,lag)],dim=-1)/amp).asinh()
    return shared,query,amp


class Corrector(nn.Module):
    def __init__(self):
        super().__init__()
        self.history=nn.Linear(242,WIDTH)
        self.sequence=nn.Linear(20*64,WIDTH)
        self.enc=nn.Linear(64,WIDTH)
        self.state=nn.GRUCell(WIDTH,WIDTH)
        self.mix=nn.Linear(3*WIDTH+1,WIDTH)
        self.out=nn.Linear(WIDTH,256)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, history,query,amp,arm):
        n,patch,t,_=query.shape
        obs=self.history(history.flatten(0,1))
        context=self.sequence(query.flatten(2).flatten(0,1))
        init=(obs+context).tanh()
        q=self.enc(query.flatten(0,1)).tanh()
        if arm=="native_parallel":
            z=self.state(q.flatten(0,1),init.repeat_interleave(t,dim=0)).unflatten(0,(n*patch,t))
        else:
            z=[]
            prior=init
            for frame in q.unbind(1):
                prior=self.state(frame,prior)
                z.append(prior)
            z=torch.stack(z,dim=1)
        time=torch.linspace(.05,1,t,device=q.device).view(1,t,1).expand(n*patch,-1,-1)
        raw=self.out(F.silu(self.mix(torch.cat((z,q,init[:,None].expand(-1,t,-1),time),dim=-1)))).float()
        patch_field=(raw.reshape(n,patch,t,256)*amp).reshape(n,4,4,t,2,8,16).transpose(3,4)
        return field_from(patch_field),z


def context(bank):
    a,obs,_=features(bank)
    return torch.cat((a,obs),dim=-1).transpose(0,1)


def batches(index, steps, seed):
    rng=np.random.default_rng(seed)
    choice=[g.index.to_numpy() for _,g in index.groupby("rate")]
    return [np.concatenate([rng.choice(a,6,replace=False) for a in choice]) for _ in range(steps)]


def slice_fields(data,ix):
    return tuple(v[ix] for v in data)


def train(arm, data, index, target, center, order, snapshots, seed, out):
    torch.manual_seed(seed)
    net=Corrector().cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0005)
    physical=(target-center).square().mean((1,2,3,4)).cpu().numpy()
    rate_scale=index.assign(loss=physical).groupby(["rate","file"]).loss.mean().groupby(level=0).mean()
    scales=torch.as_tensor(index.rate.map(rate_scale).to_numpy(),device="cuda",dtype=torch.float32)
    ledger=hashlib.sha256()
    trace,weights=[],{}
    start=perf_counter()
    for step,ix in enumerate(order,1):
        ledger.update(ix.astype(np.int64).tobytes())
        d,z=net(*slice_fields(data,ix),arm)
        p=center[ix]+d
        error=(p-target[ix]).square().mean((1,3,4))
        loss=(error.mean(1)/scales[ix]).mean()
        if step==1:
            assert torch.equal(p,center[ix])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        overall=torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        internal=net.state.weight_hh.grad.norm()
        if step==3:
            assert float(internal)>0,arm
        optimizer.step()
        with torch.no_grad():
            stats=torch.stack((loss,overall,internal,z.var(dim=1).mean(),d.square().mean(),error.mean(),
                               error[:,0].mean(),error[:,:5].mean(),error[:,-5:].mean()))
            entries=stats.cpu().tolist()
        assert np.isfinite(entries).all()
        trace.append((step,*entries))
        if step in snapshots:
            f=out/f"{arm}_{step}.pt"
            torch.save(net.state_dict(),f)
            weights[str(step)]=digest(f)
            print(arm,step,"loss",entries[0],"seconds",round(perf_counter()-start),flush=True)
    cols=("update","objective","gradient","state_gradient","state_time_variance","update_energy","mse","first","early5","late5")
    pd.DataFrame(trace,columns=cols).to_csv(out/f"{arm}_training.csv",index=False)
    return dict(weights=weights,batches_sha256=ledger.hexdigest(),params=sum(w.numel() for w in net.parameters()),
                presentations=sum(len(i) for i in order),loss_rate_scale=rate_scale.to_dict(),
                exact_zero_start=True,step3_state_grad=trace[2][3])


@torch.inference_mode()
def evaluate(out,arms,index,bank,data,snapshots):
    entries=[]
    for step in snapshots:
        nets={}
        for arm in arms:
            m=Corrector().cuda().eval()
            m.load_state_dict(torch.load(out/f"{arm}_{step}.pt",map_location="cpu",weights_only=True))
            nets[arm]=m
        for s in range(0,len(index),12):
            ix=np.arange(s,min(s+12,len(index)))
            y,center=bank["y"][ix],bank[STRONG][ix]
            tags=index.iloc[ix].to_dict("records")
            for ref in REFERENCES:
                entries.extend(dict(v,checkpoint=step) for v in rows(tags,ref,bank[ref][ix],y,center))
            for arm,m in nets.items():
                d,_=m(*slice_fields(data[arm],ix),arm)
                entries.extend(dict(v,checkpoint=step) for v in rows(tags,arm,center+d,y,center))
    return pd.DataFrame(entries)


def report(out,leads):
    leads.to_csv(out/"physical_leads.csv.gz",index=False)
    raw=leads.assign(first=leads.mse.where(leads.lead.eq(1)),early5=leads.mse.where(leads.lead.le(5)),
                     late5=leads.mse.where(leads.lead.ge(16)))
    scope=["panel","domain","stratum","rate","checkpoint"]
    keys=scope+["role","file","arm"]
    f=raw.groupby(keys)[list(METRICS)].mean().reset_index()
    f.to_csv(out/"files.csv.gz",index=False)
    contrasts=[]
    for ident,g in f.groupby(scope):
        for ref in (STRONG,*[a for a in ARMS if a!="native_recurrent"],"simple_refit","native",
                    "strong_state_history","ordinary_logit","fforma6","empirical"):
            for metric in ("mse","dynamic","lag1","lag4","first","early5","late5"):
                ans=paired(g[g.arm.isin(("native_recurrent",ref))],metric,"arm","native_recurrent",ref)
                contrasts.append(dict(zip(scope,ident),reference=ref,metric=metric,**ans))
    pd.DataFrame(contrasts).to_csv(out/"paired.csv",index=False)
    shared=raw[(raw.domain.eq("numerical_controlled_cylinder"))&
               ((raw.rate.eq(1)&raw.lead.mod(2).eq(0))|(raw.rate.eq(2)&raw.lead.le(10)))].copy()
    shared["physical_frame"]=np.where(shared.rate.eq(1),shared.lead//2,shared.lead)
    k=["role","file","rate","checkpoint","arm","physical_frame"]
    common=shared.groupby(k).mse.mean().unstack("rate")
    assert set(common.columns)=={1,2} and common.notna().all().all()
    common.to_csv(out/"common_time.csv")
    curves=raw.groupby([*keys,"lead"]).mse.mean().groupby(level=[*scope,"arm","lead"]).mean().reset_index()
    curves.to_csv(out/"curves.csv",index=False)
    names=dict(native="Native DiPred",simple_refit="Frozen SimpleRes",prior_final="Frozen strong point",
               native_recurrent="Native recurrent",native_parallel="Matched parallel",
               history_recurrent="History recurrent",displaced_recurrent="Displaced Native")
    final=curves[curves.checkpoint.eq(curves.checkpoint.max())]
    for (panel,domain,stratum,rate,_),g in final.groupby(scope):
        render(g.pivot(index="lead",columns="arm",values="mse"),names,out/f"{panel}_{domain}_{stratum}_rate{rate}")


def assemble(data,indexes):
    index=pd.concat([i.assign(split="fit" if j<2 else "development") for j,i in enumerate(indexes)],ignore_index=True)
    fit=index.split.eq("fit")&index.domain.eq("numerical_controlled_cylinder")
    held=index.split.eq("development")&index.domain.isin(DOMAINS)
    sets=[]
    for take in (fit,held):
        selected={k:torch.cat([p[k] for p in data])[take.to_numpy()] for k in (*REFERENCES,"x","y","support")}
        sets.append((selected,index[take].reset_index(drop=True)))
    return sets


def main(seed,steps):
    set_device()
    out=OUT/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    data,ix,sources=banks()
    (f,fi),(h,hi)=assemble(data,ix)
    assert [len(fi),len(hi)]==[224,190]
    assert set(fi.file).isdisjoint(set(hi.file))
    schedule=batches(fi,steps,seed)
    snapshots=tuple(sorted({steps,*[s for s in (360,) if s<steps]}))
    initial=context(f)
    norm=context(h)
    fields={arm:frame_context(f,arm,initial) for arm in ARMS}
    held={arm:frame_context(h,arm,norm) for arm in ARMS}
    poison=dict(h,y=torch.full_like(h["y"],float("nan")),prior_final=torch.full_like(h[STRONG],float("nan")))
    assert all(torch.equal(c,d) for c,d in zip(held["native_recurrent"],frame_context(poison,"native_recurrent",context(poison))))
    checked={arm:train(arm,fields[arm],fi,f["y"],f[STRONG],schedule,snapshots,seed,out) for arm in ARMS}
    receipt=dict(code=digest(Path(__file__)),sources=sources,backbone=digest(CHECKPOINT),seed=seed,steps=steps,
                 weights=checked,checkpoints=snapshots,frozen_center=STRONG,training_windows=len(fi),held_windows=len(hi),
                 train_original_files=fi.file.nunique(),held_controlled_files=hi[hi.domain.eq("numerical_controlled_cylinder")].file.nunique(),
                 held_truth_and_anchor_poison_invariance=True,new_native_calls=0,confirmation_opened=0)
    (out/"fit.json").write_text(json.dumps(receipt,indent=2)+"\n")
    scored=evaluate(out,ARMS,hi,h,held,snapshots)
    report(out,scored)
    receipt["physical_rows"]=len(scored)
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=720)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    main(a.seed,a.steps)
