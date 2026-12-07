"""A free field correction conditioned on local signed, observed hindcasts."""
import argparse
import csv
import inspect
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from episode_data import Support
from load_signal import ROOT, measured_fold, source_provenance
from ridge_data import FOLDS, SCALE, fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from scale_screen import binding, feature_views
from score_external import GZIP, METRICS, measurements
from train_prefix import configure
from train_ridge import schedule

RUNS = ROOT / "runs"
LOCK = ROOT / "attention_lock.json"
STEPS = (160,320)
CUTS = (8,12,16)
ARMS = ("signed","power","mismatched","no_response","zero_native")
REFS = ("native","simple_refit","strong_direct","ordinary_ridge","prior_final","persistence","empirical","fforma6")
COMPARE = [(a,b) for a,b in (
    ("signed","power"), ("signed","mismatched"), ("signed","no_response"),
    ("signed","zero_native"), ("no_response","frozen_history"), ("zero_native","frozen_history"),
    ("signed","frozen_history"), ("signed","ordinary_ridge"), ("signed","prior_final"), ("signed","simple_refit"),
)]


def pool(x):
    return F.avg_pool3d(x, (1,2,2))


@torch.no_grad()
def support_fields(x, helper):
    keys,values=[],[]
    for cut in CUTS:
        prefix=x[:,:,:cut].contiguous()
        hd, aux = helper.forecasts(prefix)
        assert hd.shape==(len(x),2,4,32,64) and aux.shape==(len(x),2,2,4,32,64)
        end=prefix[:,:,-1:]
        latest=prefix[:,:,-5:-4]
        constant=(end-prefix.mean(2,keepdim=True)).expand_as(hd)
        delta=(end-latest).expand_as(hd)
        step=torch.arange(1,5,device=x.device,dtype=x.dtype)[None,None,:,None,None]
        timing=torch.ones_like(hd[:,:1])*step/4
        origin=torch.full_like(timing, cut/20)
        keys.append(torch.cat(tuple((v/SCALE).asinh() for v in (hd-end,aux[:,:,0]-hd,constant,delta))+(timing,origin),1))
        e=(x[:,:,cut:cut+4]-hd)/SCALE
        lag=torch.cat((torch.zeros_like(e[:,:,:1]),e.diff(dim=2)),2)
        values.append(torch.cat((e,lag),1).asinh())
    return pool(torch.cat(keys,2)), pool(torch.cat(values,2))


def reflection(v):
    mean=v.mean(dim=2,keepdim=True)
    anomaly=v-mean
    reflected=anomaly.flip(-1)
    before=anomaly.transpose(1,2).flatten(2).double()
    after=reflected.transpose(1,2).flatten(2).double()
    torch.testing.assert_close(before@before.transpose(1,2), after@after.transpose(1,2), rtol=1e-7,atol=1e-8)
    altered=mean+reflected
    torch.testing.assert_close(v.mean(2),altered.mean(2),rtol=0,atol=1e-6)
    return altered


def condition(queries, keys, values, arm):
    if arm=="power":
        values=values.square()
    elif arm=="mismatched":
        values=reflection(values)
    elif arm=="no_response":
        values=torch.zeros_like(values)
    return queries,keys,values


class AttendedResidual(nn.Module):
    def __init__(self):
        super().__init__()
        width=12
        self.initial=nn.Conv3d(18,width,3,padding=1)
        self.query=nn.Conv3d(width,8,1)
        self.key=nn.Conv3d(10,8,1)
        self.value=nn.Conv3d(4,width,1)
        self.fuse=nn.Conv3d(width*2,width,3,padding=1)
        self.output=nn.Conv3d(width,2,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, queries, keys, response):
        q=F.silu(self.initial(queries))
        align=torch.einsum("ncthw,ncshw->ntshw", self.query(q), self.key(keys))*(8**-.5)
        align=align.softmax(dim=2)
        state=torch.einsum("ntshw,ncshw->ncthw", align, self.value(response))
        update=self.output(q+F.silu(self.fuse(torch.cat((q,state),1))))
        b,c,t,h,w=update.shape
        up=F.interpolate(update.transpose(1,2).reshape(b*t,c,h,w),(32,64),mode="bilinear",align_corners=False)
        return up.reshape(b,t,c,32,64).transpose(1,2)*SCALE, state


def issue_features(batch, helper, bank=None):
    x,h,b,p,base=(getattr(batch,k).contiguous() for k in ("observed","upstream","native","strict","anchor"))
    query=feature_views(x,base,p,b,torch.tensor([r["rate"] for r in batch.rows],device=x.device))
    if bank is None:
        bank=support_fields(x,helper)
    return query,bank


def checkpoint(seed,fold,arm):
    return RUNS / f"{seed}_{fold}_{arm}"


def train(data, base, y, order, folder, seed):
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"receipt.json").exists():
        old=read_json(folder/"receipt.json")
        assert old["lock"] == sha_file(LOCK)
        assert order==read_json(folder/"order.json")
        return
    write(folder/"order.json",order)
    torch.manual_seed(seed)
    model=AttendedResidual().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
    logs=[]
    products={}
    for j, ids in enumerate(order,1):
        d,state=model(*(u[ids] for u in data))
        field=((base[ids]+d-y[ids])/SCALE).square()
        loss=field.mean()
        if j==1:
            assert d.abs().max()==0
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),1).item()
        q_grad=model.query.weight.grad.norm().item()
        optimizer.step()
        if j in (1,2) or j%20==0:
            logs.append((j,loss.item(),field[:,:,:5].mean().item(),field[:,:,15:].mean().item(),
                         d.square().mean().item(),state.var().item(),norm,q_grad))
        if j in STEPS:
            weight=folder/f"step{j}.pt"
            torch.save(model.state_dict(),weight)
            products[weight.name]=sha_file(weight)
    assert np.isfinite(logs).all() and logs[1][6]>0
    with (folder/"train.csv").open("w") as stream:
        table=csv.writer(stream)
        table.writerow(("step","scaled_mse","scaled_first5","scaled_last5","correction_m_s2","state_variance",
                        "gradient_norm","query_gradient_norm"))
        table.writerows(logs)
    products["train.csv"]=sha_file(folder/"train.csv")
    write(folder/"receipt.json",dict(lock=sha_file(LOCK),products=products,updates=STEPS[-1],
                                    order=sha_file(folder/"order.json"),params=sum(v.numel() for v in model.parameters())))


@torch.no_grad()
def pred(data, base, folder, step):
    proof=read_json(folder/"receipt.json")
    path=folder/f"step{step}.pt"
    assert proof["lock"]==sha_file(LOCK) and proof["products"][path.name]==sha_file(path)
    model=AttendedResidual().cuda().eval()
    model.load_state_dict(torch.load(path,map_location="cuda",weights_only=True))
    return (base+model(*data)[0]).cpu()


def rows(batch, preds, seed, step):
    result=[]
    for arm,p in preds.items():
        lead=measurements(batch.rows,arm,seed,p,batch.target.cpu(),batch.mask.cpu())
        for j,row in enumerate(lead):
            row.update(rate=batch.rows[j//20]["rate"],checkpoint=step)
        result.extend(lead)
    return result


def summary(raw):
    output=[]
    for stage,parts in ((0,raw),*raw.groupby("rate")):
        for step,last in parts.groupby("checkpoint"):
            for seed,frame in ((0,last),*last.groupby("seed")):
                for m in METRICS:
                    z=frame.groupby(["group","file","arm"])[m].mean().unstack()
                    assert len(z)==16
                    for a,b in COMPARE:
                        pair=z[[a,b]]
                        output.append(dict(rate=stage,checkpoint=step,seed=seed,metric=m,arm=a,
                                           reference=b,files_won=int(pair[a].lt(pair[b]).sum()),**boot(pair,gain)))
    return pd.DataFrame(output)


def config(helper):
    base=inspect.getfile(type(helper))
    support_root=Path(base).resolve().parent.parent
    item=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),
              source=source_provenance(),source_loader=sha_file(ROOT/"load_signal.py"),
              support=sha_file(base),helper_history=sha_file(support_root/"history_state"/"history.pt"),
              helper_tree=sha_file(helper.ff.tree_path),arms=list(ARMS),cuts=list(CUTS),updates=list(STEPS),
              also_fix_anchor_seed=42,new_denoises=0)
    if LOCK.exists():
        assert item==read_json(LOCK)
    else:
        write(LOCK,item)


def operate(seeds):
    configure()
    blob,y,frozen=binding()
    helper=Support()
    config(helper)
    # Split pre-issued fields by original Reynolds group before evaluating a held fold.
    panels={}
    for fold in range(len(FOLDS)):
        fit=measured_fold(blob,y,frozen,fold,42,True,"fit")
        held=measured_fold(blob,y,frozen,fold,42,True,"held")
        assert {r["file"] for r in fit.rows}.isdisjoint({r["file"] for r in held.rows})
        panels[fold]=(fit,held,issue_features(fit,helper),issue_features(held,helper))
    lead=[]
    for seed in seeds:
        for fold,(fit,held,(fq,(fk,fv)),(hq,(hk,hv))) in panels.items():
            order=schedule(list(range(len(fit.rows))),seed)
            for arm in ARMS:
                key="zero_native" if arm=="zero_native" else "raw"
                folder=checkpoint(seed,fold,arm)
                train(condition(fq[key],fk,fv,arm),fit.anchor,fit.target,order,folder,seed)
                print(seed,fold,arm,"fitted",flush=True)
            for step in STEPS:
                result={}
                for arm in ARMS:
                    key="zero_native" if arm=="zero_native" else "raw"
                    result[arm]=pred(condition(hq[key],hk,hv,arm),held.anchor,checkpoint(seed,fold,arm),step)
                result.update({k:v.cpu() for k,v in held.competitors.items() if k in REFS})
                result.update(frozen_history=held.anchor.cpu(),native=held.native.cpu())
                lead.extend(rows(held,result,seed,step))
    frame=pd.DataFrame(lead)
    keys=["file","origin","rate","seed","arm","checkpoint"]
    assert not frame.duplicated(keys+["lead"]).any() and frame.groupby(keys).lead.nunique().eq(20).all()
    frame=frame.assign(first=frame.mse.where(frame.lead.eq(1)),early5=frame.mse.where(frame.lead.le(5)),
                       late5=frame.mse.where(frame.lead.ge(16)))
    out=ROOT/("attention_pilot" if len(seeds)==1 else "attention_scores")
    out.mkdir(exist_ok=True)
    frame.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    outcome=summary(frame)
    outcome.to_csv(out/"paired.csv",index=False)
    write(out/"receipt.json",dict(lock=sha_file(LOCK),seeds=seeds,rows=len(frame),new_denoises=0,
          products={v.name:sha_file(v) for v in out.glob("*.csv*")}))
    print(outcome.query('rate==0 and checkpoint==320 and seed==0 and metric=="mse"')
          [["arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,action="append")
    operate(sorted(set(parser.parse_args().seed or [42])))
