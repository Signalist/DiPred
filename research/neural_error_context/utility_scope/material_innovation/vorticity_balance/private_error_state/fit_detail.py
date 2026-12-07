"""Test lawful aligned sub-grid initial-state direction against matched controls."""

import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from detail_state import MODES, DetailState, features, pack_detail
from fit_horizon_state import add_rows, fixed_forecast, open_cache, save_receipt, verify
from fit_measured_scope import STEPS, with_columns
from fit_private import ROOT
from fit_signed_state import inputs
from frame_reference import rate_id
from initial_inputs import KEYS, fields, fold, observed, sources
from local_context_operator import SCALE
from replicate_middle_direct import draws
from run_innovations import read_json
from score_external import GZIP

OUT = ROOT / "detail"


def prepare(part, bank, base, seed, salt):
    return features(part, observed(part, bank), seed, base, rate_id(part, base), salt)


def train(shard, data, base, labels, draws, seed, mode, lock, smoke):
    if not smoke and (shard / "receipt.json").exists():
        prev = verify(shard)
        assert prev["definition"] == lock and read_json(shard / "order.json") == draws
        return
    torch.manual_seed(seed)
    net = DetailState().cuda()
    ordinary = [p for k,p in net.named_parameters() if k!="coefficients"]
    opt = torch.optim.AdamW([dict(params=ordinary),dict(params=[net.coefficients],lr=.008)],
                            lr=.00065,weight_decay=.001)
    updates=[]
    for j, take in enumerate(draws,1):
        change,state,high=net(*(v[take] for v in data),mode)
        issued=base[take]+change
        if j==1:
            assert torch.equal(issued,base[take]) and state.var()>0
        err=((issued-labels[take])/SCALE).square()
        opt.zero_grad(set_to_none=True)
        err.mean().backward()
        grad=nn.utils.clip_grad_norm_(net.parameters(),.8)
        sg=net.state[0].weight.grad.norm()
        if j==2:
            assert sg>0 and net.fine[-1].weight.grad.norm()>0
        opt.step()
        stats=(err.mean(),err[:,:,0].mean(),err[:,:,:5].mean(),err[:,:,-5:].mean(),
               change.square().mean(),high.square().mean(),state.var(),grad,sg)
        updates.append([j,*torch.stack(stats).detach().cpu().tolist()])
        if not smoke and j in STEPS:
            torch.save(net.state_dict(),shard/f"step{j}.pt")
    assert np.isfinite(updates).all()
    if smoke:
        return
    pd.DataFrame(updates,columns=["step","mse","first","early5","late5","increment_energy","fine_energy",
                                  "state_variance","gradient","state_gradient"]).to_csv(shard/"train.csv",index=False)
    write(shard/"order.json",draws)
    save_receipt(shard,"receipt.json",mode=mode,definition=lock,updates=len(draws),
                 parameters=sum(v.numel() for v in net.parameters()))


def load(shard,step):
    p=shard/f"step{step}.pt"
    assert sha_file(p)==read_json(shard/"receipt.json")["products"][p.name]
    net=DetailState().cuda().eval()
    net.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
    return net


@torch.inference_mode()
def predict(model,cues,arm,erase=False):
    return torch.cat([model(*data,mode=arm,erase=erase)[0].cpu() for data in zip(*(t.split(8) for t in cues))])


def run(seed,smoke):
    panels,groups,middle,prov=sources()
    bank=fields((*panels.values(),middle))
    cache=open_cache()
    out=OUT/str(seed)
    lock=out/"definition.json"
    settings=dict(code=sha_file(__file__),model=sha_file(ROOT/"detail_state.py"),
                  own_protocol=sha_file(OUT/"PROTOCOL.md"),input_cache=sha_file(ROOT.parent/"measured_initial_state/nested_seed/receipt.json"),
                  archive=prov,arms=list(MODES),seed=seed,steps=list(STEPS))
    if not smoke:
        out.mkdir(exist_ok=True)
        if not lock.exists():
            write(lock,settings)
        assert read_json(lock)==settings
    rows,detail,meta=[],[],{}
    for f,held in enumerate(groups):
        a,b,source,panel,legal,ids,scope=fold(panels,held,middle,f)
        cached=cache["folds"][f]
        assert cached["train_rows"]==source["rows"][KEYS].to_dict("records")
        assert cached["outer_rows"]==legal["rows"][KEYS].to_dict("records") and cached["scope"]==scope
        d,w,z,u=(cached[k].cuda() for k in ("primary_train","primary_outer","seed_train","seed_outer"))
        train_data=prepare(source,bank,d,z,58017+f)
        train_base=fixed_forecast(d,z)
        order=draws(a,b,f,seed)
        if smoke:
            real,wrong,move=(v.sinh()*SCALE for v in train_data[4:7])
            n,_,gh,gw=real.shape
            real,wrong,move=(v.reshape(n,2,16,gh,gw) for v in (real,wrong,move))
            assert torch.allclose(real.square().sum(2),wrong.square().sum(2),atol=1e-9)
            assert (real.square().sum((1,2))-move.square().sum((1,2))).abs().max()<1e-7
            for mode in MODES:
                train(out,train_data,train_base,source["y"],order[:5],seed,mode,None,smoke)
                print("physical detail and gradient smoke passed",mode,flush=True)
            return
        test=prepare(legal,bank,w,u,74027+f)
        base=fixed_forecast(w,u).cpu()
        target=inputs(panel,ids)
        for mode in MODES:
            name=f"{f}/{mode}"
            shard=out/name
            shard.mkdir(exist_ok=True,parents=True)
            train(shard,train_data,train_base,source["y"],order,seed,mode,sha_file(lock),smoke)
            meta[name]=sha_file(shard/"receipt.json")
            for step in STEPS:
                model=load(shard,step)
                change=predict(model,test,mode)
                point=base+change
                assert torch.equal(point[:,:,0],base[:,:,0])
                add_rows(rows,target,[(mode,step,point)],scope,seed,f)
                if mode=="detail_aligned" and step==STEPS[-1]:
                    reset=predict(model,test,mode,erase=True)
                    erased=base+reset
                    add_rows(rows,target,[("detail_erased",step,erased)],scope,seed,f)
                    d=point-erased
                    n,t=d.shape[0],d.shape[2]
                    flat=d.transpose(1,2).reshape(n*t,2,*d.shape[-2:])
                    detail_component=pack_detail(flat)
                    high_rms=detail_component.square().mean((1,2,3,4)).reshape(n,t).sqrt()
                    low=d.square().mean((1,3,4)).sqrt()
                    assert (low-high_rms).abs().max()<1e-7
                    detail.extend(dict(scope=scope,fold=f,**key,lead=j,spatial_change_rms=rms)
                                  for key,per_frame in zip(cached["outer_rows"],high_rms.tolist())
                                  for j,rms in enumerate(per_frame,1))
            print(seed,f,mode,"trained and evaluated",flush=True)
    raw=with_columns(pd.DataFrame(rows))
    k=["scope","file","boundary","rate","arm","checkpoint"]
    assert not raw.duplicated(k+["lead"]).any() and raw.groupby(k).lead.nunique().eq(20).all()
    raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(detail).to_csv(out/"detail_sensitivity.csv",index=False)
    save_receipt(out,"receipt.json",definition=sha_file(lock),fits=meta,updates=len(meta)*STEPS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    run(args.seed,args.smoke)
