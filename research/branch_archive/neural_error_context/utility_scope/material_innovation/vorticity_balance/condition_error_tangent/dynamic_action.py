"""Diagnose learnable use of condition-response directions at their oracle resolution."""
import csv

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from acquire import save
from acquire_poitiers import sha_file,write
from block_utility import LocalCoefficient, untiles
from condition_geometry import history_bank
from condition_issue import RECEIPT,ROOT,load_tangents
from condition_readout import ARMS, change, load_panels
from episode_data import Support
from load_signal import source_provenance
from native_opportunity import center,direction_space,extract,tiles
from observed_attention import rows as measure_rows
from ridge_data import FOLDS, SCALE, fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from scale_screen import binding
from score_external import GZIP,METRICS
from train_prefix import configure
from train_ridge import schedule

OUT=ROOT/"dynamic_action"
STEPS=240
SEED=42
PAIRS=tuple(("aligned",k) for k in ("mistimed","motion","point_change","zero_native","frozen_history",
                                   "source_scalar","ordinary_ridge","simple_refit"))


def directions(batch,extra):
    basis=history_bank(batch,center)
    h,p=(tiles(center(q-batch.anchor).double()) for q in (batch.upstream,batch.strict))
    independent=direction_space(h,p)
    fields=dict(extra,point_change=change(batch.observed,batch.native))
    all_dirs={key:extract(tiles(center(v).double()),basis) for key,v in fields.items()}
    all_dirs["zero_native"]=extract(tiles(center(change(batch.observed,batch.strict)).double()),independent)
    rms={k:v.square().mean(-1,keepdim=True).sqrt() for k,v in all_dirs.items()}
    common=torch.stack([v>1e-6 for k,v in rms.items() if k!="zero_native"]).all(0)
    return {key: untiles(torch.where(common if key!="zero_native" else rms[key]>1e-6,
                                    v/rms[key].clamp_min(1e-6)*.05,torch.zeros_like(v))).float()
            for key,v in all_dirs.items()}


def descriptors(prepared,d):
    queries,keys,support=prepared
    n=len(d)
    q=F.avg_pool3d(queries,(4,4,4))
    def short(z):
        return F.avg_pool3d(z,(1,4,4)).reshape(n,-1,4,8).unsqueeze(2).expand(-1,-1,5,-1,-1)
    norm=F.avg_pool3d(d.square()/SCALE**2,(4,8,8)).sqrt()
    sign=F.avg_pool3d(d/SCALE,(4,8,8))
    return torch.cat((q,short(keys),short(support),norm,sign),1).contiguous()


def update(d,coeff):
    value=coeff.repeat_interleave(4,2).repeat_interleave(8,3).repeat_interleave(8,4)
    return center(d*value)


def source_scalar(batch,field):
    e=batch.target-batch.anchor
    d=center(field)
    files=[r["file"] for r in batch.rows]
    w=e.new_tensor([1/files.count(name) for name in files])
    dot=(e*d).mean((1,2,3,4))
    power=d.square().mean((1,2,3,4))
    return float(((dot*w).sum()/(power*w).sum().clamp_min(1e-12)).clamp(-1,1))


def fit(x,d,base,y,order,where):
    where.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    model=LocalCoefficient(x.shape[1]).cuda()
    p=where/"model.pt"
    note=where/"receipt.json"
    if note.exists():
        proof=read_json(note)
        assert proof["definition"]==sha_file(OUT/"definition.json") and proof["weights"]==sha_file(p)
        assert read_json(where/"order.json")==order[:STEPS]
        model.load_state_dict(torch.load(p,map_location="cuda",weights_only=True))
        return model.eval()
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=5e-4)
    logs=[]
    for j,idx in enumerate(order[:STEPS],1):
        a=model(x[idx])
        q=update(d[idx],a)
        if j==1:
            assert q.abs().max()==0
        err=(base[idx]+q-y[idx])/SCALE
        loss=err.square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        g=torch.nn.utils.clip_grad_norm_(model.parameters(),1).item()
        optim.step()
        if j in (1,2) or j%20==0:
            logs.append((j,loss.item(),g,q.square().mean().item(),a.var().item()))
    assert np.isfinite(logs).all() and logs[0][2]>0
    save(model.state_dict(),p)
    with (where/"logs.csv").open("w") as f:
        w=csv.writer(f)
        w.writerow(("step","scaled_loss","grad","update_energy","coefficient_variance"))
        w.writerows(logs)
    write(where/"order.json",order[:STEPS])
    write(note,dict(definition=sha_file(OUT/"definition.json"),weights=sha_file(p),steps=STEPS,
                    logs=sha_file(where/"logs.csv"),order=sha_file(where/"order.json"),
                    params=sum(t.numel() for t in model.parameters())))
    return model.eval()


def summaries(frame):
    result=[]
    for rate,p in ((0,frame),*frame.groupby("rate")):
        for m in METRICS:
            d=p.groupby(["group","file","arm"])[m].mean().unstack()
            assert len(d)==16
            for a,b in PAIRS:
                t=d[[a,b]]
                result.append(dict(rate=rate,metric=m,arm=a,reference=b,**boot(t,gain)))
    return pd.DataFrame(result)


def main():
    configure()
    torch.set_num_threads(4)
    blob,y,frozen=binding()
    cache=load_tangents()
    assert blob["rows"]==cache["rows"]
    helper=Support()
    panel=load_panels(blob,y,frozen,helper,cache)
    OUT.mkdir(exist_ok=True)
    lock=OUT/"definition.json"
    proof=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"DYNAMIC_ACTION.md"),issue=sha_file(RECEIPT),
               source=source_provenance(),seed=SEED,steps=STEPS,new_denoises=0)
    if lock.exists():
        assert read_json(lock)==proof
    else:
        write(lock,proof)
    leads=[]
    fitted={}
    for f,((train,tq),(held,hq)) in enumerate(panel):
        i,j=fold_arrays(blob["rows"],FOLDS[f])
        train_extra={k:v[i].cuda() for k,v in cache["fields"].items()}
        held_extra={k:v[j].cuda() for k,v in cache["fields"].items()}
        d= directions(train,train_extra)
        witness=directions(held,held_extra)
        anchor=held.anchor
        coeff=source_scalar(train,d["aligned"])
        fitted[str(f)]=coeff
        known={n:v.cpu() for n,v in held.competitors.items()}
        known.update(frozen_history=anchor.cpu(),native=held.native.cpu(),source_scalar=(anchor+coeff*center(witness["aligned"])).cpu())
        order=schedule(list(range(len(i))),SEED)
        for arm in ARMS:
            where=OUT/f"fold{f}_{arm}"
            model=fit(descriptors(tq[arm],d[arm]),d[arm],train.anchor,train.target,order,where)
            with torch.no_grad():
                forecast=update(witness[arm],model(descriptors(hq[arm],witness[arm])))
                assert forecast.mean(2).abs().max().item()<1e-7
                known[arm]=(anchor+forecast).cpu()
        leads.extend(measure_rows(held,known,SEED,STEPS))
        print(f,"fit and issued",flush=True)
    raw=pd.DataFrame(leads)
    key=["file","origin","rate","arm"]
    assert not raw.duplicated([*key,"lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    raw=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                   late5=raw.mse.where(raw.lead.ge(16)))
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    table=summaries(raw)
    table.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(definition=sha_file(lock),coefficients=fitted,
         rows=len(raw),fits={p.parent.name:sha_file(p) for p in OUT.glob("*/receipt.json")},
         products={p.name:sha_file(p) for p in OUT.glob("*.csv*")}))
    print(table.query('rate==0 and (metric=="mse" or metric=="dynamic")')
          [["metric","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    main()
