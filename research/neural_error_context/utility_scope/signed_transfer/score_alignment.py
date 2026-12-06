"""Score issued velocities and fixed forecasts on the exact common source windows."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from direction_data import HERE,CAD,REFS,device,load,physical,prepare,subsets,file_hash
from fit_cadence import VALID,IDS,REGIMES
from score_differential import trace
from signed_net import ARMS,BASE_ARMS,Innovation
from alignment_inputs import model_inputs
from reflection_alignment import ReflectionInnovation

METRICS=["mse","dynamic","mean_field","lag1","lag4","fluctuation","fluct_corr","energy","dot"]

def models(out,seeds,budget,arms):
    collection={}
    hashes={}
    for a in arms:
        for seed in seeds:
            p=out/f"{a}_{seed}_{budget}.pt"
            st=torch.load(p,map_location="cpu")
            assert (st["training_role"],st["seed"],st["budget"])==(a,seed,budget)
            cls=ReflectionInnovation if st.get("issue_operator")=="reflection" else Innovation
            net=cls(st["width"],a).cuda().eval()
            net.load_state_dict(st["weight"])
            collection[a,seed]=net
            hashes[p.name]=file_hash(p)
    return collection,hashes

def matched_leads(t):
    paired=t.role.eq("sim_validation")
    return paired&((t.rate.eq(1)&t.lead.mod(2).eq(0))|(t.rate.eq(2)&t.lead.le(10)))

def summaries(raw,out,budget):
    keys=REGIMES+["seed","arm","file"]
    g=raw.groupby(keys)[METRICS].mean()
    same=raw[matched_leads(raw)]
    g["common"]=same.groupby(keys).mse.mean()
    for name,mask in (("first",raw.lead==1),("early5",raw.lead<=5),("late5",raw.lead>=16)):
        g[name]=raw[mask].groupby(keys).mse.mean()
    g.to_csv(out/"files.csv.gz")
    g.groupby(level=REGIMES+["arm","seed"]).mean().to_csv(out/"domains.csv")
    curves=raw.groupby(keys+["lead"]).mse.mean().groupby(level=REGIMES+["arm","seed","lead"]).mean()
    assert (curves.groupby(level=list(range(5))).size()==20).all()
    curves.to_csv(out/"curves.csv")

@torch.inference_mode()
def run(out,seeds,budget,arms):
    device()
    torch.backends.cudnn.allow_tf32=True
    nets,hashes=models(out,seeds,budget,arms)
    all_rows=[]
    for role in VALID:
        z=load(role)
        d=prepare(role)
        ix=subsets(d,role)
        assert [d["meta"][j] for j in ix]==z["meta"]
        for i in range(0,len(ix),16):
            sl=slice(i,i+16)
            rows=z["meta"][sl]
            data={k:z[k][sl].cuda() for k in ("h","y","mag","odd","u","unit")}
            h=physical(data["h"])
            y=physical(data["y"])
            assert torch.equal(y,d["y"][ix[sl]].cuda())
            ref=d["refs"][ix[sl]].cuda()
            zero=torch.zeros_like(h)
            for seed in seeds:
                head=[dict(r,seed=seed) for r in rows]
                for j,a in enumerate(REFS):
                    p=ref[:,j]
                    keep=p.isfinite().flatten(1).all(1)
                    if not keep.any():
                        continue
                    if not keep.all():
                        selected=[t for t,v in zip(head,keep) if bool(v)]
                        all_rows.extend(trace(selected,a,p[keep],y[keep],h[keep],zero[keep],zero[keep]))
                    else:
                        all_rows.extend(trace(head,a,p,y,h,zero,zero))
                for a in arms:
                    delta=physical(nets[a,seed](*model_inputs(data,slice(None),a)))
                    all_rows.extend(trace(head,a,h+delta,y,h,zero,delta))
        print(role,len(ix),flush=True)
    raw=pd.DataFrame(all_rows)
    for a in arms:
        for seed in seeds:
            given=pd.read_csv(out/f"{a}_{seed}_{budget}_windows.csv.gz").set_index(IDS).mse
            score=raw[(raw.arm==a)&(raw.seed==seed)].groupby(IDS).mse.mean()
            x=pd.concat((given.rename("given"),score.rename("score")),axis=1)
            same=len(x)==len(given)==len(score)
            absolute=(x.given-x.score).abs()
            relative=absolute/x.given
            numeric=np.allclose(x.given,x.score,atol=2.e-8,rtol=2e-5)
            if not (same and numeric):
                print(a,seed,len(x),len(given),len(score),absolute.max(),relative.max(),
                      x.iloc[relative.fillna(-1).to_numpy().argmax()].to_dict(),flush=True)
            assert same and numeric,(a,seed)
    parent=pd.read_csv(CAD/"budget_1800/physical_leads.csv.gz",low_memory=False)
    parent=parent[parent.arm.isin(["erm","history"])]
    baseline_seed=42
    for seed in seeds:
        extra=parent[parent.seed.eq(baseline_seed)].assign(seed=seed)
        extra=extra.assign(arm=extra.arm.map({"erm":"old_full","history":"old_history"}))
        mark=raw[(raw.seed==seed)&raw.arm.eq("fixed_H")][IDS+["lead","mse"]]
        h=parent[parent.seed.eq(baseline_seed)&parent.arm.eq("history")][IDS+["lead"]]
        assert len(h.merge(mark,on=IDS+["lead"],validate="one_to_one"))==len(h)==len(mark)
        raw=pd.concat((raw,extra),ignore_index=True)
    assert not raw.duplicated(IDS+["seed","arm","lead"]).any()
    raw.to_csv(out/"physical_leads.csv.gz",index=False)
    summaries(raw,out,budget)
    (out/"score_receipt.json").write_text(json.dumps(dict(weights=hashes,steps=budget,seeds=seeds,
        imported_diagnostics={str(f.relative_to(CAD)):file_hash(f) for f in
         (CAD/"budget_1800/physical_leads.csv.gz",CAD/"budget_1800/receipt.json")},
        model_selection="source validation only",all_native_issues_reused=True),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=BASE_ARMS)
    p.add_argument("--seeds",nargs="+",type=int,default=[42])
    p.add_argument("--steps",type=int,default=900)
    p.add_argument("--out",type=Path,default=HERE/"neural")
    a=p.parse_args()
    run(a.out,a.seeds,a.steps,a.arms)
