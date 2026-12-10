"""Score physical risk, condition switches and same-time predictions without selecting examples."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cadence_data import HERE,AMP,REFS,prepare,device,file_hash
from fit_cadence import VALID,ARMS,IDS,REGIMES,batching
from stage_model import StageField
from score_differential import trace

METRICS=("mse","dynamic","mean_field","lag1","lag4","fluctuation","target_fluctuation","fluct_corr",
         "energy","dot","curl_mse","div_mse")
PAIR_KEY=["domain","file","boundary"]


def load_weights(arms,seeds,steps):
    result={}
    manifest={}
    for seed in seeds:
        for arm in arms:
            path=HERE/f"{arm}_{seed}_{steps}.pt"
            saved=torch.load(path,map_location="cpu")
            assert (saved["arm"],saved["seed"],saved["budget"])==(arm,seed,steps)
            p=StageField("history" if arm=="history" else "final").cuda().eval().requires_grad_(False)
            p.load_state_dict(saved["weights"])
            result[arm,seed]=p
            manifest[path.name]=file_hash(path)
    return result,manifest


def select(role,pack,omissions):
    keep=[]
    for i,a in enumerate(pack["meta"]):
        if (role,a["domain"]+"/"+a["file"]) not in omissions:
            keep.append(i)
    return np.asarray(keep,dtype=np.int64)


def shared_snapshot_rows(keys,arm,seed,p,y):
    if not keys or keys[0]["role"]!="sim_validation":
        return []
    slow=p[1::2,:,:10]
    fast=p[::2,:,1::2]
    y1,y2=y[::2,:,1::2],y[1::2,:,:10]
    assert torch.equal(y1,y2)
    facts=[dict(a,arm=arm,seed=seed,paired_rate=b["rate"],paired_agreement=True)
           for a,b in zip(keys[::2],keys[1::2])]
    assert all(a["rate"]==1 and a["paired_rate"]==2 for a in facts)
    diff=(fast-slow).square().mean((1,2,3,4)).tolist()
    error1=(fast-y1).square().mean((1,2,3,4)).tolist()
    error2=(slow-y1).square().mean((1,2,3,4)).tolist()
    return [dict(a,shared_disagreement=d,shared_rate1_mse=e,shared_rate2_mse=f) for a,d,e,f in zip(facts,diff,error1,error2)]


def summarize(raw,destination):
    keys=REGIMES+["seed","arm","file"]
    f=raw.groupby(keys)[list(METRICS)].mean()
    for name,mask in (("first",raw.lead==1),("early5",raw.lead<=5),("late5",raw.lead>=16)):
        f[name]=raw[mask].groupby(keys).mse.mean()
    f.to_csv(destination/"files.csv.gz")
    f.groupby(level=REGIMES+["arm","seed"]).mean().to_csv(destination/"domains.csv")
    raw.groupby(keys+["lead"]).mse.mean().groupby(level=REGIMES+["arm","seed","lead"]).mean().to_csv(destination/"curves.csv")
    stat=[]
    if "paired" not in raw.arm.unique():
        return
    for group,part in f.reset_index().groupby(REGIMES):
        for m in f:
            view=part.groupby(["file","arm"])[m].mean().unstack()
            by_seed=part.groupby(["seed","arm"])[m].mean().unstack()
            for other in view:
                if other=="paired":
                    continue
                t=view[["paired",other]].dropna()
                if not len(t) or t[other].mean()<=0:
                    continue
                a,b=t.paired.to_numpy(),t[other].to_numpy()
                i=np.random.default_rng(154).integers(len(a),size=(4000,len(a)))
                lo,hi=np.quantile(100*(1-a[i].mean(1)/b[i].mean(1)),[.025,.975])
                se=100*(1-by_seed.paired/by_seed[other])
                stat.append(dict(zip(REGIMES,group),metric=m,reference=other,files=len(t),estimate=100*(1-a.mean()/b.mean()),
                                 low=lo,high=hi,seed_min=se.min(),seed_max=se.max()))
    pd.DataFrame(stat).to_csv(destination/"paired_bootstrap.csv",index=False)


def risk_breakdown(raw,output):
    ids=PAIR_KEY+["seed","rate","arm"]
    frame=raw[raw.role.eq("sim_validation")]
    m=frame.groupby(ids).mse.mean().unstack("arm").reset_index()
    fixed=pd.read_csv(HERE/"validation_scope.csv.gz")
    scales=fixed.groupby(["domain","rate"]).fit_normalizer.first()
    m["scale"]=[scales.loc[a,b] for a,b in zip(m.domain,m.rate)]
    m["native_useful"]=m.prior_final<m.fixed_H
    m["native_only_useful"]=m.native<m.fixed_H
    m["native_ridge_useful"]=m.ordinary_ridge<m.fixed_H
    m.to_csv(output/"window_risks.csv.gz",index=False)
    names=[a for a in m if a in set(REFS)|set(ARMS)]
    # Reward improvement and record any excess relative to the same actual point history.
    records=[]
    for (d,s,file,b),part in m.groupby(["domain","seed","file","boundary"]):
        t=part.sort_values("rate")
        assert t.rate.tolist()==[1,2]
        sign=t.native_useful.to_numpy()
        for a in names:
            v=t[a].to_numpy()
            h=t.fixed_H.to_numpy()
            relative=(v-h)/t.scale.to_numpy()
            records.append(dict(domain=d,seed=s,file=file,boundary=b,arm=a,
                                worse_normalized_excess=max(0.,float(relative.max())),
                                mean_harm=float(np.maximum(relative,0).mean()),
                                any_harm=bool((relative>0).any()),native_sign_flip=bool(sign[0]!=sign[1]),
                                native_useful_windows=int(sign.sum()),useful_gain_sum=float(-relative[sign].sum()),
                                harmful_gain_sum=float(-relative[~sign].sum()),
                                physical1=v[0],physical2=v[1],history1=h[0],history2=h[1]))
    d=pd.DataFrame(records)
    d.to_csv(output/"pair_outcomes.csv.gz",index=False)
    metrics=["worse_normalized_excess","mean_harm","any_harm","native_sign_flip","native_useful_windows",
             "useful_gain_sum","harmful_gain_sum","physical1","physical2","history1","history2"]
    f=d.groupby(["domain","seed","arm","file"])[metrics].mean()
    f.to_csv(output/"pair_files.csv")
    f.groupby(level=[0,1,2]).mean().to_csv(output/"pair_domains.csv")
    trials=[]
    if "paired" not in d.arm.unique():
        return
    for geo,rows in f.reset_index().groupby("domain"):
        for k in ("worse_normalized_excess","mean_harm","useful_gain_sum","harmful_gain_sum"):
            j=rows.groupby(["file","arm"])[k].mean().unstack()
            for a in ("erm","window","shuffled","agreement","history","prior_final","ordinary_ridge","ordinary_logit"):
                if a not in j:
                    continue
                v=(j.paired-j[a]).dropna().to_numpy()
                ix=np.random.default_rng(411).integers(len(v),size=(4000,len(v)))
                lo,hi=np.quantile(v[ix].mean(1),[.025,.975])
                trials.append(dict(domain=geo,metric=k,reference=a,n_files=len(v),paired_minus_reference=v.mean(),low=lo,high=hi))
    pd.DataFrame(trials).to_csv(output/"paired_excess_bootstrap.csv",index=False)


@torch.inference_mode()
def run(arms,seeds,steps,output):
    device()
    output.mkdir(exist_ok=True,parents=True)
    models,weights=load_weights(arms,seeds,steps)
    lineage=json.loads((HERE/"pair_lineage.json").read_text())
    omissions={(x["role"],x["file"]) for x in lineage["files"] if not x["included"]}
    collected=[];shared=[]
    for role in VALID:
        data=prepare(role)
        all_ix=select(role,data,omissions)
        for ch in range(0,len(all_ix),12):
            idx=all_ix[ch:ch+12]
            keys=[data["meta"][j] for j in idx]
            if role=="sim_validation":
                assert len(keys)%2==0 and all(a["file"]==b["file"] and a["boundary"]==b["boundary"] and
                          (a["rate"],b["rate"])==(1,2) for a,b in zip(keys[::2],keys[1::2]))
            h=data["center"][idx].cuda()
            x=data["x"][idx].cuda()
            y=data["y"][idx].cuda()
            zero=torch.zeros_like(h)
            bench=data["refs"][idx].cuda()
            for seed in seeds:
                rows=[dict(r,seed=seed) for r in keys]
                for j,a in enumerate(REFS):
                    p=bench[:,j]
                    if role!="sim_validation" and a=="linear":
                        valid=p.flatten(1).isfinite().all(1)
                        if valid.any():
                            subset=[r for r,k in zip(rows,valid.tolist()) if k]
                            collected.extend(trace(subset,a,p[valid],y[valid],h[valid],zero[valid],zero[valid]))
                        continue
                    assert torch.isfinite(p).all(),(role,a)
                    collected.extend(trace(rows,a,p,y,h,zero,zero))
                    shared.extend(shared_snapshot_rows(keys,a,seed,p,y))
            for (arm,seed),net in models.items():
                args,target=batching(data,idx,arm)
                assert torch.equal(target,y)
                with torch.autocast(device_type="cuda",dtype=AMP):
                    p,low,detail,_,_=net(*args,details=True)
                rows=[dict(r,seed=seed) for r in keys]
                collected.extend(trace(rows,arm,p,y,h,low,detail))
                shared.extend(shared_snapshot_rows(keys,arm,seed,p,y))
        print(role,len(all_ix),flush=True)
    raw=pd.DataFrame(collected)
    assert not raw.duplicated(IDS+["seed","arm","lead"]).any()
    means=raw.groupby(IDS+["seed","arm"],as_index=False).mse.mean()
    means["member"]=means.member.fillna(0)
    for a,s in models:
        prior=pd.read_csv(HERE/f"{a}_{s}_{steps}_windows.csv.gz")
        vv=means[(means.arm==a)&(means.seed==s)].merge(prior,on=IDS,validate="one_to_one")
        assert len(vv)==len(prior) and np.allclose(vv.mse_x,vv.mse_y,atol=1e-7,rtol=5e-5),(a,s,len(vv),len(prior))
    raw.to_csv(output/"physical_leads.csv.gz",index=False)
    pd.DataFrame(shared).to_csv(output/"shared_snapshots.csv.gz",index=False)
    summarize(raw,output)
    risk_breakdown(raw,output)
    (output/"receipt.json").write_text(json.dumps(dict(weights=weights,data_lineage=file_hash(HERE/"pair_lineage.json"),
       source={r:file_hash(HERE/f"{r}_identity.json") for r in VALID},scope="registered source fit/validation only",
       code=file_hash(Path(__file__))),indent=2)+"\n")


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    a.add_argument("--seed",nargs="+",type=int,default=[42])
    a.add_argument("--steps",type=int,default=900)
    a.add_argument("--output",type=Path,default=HERE)
    p=a.parse_args()
    run(p.arms,p.seed,p.steps,p.output.resolve())
