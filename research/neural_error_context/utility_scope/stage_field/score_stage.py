"""Score matched physical windows, including the common fixed center and old controls."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from stage_data import HERE,DIFF,VALID,prepare,device,file_hash,AMP
from stage_model import StageField,ARMS,batch
from fit_operating import KEYS,STRATUM
from score_differential import trace

METRICS=("mse","dynamic","mean_field","lag1","lag4","fluctuation","fluct_corr","curl_mse","div_mse")
FIXED=("native","simple_refit","strong_direct","plain_no_update","logit","fforma6","empirical","last","mean",
       "linear","ridge","direction_signed","spatial_signed_42","phase_time")


def descendants(arms,seeds,steps,root=HERE):
    models={}
    for s in seeds:
        for a in arms:
            p=torch.load(root/f"{a}_{s}_{steps}.pt",map_location="cpu")
            assert (p["arm"],p["seed"],p["budget"])==(a,s,steps)
            net=StageField(a).cuda().eval().requires_grad_(False)
            net.load_state_dict(p["weight"])
            models[a,s]=net
    return models


def benchmarks(raw,output):
    required=raw[KEYS+["lead"]].drop_duplicates()
    candidate_paths={
        "static":(DIFF/"repeated/physical_leads.csv.gz",{name:"persistence" if name=="last" else name for name in FIXED}),
        "latest":(DIFF/"budget1800/physical_leads.csv.gz",{"potential":"diff_field_1800","direct":"vector_field_1800",
                                                          "history":"historical_1800_reference"}),
        "anchor":(DIFF/"anchor/physical_leads.csv.gz",{"history_anchor":"pure_center_native_900","no_error":"no_error_diff_900"}),
    }
    branches=[]
    info={}
    for name,(path,selector) in candidate_paths.items():
        old=pd.read_csv(path,low_memory=False)
        old=old[(old.seed==42)&old.arm.isin(selector)]
        old=old.drop(columns=["seed"]).assign(arm=lambda f:f.arm.replace(selector))
        for arm,t in old.groupby("arm"):
            common=required.merge(t,on=KEYS+["lead"],validate="one_to_one")
            if arm!="linear":
                assert len(common)==len(required),(name,arm,len(common))
            branches.append(common)
        info[name]={"path":str(path.relative_to(HERE.parent)),"sha":file_hash(path),
                    "arms":list(old.arm.unique())}
    (output/"comparison_identity.json").write_text(json.dumps(info,indent=2)+"\n")
    return pd.concat(branches,ignore_index=True)


def summarize(raw,output):
    group=STRATUM+["file","arm","seed"]
    by=raw.groupby(group)[list(METRICS)].mean()
    for k,choice in (("first",raw.lead==1),("early5",raw.lead<=5),("late5",raw.lead>=16)):
        by[k]=raw[choice].groupby(group).mse.mean()
    by.to_csv(output/"files.csv.gz")
    by.groupby(level=STRATUM+["arm","seed"]).mean().to_csv(output/"domains.csv")
    raw.groupby(group+["lead"]).mse.mean().groupby(level=STRATUM+["arm","seed","lead"]).mean().to_csv(output/"curves.csv")

    results=[]
    for tup,data in by.reset_index().groupby(STRATUM):
        for metric in by.columns:
            table=data.groupby(["file","arm"])[metric].mean().unstack()
            per_seed=data.groupby(["seed","arm"])[metric].mean().unstack()
            for arm in table:
                if arm=="stage":
                    continue
                paired=table[["stage",arm]].dropna()
                if not len(paired) or paired[arm].mean()<=0:
                    continue
                a,b=paired.stage.to_numpy(),paired[arm].to_numpy()
                index=np.random.default_rng(245).integers(0,len(a),(4000,len(a)))
                effect=100*(1-a.mean()/b.mean())
                low,high=np.quantile(100*(1-a[index].mean(1)/b[index].mean(1)),[.025,.975])
                results.append(dict(zip(STRATUM,tup),metric=metric,benchmark=arm,files=len(a),model=a.mean(),
                                    comparator=b.mean(),gain=effect,low=low,high=high,
                                    min_seed=(100*(1-per_seed.stage/per_seed[arm])).min(),
                                    max_seed=(100*(1-per_seed.stage/per_seed[arm])).max()))
    pd.DataFrame(results).to_csv(output/"paired.csv",index=False)


@torch.inference_mode()
def run(arms,seeds,steps,output,loader=prepare,root=HERE,base_name="fixed_H"):
    output.mkdir(exist_ok=True,parents=True)
    device()
    models=descendants(arms,seeds,steps,root)
    all_rows=[]
    weights=[]
    for role in VALID:
        historical,maps=loader(role)
        data={**historical,**maps}
        for start in range(0,len(maps["meta"]),12):
            sel=slice(start,start+12)
            keys=[dict(r,role=role,member=r.get("member",0)) for r in maps["meta"][sel]]
            y=data["y"][sel].cuda()
            center=data["center"][sel].cuda()
            unmatched=data["ridge"][sel].cuda()
            zero=torch.zeros_like(center)
            for seed in seeds:
                tag=[dict(r,seed=seed) for r in keys]
                all_rows.extend(trace(tag,base_name,center,y,center,zero,zero))
                all_rows.extend(trace(tag,"ridge_replay",unmatched,y,unmatched,zero,zero))
            for (arm,seed),model in models.items():
                f,y=batch(data,sel,arm)
                with torch.autocast(device_type="cuda",dtype=AMP):
                    p,low,local,hidden,attn=model(*f,details=True)
                tag=[dict(r,seed=seed) for r in keys]
                all_rows.extend(trace(tag,arm,p,y,center,low,local))
                nums=attn.tolist()
                weights.append(dict(role=role,arm=arm,seed=seed,start=start,count=len(keys),slot_0=nums[0],slot_1=nums[1],slot_2=nums[2]))
        print(role,len(maps["meta"]),flush=True)
    raw=pd.DataFrame(all_rows)
    m=raw.groupby(KEYS+["seed","arm"],as_index=False).mse.mean()
    for arm,s in models:
        expected=pd.read_csv(root/f"{arm}_{s}_{steps}_windows.csv.gz")
        got=m[(m.arm==arm)&(m.seed==s)].merge(expected,on=KEYS,validate="one_to_one")
        assert len(expected)==len(got) and np.allclose(got.mse_x,got.mse_y,rtol=6e-5,atol=8e-8),(arm,s)
    other=benchmarks(raw,output)
    fused=pd.concat([raw,*[other.assign(seed=s) for s in seeds]],ignore_index=True)
    assert not fused.duplicated(KEYS+["seed","arm","lead"]).any()
    fused.to_csv(output/"physical_leads.csv.gz",index=False)
    pd.DataFrame(weights).to_csv(output/"adapter_weights.csv",index=False)
    summarize(fused,output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--seed",type=int,nargs="+",default=[42])
    p.add_argument("--steps",type=int,default=900)
    p.add_argument("--output",type=Path,default=HERE)
    p.add_argument("--additive",action="store_true")
    a=p.parse_args()
    if a.additive:
        from stage_addition import overlay,OUT,ARMS as tested
        run(tested,a.seed,a.steps,OUT,loader=overlay,root=OUT,base_name="fixed_F")
    else:
        run(a.arms,a.seed,a.steps,a.output.resolve())
