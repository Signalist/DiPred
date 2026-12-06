"""Score complete dense 20-frame forecasts and fixed true-window references."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from differential_data import HERE,SCOPE,VALID,prepare,minibatch,device,file_hash
from differential_model import ARMS,kinematics
from field_variants import ALL_ARMS,ANCHOR_ARMS,field
from train_differential import AMP
from fit_operating import KEYS,STRATUM
from physical_metrics import rows as metric_rows

POINT = ("mse","dynamic","mean_field","lag1","lag4","fluctuation","fluct_corr","curl_mse","div_mse")
BENCHMARKS = ("native","simple_refit","strong_direct","plain_no_update","logit","fforma6","empirical",
              "last","mean","linear","constant_native","unsigned")
MODEL_PREFIX = {"time":"phase_time", "direct":"phase_direct","history":"phase_history"}


def trace(rows, arm, pred, y, center, low, local):
    out = metric_rows(rows,arm,pred,y,center)
    diff = pred-y
    d = kinematics(diff)
    _,_,leads,_,_=d.shape
    curls = d.square().mean((-2,-1)).transpose(1,2).reshape(-1,2).cpu().numpy()
    core = d[:,:,:,2:-2,2:-2].square().mean((-2,-1)).transpose(1,2).reshape(-1,2).cpu().numpy()
    parts = torch.stack([u.square().mean((1,2,3,4)) for u in (low,local)],1)
    energies = parts.repeat_interleave(leads,0).cpu().numpy()
    return [dict(r,curl_mse=dc[0],div_mse=dc[1],curl_interior=di[0],div_interior=di[1],
                 coarse_energy=en[0],local_energy=en[1]) for r,dc,di,en in zip(out,curls,core,energies)]


def nearest_refs(raw, output):
    marks = raw[raw.arm.eq("ridge")][KEYS+["lead"]]
    prior = SCOPE/"fixed_operating/physical_leads.csv.gz"
    old = pd.read_csv(prior,low_memory=False)
    compare = raw[raw.arm.eq("ridge")][KEYS+["lead","mse"]].merge(
        old[old.arm.eq("ridge")][KEYS+["lead","mse"]],on=KEYS+["lead"],validate="one_to_one")
    assert len(compare)==len(marks)
    group = compare.groupby(STRATUM+["file"])[["mse_x","mse_y"]].mean()
    drift = (group.mse_x/group.mse_y-1).abs().max()
    assert drift<7e-4
    rows = [old[old.arm.isin(BENCHMARKS)].assign(arm=lambda a:a.arm.replace({"unsigned":"prior_unsigned"}))]
    artifact = {str(prior.relative_to(SCOPE)):file_hash(prior)}
    registration=SCOPE/"spatial_evaluation"
    extra=("direction_signed","spatial_signed_42","spatial_absolute_42","spatial_none_42")
    for role in VALID:
        p=registration/f"{role}_base1200_leads.csv.gz"
        prior_scores=pd.read_csv(p,low_memory=False)
        if "member" not in prior_scores:
            prior_scores["member"]=0
        prior_scores["member"]=prior_scores.member.fillna(0).astype(int)
        active=marks[marks.role.eq(role)]
        for arm in extra:
            old_arm=prior_scores.loc[prior_scores.arm.eq(arm),KEYS+["lead","mse","dynamic","mean_field","lag1","lag4"]]
            reconciled=active.merge(old_arm,on=KEYS+["lead"],validate="one_to_one")
            assert len(active)==len(reconciled),(role,arm)
            rows.append(reconciled.assign(arm=arm))
        artifact[str(p.relative_to(SCOPE))]=file_hash(p)
    for tag,arm in MODEL_PREFIX.items():
        p=SCOPE/f"phase_repair/{tag}_42_900_leads.csv.gz"
        t=pd.read_csv(p,low_memory=False)
        t["member"]=t.member.fillna(0).astype(int)
        assert len(marks.merge(t,on=KEYS+["lead"],validate="one_to_one"))==len(marks)==len(t)
        rows.append(t[KEYS+["lead","mse"]].assign(arm=arm))
        artifact[str(p.relative_to(SCOPE))]=file_hash(p)
    (output/"reference_identity.json").write_text(json.dumps(dict(registered=artifact,old_ridge_max_file_fractional_delta=drift),indent=2)+"\n")
    return pd.concat(rows,ignore_index=True)


def summary(raw,output):
    keys=STRATUM+["file","arm","seed"]
    f=raw.groupby(keys)[list(POINT)].mean()
    for name,select in (("first",raw.lead==1),("early5",raw.lead<=5),("late5",raw.lead>=16)):
        f[name]=raw.loc[select].groupby(keys).mse.mean()
    f.to_csv(output/"files.csv.gz")
    f.groupby(level=STRATUM+["arm","seed"]).mean().to_csv(output/"domains.csv")
    comparisons=[]
    for ident,g in f.reset_index().groupby(STRATUM+["seed"]):
        for m in f.columns:
            table=g.pivot(index="file",columns="arm",values=m)
            keep=table["potential"].notna()
            for ref in table:
                a=table.loc[keep&table[ref].notna(),"potential"].to_numpy()
                b=table.loc[keep&table[ref].notna(),ref].to_numpy()
                if len(a) == 0 or b.mean()<=0:
                    continue
                ii=np.random.default_rng(520).integers(0,len(a),size=(4000,len(a)))
                lo,hi=np.quantile(100*(1-a[ii].mean(1)/b[ii].mean(1)),[.025,.975])
                comparisons.append(dict(zip(STRATUM+["seed"],ident),reference=ref,metric=m,n_file=len(a),
                                        potential=a.mean(),other=b.mean(),gain=100*(1-a.mean()/b.mean()),lo=lo,hi=hi))
    pd.DataFrame(comparisons).to_csv(output/"comparisons.csv",index=False)
    lead_groups=keys+["lead"]
    raw.groupby(lead_groups).mse.mean().groupby(level=STRATUM+["arm","seed","lead"]).mean().to_csv(output/"curves.csv")


@torch.inference_mode()
def run(seeds,budget,output,arms):
    device()
    output.mkdir(exist_ok=True,parents=True)
    cases = [(arm,seed) for seed in seeds for arm in arms]
    endpoints = {}
    for arm,seed in cases:
        net = field(arm).cuda().eval()
        chk = torch.load(HERE/f"{arm}_{seed}_{budget}.pt",map_location="cpu")
        assert (chk["arm"],chk["seed"],chk["budget"])==(arm,seed,budget)
        net.load_state_dict(chk["weights"])
        endpoints[arm,seed]=net
    results=[]
    for role in VALID:
        data=prepare(role)
        rows=data["meta"]
        for i in range(0,len(rows),12):
            sl=slice(i,i+12)
            keys=[dict(r,role=role,member=r.get("member",0)) for r in rows[sl]]
            f,y=minibatch(data,sl,"potential")
            f0,y0=minibatch(data,sl,"history")
            assert torch.equal(y0,y)
            ridge,hist=f[3],f0[3]
            zero=torch.zeros_like(ridge)
            for seed in seeds:
                results.extend(trace([dict(r,seed=seed) for r in keys],"ridge",ridge,y,ridge,zero,zero))
                results.extend(trace([dict(r,seed=seed) for r in keys],"history_center",hist,y,hist,zero,zero))
            for (arm,seed),m in endpoints.items():
                if arm=="history":
                    inputs=f0
                elif arm in ANCHOR_ARMS:
                    inputs=(*f[:3],hist,f[-1])
                else:
                    inputs=f
                with torch.autocast(device_type="cuda",dtype=AMP):
                    p,c,d,_=m(*inputs,details=True)
                results.extend(trace([dict(r,seed=seed) for r in keys],arm,p,y,inputs[3],c,d))
        print(role,len(rows),flush=True)
    raw=pd.DataFrame(results)
    group=raw.groupby(KEYS+["arm","seed"],as_index=False).mse.mean()
    for arm,seed in cases:
        a=group[group.arm.eq(arm)&group.seed.eq(seed)]
        p=pd.read_csv(HERE/f"{arm}_{seed}_{budget}_windows.csv.gz")
        t=a.merge(p,on=KEYS,validate="one_to_one")
        assert len(t)==len(p) and np.allclose(t.mse_x,t.mse_y,atol=6.e-8,rtol=3.e-5),(arm,seed)
    base=nearest_refs(raw[raw.seed.eq(seeds[0])],output)
    full=pd.concat([raw,*[base.assign(seed=s) for s in seeds]],ignore_index=True)
    full.to_csv(output/"physical_leads.csv.gz",index=False)
    summary(full,output)

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--seed",type=int,nargs="+",default=[42])
    a.add_argument("--budget",type=int,default=900)
    a.add_argument("--output",type=Path,default=HERE)
    a.add_argument("--arms",nargs="+",choices=ALL_ARMS,default=ARMS)
    arg=a.parse_args()
    run(arg.seed,arg.budget,arg.output.resolve(),arg.arms)
