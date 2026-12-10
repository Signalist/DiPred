"""Check legal observation matching against actual paired forecast variants."""

from coverage_design import HERE, OUT as REGISTERED, PHYSICAL, regime

import argparse

import numpy as np
import pandas as pd
import torch

from context_data import CASE, load_groups
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from kinematics_data import digest
from score_phase import pairs
from score_regime_coverage import KEY


@torch.inference_mode()
def describe(data):
    # Only the twenty-frame observation and errors verified inside it.
    x,e = (data[k].double() for k in ("x","error"))
    a = x.diff(dim=2)
    def norm(x,dims=(1,2,3,4)):
        return x.square().mean(dims).clamp_min(1e-20).sqrt()
    u = norm(x)
    early,late = (norm(z) for z in (a[:,:,:5],a[:,:,-5:]))
    dynamics = norm(x-x.mean(2,keepdim=True))
    shear = norm(x.diff(dim=-2))
    strain = norm(x.diff(dim=-1))
    prior = x[:,:,-4:]
    motion = x[:,:,-5:].diff(dim=2)
    em = (e*motion).mean((1,2,3,4))/(norm(e)*norm(motion)).clamp_min(1e-20)
    signed = torch.cat((e.mean((2,3,4))/u[:,None],em[:,None]),dim=1)
    rates = torch.stack((u.log(),early.log(),late.log(),dynamics.log(),shear.log(),strain.log(),
                         (late/early).log(),(norm(e)/u).log()),dim=1)
    return rates,signed


def winners(a,b,x,y):
    results = {}
    for arm,train,test in (("motion",a,x),("magnitude",torch.cat((a,b.abs()),1),torch.cat((x,y.abs()),1)),
                            ("signed",torch.cat((a,b),1),torch.cat((x,y),1))):
        center = train.mean(0)
        scale = train.std(0,unbiased=False).clamp_min(.025)
        encoded = (train-center)/scale
        other = (test-center)/scale
        results[arm] = torch.cdist(other,encoded).square().div(train.shape[1]).numpy()
    return results


def run(path,out):
    out.mkdir(exist_ok=True)
    (source,src),[(dev,data)],_,identity = load_groups(with_shear=False)
    trusted(REGISTERED,"source_clock.csv")
    relevant = pd.read_csv(REGISTERED/"source_clock.csv").source_index.to_numpy()
    dev_idx = np.flatnonzero(dev.domain.eq("rayleigh_benard"))
    src_data = {k:src[k][relevant] for k in ("x","error")}
    syn_data = {k:data[k][dev_idx] for k in ("x","error")}
    all_distances = winners(*describe(src_data),*describe(syn_data))
    t = regime(dev.iloc[dev_idx]).reset_index(drop=True)
    s = source.iloc[relevant].reset_index(drop=True)
    pairpaths = pd.read_csv(REGISTERED/"pairs.csv").set_index("pair")
    eps = tuple(source.input_sha256)
    predictions = []
    for folder in path:
        trusted(folder,"physical_leads.csv.gz")
        trusted(folder,"references.csv.gz")
        raw = pd.read_csv(folder/"physical_leads.csv.gz",usecols=[*KEY,"experiment","side","arm","seed","checkpoint","mse"],low_memory=False)
        ref = pd.read_csv(folder/"references.csv.gz",usecols=[*KEY,"arm","seed","mse"],low_memory=False)
        assert len(eps)==len(set(eps))
        risks = raw[raw.checkpoint.eq(480) & raw.domain.eq("rayleigh_benard")].groupby(
            [*KEY,"experiment","arm","seed","side"]).mse.mean().unstack("side").reset_index()
        base = ref[ref.domain.eq("rayleigh_benard") & ref.arm.eq("prior_aligned")].groupby([*KEY,"seed"]).mse.mean().rename("prior")
        for tag,ra,rb,_ in PHYSICAL:
            choices = t[t.rayleigh.isin((ra,rb))][KEY].copy()
            candidate = pairpaths.loc[tag]
            for arm,v in all_distances.items():
                a = v[choices.index][:,s.file.eq(candidate.file_a)].min(1)
                b = v[choices.index][:,s.file.eq(candidate.file_b)].min(1)
                choices[arm] = np.where(a<=b,"A","B")
            choices["physical"] = np.where(t.loc[choices.index,"rayleigh"].eq(ra),"A","B")
            r = risks[risks.experiment.eq(tag)].merge(choices,on=KEY,validate="many_to_one").merge(
                                                     base.reset_index(),on=[*KEY,"seed"],validate="many_to_one")
            for label in (*all_distances,"physical"):
                predictions.append(r[[*KEY,"experiment","arm","seed"]].assign(policy=label,
                                   mse=np.where(r[label].eq("A"),r.A,r.B)))
            for name,score in (("random_risk",(r.A+r.B)*.5),("offline_best",r[["A","B"]].min(axis=1)),
                                ("prior_aligned",r.prior)):
                predictions.append(r[[*KEY,"experiment","arm","seed"]].assign(policy=name,mse=score))
    rows = pd.concat(predictions,ignore_index=True)
    rows.to_csv(out/"decisions.csv.gz",index=False,compression=GZIP)
    logs = []
    rng = np.random.default_rng(1104)
    for info,d in rows.groupby(["panel","arm"]):
        fields = {k:g.groupby("file")[["mse"]].mean() for k,g in d.groupby("policy")}
        for policy,v in fields.items():
            if policy=="prior_aligned":
                continue
            for compare in ("random_risk","prior_aligned","magnitude"):
                if compare==policy:
                    continue
                score = pairs(v,fields[compare],"mse",rng)
                if score:
                    logs.append(dict(panel=info[0],arm=info[1],policy=policy,reference=compare,**score))
    pd.DataFrame(logs).to_csv(out/"paired.csv",index=False)
    save(out,code=digest(HERE/"observation_match.py"),definition=digest(HERE/"OBSERVATION_MATCH.md"),
         registered=digest(REGISTERED/"receipt.json"),data=identity,
         fits={p.name:digest(p/"receipt.json") for p in path},no_label_in_selector=True,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    setup()
    run([HERE/f"fits_{s}" for s in (42,7,109)],HERE/"observation_match")
