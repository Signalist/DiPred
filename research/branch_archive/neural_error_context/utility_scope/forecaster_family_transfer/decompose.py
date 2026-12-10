"""Attribute held-forecaster signed gains to shared error or deterministic forecast spread."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_family import FAMILIES, HERE, load_head, pack, paired, validation_plan
from kinematics_data import device, digest
from observed_data import Families, build

REFERENCES = ("motion", "disagreement", "shuffled")


def skill(delta, shared, remainder):
    mean = lambda a: a.flatten(1).mean(1)
    return (2*mean(delta*shared), 2*mean(delta*remainder), mean(delta.square()))


def demean(field):
    return field - field.mean(2, keepdim=True)


@torch.inference_mode()
def measure(root, pool, index, step, fold):
    plan = validation_plan(len(index),fold,"held",179)
    name = FAMILIES[fold]
    others = [i for i in range(len(FAMILIES)) if i!=fold]
    heads = {arm:load_head(root/name/f"{arm}_{step}.pt") for arm in ("signed",*REFERENCES)}
    rows = []
    maximum = 0.
    for start in range(0,len(index),32):
        ix = np.arange(start,min(start+32,len(index)))
        stage = pool["forecast"][ix]
        average = stage[:, 2, others].mean(1)
        local = dict(x=pool["x"][ix],forecast=stage)
        local_ids = np.arange(len(ix))
        fields = {}
        y = local["x"][:, :, 16:]
        for arm,head in heads.items():
            f, center, _, scale = pack(local,local_ids,plan[ix],arm)
            # The matched effects all use the same single legal query forecast.
            assert torch.equal(center,stage[:,2,fold])
            with torch.autocast("cuda",dtype=torch.bfloat16):
                d,_ = head(f)
            fields[arm] = (center+scale*d).double()
        if start==0:
            excluded = stage.clone()
            excluded[:, :2, fold] = float("nan")
            excluded[:, 2, others] = float("nan")
            restricted = dict(x=local["x"],forecast=excluded)
            for arm in heads:
                a = pack(local,local_ids,plan[ix],arm)
                b = pack(restricted,local_ids,plan[ix],arm)
                assert all(torch.equal(p,q) for p,q in zip(a,b)),(name,arm)
        for ref in REFERENCES:
            e = y.double()-fields[ref]
            shared = (y-average).double()
            fact = average.double()-fields[ref]
            delta = fields["signed"]-fields[ref]
            for part,subspace in (("full",lambda t:t),("dynamic",demean)):
                d,s,r,er = map(subspace,(delta,shared,fact,e))
                first,second,energy = skill(d,s,r)
                before = er.flatten(1).square().mean(1)
                after = (er-d).flatten(1).square().mean(1)
                additive = first+second-energy
                err = float((before-after-additive).abs().max())
                assert err<3e-8,(name,ref,part,err)
                maximum = max(maximum,err)
                frame = index.iloc[ix].copy()
                frame[["reference_mse","signed_mse","shared_alignment","remainder_alignment","energy",
                       "net","shared_error_power","remainder_error_power"]] = torch.column_stack((
                           before,after,first,second,energy,additive,s.flatten(1).square().mean(1),
                           r.flatten(1).square().mean(1))).cpu().numpy()
                frame["fold"],frame["ref"],frame["subspace"] = name,ref,part
                rows.append(frame)
    return pd.concat(rows,ignore_index=True),maximum


def report(output, raw):
    raw.to_csv(output/"oracle_windows.csv.gz",index=False)
    keys = ["panel","domain","stratum","fold","ref","subspace","rate","file"]
    scaler = ["reference_mse","signed_mse","shared_alignment","remainder_alignment","energy","net",
              "shared_error_power","remainder_error_power"]
    files = raw.groupby(keys)[scaler].mean().reset_index().groupby(
        [k for k in keys if k!="rate"])[scaler].mean().reset_index()
    files.to_csv(output/"oracle_files.csv.gz",index=False)
    scores = []
    for details, group in files.groupby(keys[:6]):
        estimate = group[scaler].mean().to_dict()
        ref = estimate["reference_mse"]
        confidence = paired(group.signed_mse.to_numpy(),group.reference_mse.to_numpy())
        scores.append(dict(zip(keys[:6],details),
                           shared_alignment_pct=100*estimate["shared_alignment"]/ref,
                           remainder_alignment_pct=100*estimate["remainder_alignment"]/ref,
                           increment_energy_pct=100*estimate["energy"]/ref,
                           **confidence,**estimate))
    pd.DataFrame(scores).to_csv(output/"oracle_strata.csv",index=False)


def main(root):
    device()
    torch.backends.cudnn.allow_tf32 = True
    meta = json.loads((root/"receipt.json").read_text())
    models = {f:{a:meta["training"][f][a]["weights"][str(meta["steps"])] for a in ("signed",*REFERENCES)}
              for f in FAMILIES}
    for f,arms in models.items():
        for a,expected in arms.items():
            assert digest(root/f/f"{a}_{meta['steps']}.pt")==expected
    aux = Families()
    traces,errors,data = [],[],[]
    for panel in ("canonical","activity"):
        pool,index,identity = build(panel+"_development",aux)
        index["panel"] = panel
        if panel=="canonical":
            index["stratum"] = panel
        data.append(identity["sha256"])
        for fold in range(len(FAMILIES)):
            result,err = measure(root,pool,index,meta["steps"],fold)
            traces.append(result)
            errors.append(err)
            print(panel,FAMILIES[fold],len(result),"attribution rows",flush=True)
    raw = pd.concat(traces,ignore_index=True)
    report(root,raw)
    (root/"oracle.json").write_text(json.dumps(dict(code=digest(Path(__file__)),data=data,weights=models,
        rows=len(raw),max_utility_identity_error=max(errors),native_calls=0,actual_query_uncensored_in_primary=True,
        query_peer_predictions_used_only_for_offline_attribution=True, forbidden_slots_nan_invariance=True),
        indent=2)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE/"screen"/"42")
    main(p.parse_args().root)
