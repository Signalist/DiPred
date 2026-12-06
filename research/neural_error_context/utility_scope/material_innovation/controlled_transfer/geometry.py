"""Separate learned correction utility in and out of a strong-baseline span."""

import json

import pandas as pd
import torch

from acquire import HERE, SEEDS, paths, writes
from kinematics_data import digest

ANCHOR = "simple_refit"
REFERENCES = ("prior_final","strong_state_history")
MODES = ("native_material","native_parallel","history_material")


def square(v):
    return v.square().mean(dim=-1)


def orthogonal_basis(a,b):
    uq = a / a.norm(dim=1, keepdim=True).clamp_min(1e-14)
    remainder = b - (b*uq).sum(1,keepdim=True)*uq
    vq = (remainder/remainder.norm(dim=1,keepdim=True).clamp_min(1e-14))*(
        remainder.norm(dim=1,keepdim=True)>1e-10)
    assert (uq*vq).sum(1).abs().max()<1e-7
    return uq, vq


def measure(x,goal):
    centre = x["prediction"][ANCHOR].double().flatten(1)
    refs = {name:x["prediction"][name].double().flatten(1) for name in REFERENCES}
    e = goal.double().flatten(1) - centre
    u,v = orthogonal_basis(refs["prior_final"]-centre,refs["strong_state_history"]-centre)
    records, mixtures = [], []
    for mode in MODES:
        for seed in SEEDS:
            issued = x["prediction"][f"{mode}__{seed}"].double().flatten(1)
            d = issued-centre
            dr = (d*u).sum(1,keepdim=True)*u + (d*v).sum(1,keepdim=True)*v
            delta = d-dr
            assert (dr*delta).sum(1).abs().max()<2e-7
            values = []
            for option,w in (("signed_total",d),("in_span",dr),("orthogonal",delta)):
                power = square(w)
                aligned = 2*(w*e).mean(1)
                values.append((aligned-power,option))
                for row,b,a,p in zip(x["rows"],square(e).tolist(),aligned.tolist(),power.tolist()):
                    records.append(dict(row,arm=mode,seed=seed,direction=option,base_mse=b,alignment=a,
                                        correction_energy=p, net_gain=a-p))
            assert torch.allclose(values[0][0],values[1][0]+values[2][0],rtol=1e-8,atol=1e-10)
            for ref,q in refs.items():
                diff = issued-q
                truth = goal.double().flatten(1)-q
                half = q+0.5*diff
                opt = ((diff*truth).mean(1)/square(diff).clamp_min(1e-15)).clamp(0,1)
                b = square(truth)
                p = square(issued-goal.flatten(1))
                w = square(half-goal.flatten(1))
                best = square(truth-opt[:,None]*diff)
                for row,o in zip(x["rows"],torch.stack((b,p,w,best,opt),dim=1).tolist()):
                    mixtures.append(dict(row,arm=mode,seed=seed,reference=ref,ref_mse=o[0],candidate_mse=o[1],
                                         uniform_mse=o[2],oracle_mse=o[3],oracle_weight=o[4]))
    return pd.DataFrame(records),pd.DataFrame(mixtures)


def main():
    issued_path,truth_path = paths()
    i = json.loads((HERE/"issue.json").read_text())
    target = json.loads((HERE/"target.json").read_text())
    assert digest(issued_path)==i["issued_sha256"] and digest(truth_path)==target["target_sha256"]
    x = torch.load(issued_path,map_location="cpu",weights_only=False)
    y = torch.load(truth_path,map_location="cpu",weights_only=False)["y"]
    raw,mix = measure(x,y)
    raw.to_csv(HERE/"geometry_windows.csv.gz",index=False)
    mix.to_csv(HERE/"mixture_windows.csv.gz",index=False)
    key = ["arm","direction"]
    components = ["base_mse","alignment","correction_energy","net_gain"]
    geom = raw.groupby([*key,"file"])[components].mean().groupby(level=key).mean().reset_index()
    geom["relative_net_gain"] = 100*geom.net_gain/geom.base_mse
    geom.to_csv(HERE/"geometry_summary.csv",index=False)
    c = ["ref_mse","candidate_mse","uniform_mse","oracle_mse","oracle_weight"]
    key = ["arm","reference"]
    res = mix.groupby([*key,"file"])[c].mean().groupby(level=key).mean().reset_index()
    res.to_csv(HERE/"mixture_summary.csv",index=False)
    writes(HERE/"geometry_receipt.json",dict(source=digest(HERE/"geometry.py"),issued=i["issued_sha256"],
        targets=target["target_sha256"], projection_rows=len(raw),mixture_rows=len(mix),
        oracle_is_offline=True,native_calls=0,confirmation_files_opened=0))
    print("Verified additive baseline-span and orthogonal utility for",len(raw),"recorded corrections.")


if __name__=="__main__":
    main()
