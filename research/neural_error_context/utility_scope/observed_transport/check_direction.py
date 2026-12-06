"""Audit whether legal transport-score gradients point towards real future velocity."""

import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired
from kinematics_data import device, digest
from local_data import load_pool
from probe_transport import kinematic, predict, solve, tiles
from readout_data import VALID


HERE = Path(__file__).resolve().parent
ARMS = ("compatible","displaced","motion")


def legal_direction(x,centre,arm):
    shifted = arm=="displaced"
    with torch.no_grad():
        y, a = kinematic(x[:,:,:16])
        if arm!="motion":
            fitted = solve(y,a.roll((7,15),(2,3)) if shifted else a)
    with torch.enable_grad():
        v = centre.detach().clone().requires_grad_(True)
        clip = torch.cat((x[:,:,-1:],v),2)
        delta,term = kinematic(clip)
        if arm!="motion":
            z = predict(term.roll((7,15),(2,3)) if shifted else term,fitted)
            error = tiles(delta.unsqueeze(-1)).squeeze(-1)-z
        else:
            error = delta
        grad, = torch.autograd.grad(error.square().flatten(1).mean(1).sum(),v)
    d = -(grad-grad.mean(2,keepdim=True))
    return d


def reduction(truth,centre,direction):
    error = truth-centre
    flat = lambda x:x.flatten(1)
    base = flat(error).square().mean(-1)
    dynamic = flat(error-error.mean(2,keepdim=True)).square().mean(-1)
    norm = flat(direction).square().mean(-1).sqrt()
    d = direction/norm.clamp_min(1e-16)[:,None,None,None,None]
    dot = flat(d*error).mean(-1)
    return torch.stack((base,dynamic,dot,dot/dynamic.clamp_min(1e-20).sqrt(),
                        base-dot.clamp_min(0).square(),base-dot.square(),norm),1).tolist()


def main():
    device()
    data,index,info = load_pool(VALID)
    rows = []
    fields = ["fixed","fixed_dynamic","dot","cosine","positive_oracle","signed_oracle","norm"]
    for i in range(0,len(index),12):
        sl = slice(i,i+12)
        x,h,c,y = (data[k][sl] for k in ("x","h","combo","y"))
        for tag,f in (("strong_history",h),("ordinary",c)):
            for arm in ARMS:
                d = legal_direction(x,f,arm)
                assert d.isfinite().all()
                assert (d.mean(2).abs().amax()/d.abs().max().clamp_min(1e-16)).item()<3e-7
                loss = reduction(y,f,d)
                rows.extend(dict(info,anchor=tag,arm=arm,**dict(zip(fields,values)))
                            for info,values in zip(index.iloc[sl].to_dict("records"),loss))
    raw = pd.DataFrame(rows)
    assert len(raw)==2232
    raw.to_csv(HERE/"direction_windows.csv.gz",index=False)
    with_base = pd.concat((raw,raw[raw.arm.eq("compatible")].assign(
        arm="zero",positive_oracle=lambda p:p.fixed,signed_oracle=lambda p:p.fixed)),ignore_index=True)
    result = []
    for (anchor,domain),grp in with_base.groupby(["anchor","domain"]):
        for name in ARMS:
            for ref in ("zero","displaced","motion"):
                for m in ("positive_oracle","signed_oracle"):
                    if name!=ref:
                        r = paired(grp[grp.arm.isin((name,ref))],m,"arm",name,ref)
                        result.append(dict(anchor=anchor,domain=domain,arm=name,reference=ref,metric=m,**r))
    pd.DataFrame(result).to_csv(HERE/"direction_paired.csv",index=False)
    (HERE/"direction_receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),input=info,windows=len(index),rows=len(raw),native_calls=0,
        mean_preserved=True,target_only_in_scorer=True,
    ),indent=2)+"\n")
    print("Measured signed dynamical alignment of three legal gradient directions.")


if __name__=="__main__":
    main()
