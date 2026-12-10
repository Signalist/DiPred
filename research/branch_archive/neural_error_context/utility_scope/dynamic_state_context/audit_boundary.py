"""Attribute first-lead risk to the raw response and time-mean subtraction."""

from dynamic_corrector import package, restore

import pandas as pd
import torch
from torch.nn import functional as F

from context_data import CASE, load_groups
from fit_dynamic import HERE, setup
from fit_phase import GZIP, save, trusted
from kinematics_data import digest

OUT = HERE/"boundary"
FIT = HERE/"fits_42_480"


@torch.inference_mode()
def run():
    _,groups,ledger,identity = load_groups(with_shear=True)
    anchor = ledger["anchor"]
    score = []
    for rows,fields in groups:
        info = package(rows,{k:v for k,v in fields.items() if k!="y"},anchor)
        for arm in ("parallel","state4"):
            weight = FIT/arm/"step480.pt"
            trusted(weight.parent,weight.name)
            model = restore(weight,info)
            edge = []
            hook = model.head.register_forward_hook(lambda net,args,value:edge.append(value))
            for ix in torch.arange(len(rows),device=info.base.device).split(8):
                b = info.base[ix]
                _,dt,*_ = model(info,ix,arm)
                n,c,t,h,w = edge[-1].shape
                dx = edge.pop().transpose(1,2).reshape(n*t,c,h,w)
                d = F.interpolate(F.pixel_shuffle(dx,2),size=b.shape[-2:],mode="bilinear",align_corners=False)
                d = d.reshape(n,t,2,*b.shape[-2:]).transpose(1,2)*info.scale[ix]
                mean = d.mean(2,keepdim=True)
                torch.testing.assert_close(d-mean,dt,rtol=0,atol=0)
                e = fields["y"][ix.cpu()].cuda()-b
                for seg,sl in (("first",slice(0,1)),("first5",slice(0,5)),("last5",slice(15,20)),
                               ("all",slice(0,20))):
                    y,a,r = (p[:,:,sl] for p in (e,dt,d))
                    reduce = (1,2,3,4)
                    change = (2*y*a-a.square()).mean(reduce)
                    raw_change = (2*y*r-r.square()).mean(reduce)
                    comp = dict(base=y.square().mean(reduce),alignment=(2*y*a).mean(reduce),
                                action_energy=a.square().mean(reduce),gain=change,raw_gain=raw_change,
                                center_change=change-raw_change)
                    assert all(torch.isfinite(v).all() for v in comp.values())
                    score.append(rows.iloc[ix.cpu().numpy()][CASE].assign(arm=arm,part=seg,
                                 **{name:v.cpu().numpy() for name,v in comp.items()}))
            hook.remove()
    OUT.mkdir(exist_ok=True)
    raw = pd.concat(score,ignore_index=True)
    raw.to_csv(OUT/"windows.csv.gz",index=False,compression=GZIP)
    keys = ["domain","panel","rate","arm","part","file"]
    a = raw.groupby(keys)[["base","alignment","action_energy","gain","raw_gain","center_change"]].mean()
    a.groupby(level=keys[:-1]).mean().to_csv(OUT/"mean.csv")
    save(OUT,data=identity,fit=digest(FIT/"receipt.json"),code=digest(HERE/"audit_boundary.py"),
         no_raw_output_in_deployment=True,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    setup()
    run()
