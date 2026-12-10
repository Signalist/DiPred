"""Test whether honest source residuals improve signed-direction calibration."""

from native_jvp import RESPONSES

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cache_sensitivity import HERE, roster
from context_data import CASE, SIGNED, fold_plan, rng_weights
from dynamic_corrector import RECEIVER_PATH, package
from fit_crossfit import OUT as CROSSFIT, thaw
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from kinematics_data import digest
from local_geometry import assemble, gain, gain_basis
from phase_corrector import predict
from score_phase import pairs
from score_sensitivity import coefficient, match
from strict_motion import motion_only

OUT = HERE/"exposure"
EXPOSURE = ("full_source","fold_in","fold_out")


@torch.inference_mode()
def source_points(rows,v,anchor):
    src = motion_only(v,rows,anchor)
    full = predict(thaw(RECEIVER_PATH,src),src,SIGNED)
    label = fold_plan(rows)
    n = len(label)
    inside = full.new_empty(full.shape)
    outside = full.new_empty(full.shape)
    for fold in sorted(set(label)):
        net = thaw(CROSSFIT/str(fold)/SIGNED,src)
        held = torch.as_tensor(np.flatnonzero(label==fold),device=full.device)
        seen = torch.as_tensor(np.flatnonzero((label+1)%3==fold),device=full.device)
        assert len(held) and len(seen)
        outside[held] = predict(net,src,SIGNED,held)
        inside[seen] = predict(net,src,SIGNED,seen)
    assert len(full)==n
    return {k:v.cpu().double() for k,v in zip(EXPOSURE,(full,inside,outside))}


def regress(d,e,weights):
    dims = (1,2,3,4)
    c = coefficient(weights,(d*e).mean(dims),d.square().mean(dims))
    g,dot = gain_basis(d,e)
    a = (g*weights[:,None,None,None,None]).sum(0)
    v = (dot*weights[:,None,None,None]).sum(0)
    scale = a.diagonal(dim1=-2,dim2=-1).mean(-1,keepdim=True).clamp_min(1e-16)
    eye = torch.eye(4,dtype=a.dtype)
    point = torch.linalg.solve(a+.01*scale[...,None]*eye,v[...,None])[...,0]
    return c,point.clamp(-2,2)


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    full = HERE/"full"
    trusted(full,"response.pt")
    cached = torch.load(full/"response.pt",map_location="cpu",weights_only=True)
    groups,fixed,identity = roster("full")
    rows,fields = groups[0]
    source = source_points(rows,{k:v for k,v in fields.items() if k!="y"},fixed["anchor"])
    weights = torch.tensor(rng_weights(rows)/rows.domain.map(fixed["fixed_risk"]).to_numpy())
    target = fields["y"].double()
    prepare = []
    for arm,b in source.items():
        e = (target-b).square().mean((1,2,3,4)).numpy()
        prepare.append(rows[CASE].assign(arm=arm,mse=e))
    pd.concat(prepare,ignore_index=True).to_csv(OUT/"source_receivers.csv.gz",index=False,compression=GZIP)
    by = {arm:{} for arm in RESPONSES}
    for arm in RESPONSES:
        d = match({"signed":cached["signed"][:len(rows)],arm:cached[arm][:len(rows)]})[arm]
        for name,base in source.items():
            by[arm][name] = regress(d,target-base,weights)
    material = []
    offset = len(rows)
    for meta,fields in groups[1:]:
        p = package(meta,{k:v for k,v in fields.items() if k!="y"},fixed["anchor"]).base.cpu().double()
        e = fields["y"].double()-p
        v = e.square().mean((1,2,3,4))
        yd = e-e.mean(2,keepdim=True)
        dyn = yd.square().mean((1,2,3,4))
        q = slice(offset,offset+len(meta))
        for arm in RESPONSES:
            d = match({"signed":cached["signed"][q],arm:cached[arm][q]})[arm]
            gram,dot = gain_basis(d,e)
            for condition,(scale,local) in by[arm].items():
                const = v.new_full(dot.shape,scale)
                positioned = local[None].expand_as(dot)
                for kind,coef in (("scalar",const),("tile",positioned)):
                    improvement,_,_ = gain(gram,dot,coef)
                    prediction = assemble(d,coef)
                    tested = (e-prediction).square().mean((1,2,3,4))
                    torch.testing.assert_close(tested,v-improvement,atol=2e-10,rtol=1e-8)
                    material.append(meta[CASE].assign(arm=arm,exposure=condition,kind=kind,
                                    mse=tested.numpy(),dynamic=(dyn-improvement).numpy(),base=v.numpy(),
                                    base_dynamic=dyn.numpy()))
        offset += len(meta)
    o = pd.concat(material,ignore_index=True)
    o.to_csv(OUT/"held.csv.gz",index=False,compression=GZIP)
    rng = np.random.default_rng(7704)
    score = []
    for (domain,panel,arm,kind),part in o.groupby(["domain","panel","arm","kind"]):
        methods = {name:q.groupby("file")[["mse","dynamic"]].mean() for name,q in part.groupby("exposure")}
        b = part[part.exposure.eq("full_source")].groupby("file")[["base","base_dynamic"]].mean()
        methods["frozen_receiver"] = b.rename(columns={"base":"mse","base_dynamic":"dynamic"})
        for candidate in EXPOSURE:
            for reference in ("full_source","fold_in","frozen_receiver"):
                if candidate==reference:
                    continue
                for metric in ("mse","dynamic"):
                    result = pairs(methods[candidate],methods[reference],metric,rng)
                    if result:
                        score.append(dict(domain=domain,panel=panel,arm=arm,kind=kind,candidate=candidate,
                                          reference=reference,metric=metric,**result))
    pd.DataFrame(score).to_csv(OUT/"paired.csv",index=False)
    save(OUT,definition=digest(HERE/"EXPOSURE.md"),code=digest(Path(__file__)),data=identity,
         full_cache=digest(full/"receipt.json"),receiver=digest(RECEIVER_PATH/"receipt.json"),
         fold_receiver=digest(CROSSFIT/"receipt.json"),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    setup()
    torch.set_num_threads(2)
    run()
