"""Compare same-trajectory decoder features with matched clean-stage readouts."""

from dynamic_corrector import RECEIVER_PATH, package
from fit_dynamic import setup

from hashlib import sha256
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from context_data import CASE, load_groups, rng_weights, subset
from fit_phase import GZIP, save
from kinematics_data import digest
from phase_regime_data import pool
from revision_data import ReferenceIssue
from score_phase import pairs

HERE = Path(__file__).resolve().parent
OUT = HERE/"screen"
RANK = 16
ARMS = ("final_only","clean_stages","decoder_stages","decoder_displaced")


def selection(rows,source):
    canonical = rows[rows.panel.eq("canonical")]
    retained = []
    for domain,q in canonical.groupby("domain"):
        order = sorted(q.file.unique(),key=lambda f:sha256(f"decoder-v1:{domain}:{f}".encode()).digest())
        for name in (order[:12] if source else order):
            g = q[q.file.eq(name)].sort_values(["origin","member"])
            retained.extend(g.index[[0,-1]].unique())
    if not source:
        retained.extend(rows[rows.panel.eq("activity")].index)
    return np.asarray(sorted(set(retained)))


def collapse(v):
    return F.avg_pool2d(v.flatten(1,2),4)


@torch.inference_mode()
def infer(native,rows,legal,anchor):
    assert "y" not in legal
    clean,internal,ids = [],[],[]
    def observe(_,args,value):
        clean.append(collapse(value))
        ids.append(args[1])

    a = native.net.net.register_forward_hook(observe)
    b = native.net.net.out.register_forward_pre_hook(lambda _,args: internal.append(F.avg_pool2d(args[0],4)))
    point = package(rows,legal,anchor).base.detach()
    lists = {k:[] for k in (*ARMS,"coincident_rms")}
    try:
        for batch in np.array_split(np.arange(len(rows)),max(1,(len(rows)+7)//8)):
            clean.clear()
            internal.clear()
            ids.clear()
            live = native(legal["x"][batch].cuda().contiguous())
            assert len(clean)==len(internal)==4 and [int(u[0]) for u in ids]==[99,66,33,0]
            mismatch = (live-legal["native"][batch].to(live)).square().mean((1,2,3,4)).sqrt()
            ref = live.square().mean((1,2,3,4)).sqrt().clamp_min(1e-5)
            assert torch.all(mismatch/ref<.002)
            h = torch.cat(internal,dim=1)
            for key,feature in (("final_only",clean[-1]),("clean_stages",torch.cat(clean,dim=1)),
                                ("decoder_stages",h),("decoder_displaced",h.roll((2,3),dims=(-2,-1))),
                                ("coincident_rms",mismatch)):
                lists[key].append(feature)
    finally:
        a.remove()
        b.remove()
    x,n,h = (legal[k].to(point) for k in ("x","native","strict_history"))
    shared = torch.cat([collapse(v) for v in (x[:,:,-4:],x[:,:,-5:].diff(dim=2),n-point,h-point)],dim=1)
    extra = {k:torch.cat(lists[k]).permute(0,2,3,1).contiguous().double() for k in ARMS}
    return point,shared.permute(0,2,3,1).contiguous().double(),extra,torch.cat(lists["coincident_rms"]).cpu().numpy()


def fit_summary(v,weight):
    w = weight[:,None,None,None]
    dims = (0,1,2)
    n = v.shape[1]*v.shape[2]
    center = (w*v).sum(dims)/(w.sum()*n)
    scale = ((w*(v-center).square()).sum(dims)/(w.sum()*n)).sqrt().clamp_min(1e-7)
    u = (v-center)/scale
    mat = (u*w.sqrt()).reshape(-1,u.shape[-1])
    _,p = torch.linalg.eigh(mat.T@mat)
    return center,scale,p[:,-RANK:]


def transform(common,extra,stat):
    center,scale,p = stat
    return torch.cat((common,((extra-center)/scale)@p),dim=-1)


def fit(x,y,weight):
    n,h,w,c = x.shape
    weights = weight[:,None,None,None]
    center = (weights*x).sum((0,1,2))/(weights.sum()*h*w)
    scale = ((weights*(x-center).square()).sum((0,1,2))/(weights.sum()*h*w)).sqrt().clamp_min(1e-7)
    v = ((x-center)/scale)*weights.sqrt()
    q = v.reshape(-1,c)
    target = (y*weights.sqrt()).reshape(-1,y.shape[-1])
    g = q.T@q
    ridge = .01*torch.eye(c,device=q.device,dtype=q.dtype)*(weights.sum()*h*w)
    return center,scale,torch.linalg.solve(g+ridge,q.T@target)


def evaluate(rows,arm,x,decoder,base,truth):
    center,scale,coef = decoder
    c = ((x-center)/scale)@coef
    p = c.permute(0,3,1,2).contiguous().float()
    p = F.interpolate(p,size=base.shape[-2:],mode="bilinear",align_corners=False).reshape_as(base)
    p = p-p.mean(2,keepdim=True)
    e = truth.to(base)-base
    residual = e-p
    mse = lambda v:v.square().mean((1,2,3,4)).cpu().numpy()
    return rows[CASE].assign(arm=arm,mse=mse(residual),dynamic=mse(residual-residual.mean(2,keepdim=True)),
                             base_mse=mse(e),base_dynamic=mse(e-e.mean(2,keepdim=True)),
                             energy=mse(p),twice_alignment=(2*p*e).mean((1,2,3,4)).cpu().numpy())


def report(a):
    rng = np.random.default_rng(9542)
    out = []
    for (d,p),r in a.groupby(["domain","panel"]):
        values = {k:q.groupby("file")[["mse","dynamic"]].mean() for k,q in r.groupby("arm")}
        for arm in ARMS:
            for ref in ("frozen_receiver","clean_stages","decoder_displaced"):
                if ref==arm:
                    continue
                for metric in ("mse","dynamic"):
                    q = pairs(values[arm],values[ref],metric,rng)
                    if q:
                        out.append(dict(domain=d,panel=p,arm=arm,reference=ref,metric=metric,**q))
    return pd.DataFrame(out)


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    (rows,fields),[held],fixed,identity = load_groups(with_shear=False)
    source = subset(rows,fields,selection(rows,True))
    test = subset(*held,selection(held[0],False))
    assert set(source[0].input_sha256).isdisjoint(test[0].input_sha256)
    index = pd.concat([q[CASE] for q,v in (source,test)],ignore_index=True)
    index.to_csv(OUT/"input_roster.csv",index=False)
    native_class = ReferenceIssue.__init__.__globals__["Issue"].__init__.__globals__["Native"]
    native = native_class()
    ab,az,av,ae = infer(native,source[0],{k:v for k,v in source[1].items() if k!="y"},fixed["anchor"])
    vb,vz,vv,ve = infer(native,test[0],{k:v for k,v in test[1].items() if k!="y"},fixed["anchor"])
    e = source[1]["y"].to(ab)-ab
    target = collapse(e-e.mean(2,keepdim=True)).permute(0,2,3,1).double()
    weight = ab.new_tensor(rng_weights(source[0])/source[0].domain.map(fixed["fixed_risk"]).to_numpy()).double()
    scores = []
    for arm in ARMS:
        stats = fit_summary(av[arm],weight)
        decoder = fit(transform(az,av[arm],stats),target,weight)
        q = evaluate(test[0],arm,transform(vz,vv[arm],stats),decoder,vb,test[1]["y"])
        scores.append(q)
    output = pd.concat(scores,ignore_index=True)
    base = scores[0].assign(arm="frozen_receiver",mse=scores[0].base_mse,dynamic=scores[0].base_dynamic)
    values = pd.concat((output,base),ignore_index=True)
    values.to_csv(OUT/"risks.csv.gz",index=False,compression=GZIP)
    report(values).to_csv(OUT/"paired.csv",index=False)
    index.assign(cached_rms=np.r_[ae,ve],native_denoises=4).to_csv(OUT/"issuance.csv",index=False)
    save(OUT,code=digest(Path(__file__)),definition=digest(HERE/"PROTOCOL.md"),data=identity,
         receiver=digest(RECEIVER_PATH/"receipt.json"),wrapper=digest(Path(inspect.getfile(native_class))),
         checkpoint=digest(Path(native_class.__init__.__globals__["CHECKPOINT"])),
         source_windows=len(ab),development_windows=len(vb),rank=RANK,
         new_native_denoises=4*len(index),new_confirmation_opened=0)


if __name__=="__main__":
    setup()
    run()
