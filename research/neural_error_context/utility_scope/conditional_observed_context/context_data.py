"""Build original-file folds and legal features for signed-context diagnostics."""

from phase_regime_data import DOMAINS, load, pool

from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import torch

from audit_coverage import OUT as COVERAGE
from dense_hindcast import sample_scale
from episode_data import Support
from fit_phase import trusted
from history_basis import XOnlyCenter
from replay_transfer import transfer_data
from strict_motion import motion_only

ROOT = Path(__file__).resolve().parent
FOLDS = 3
SIGNED = "aligned"
MOTION = "matched_motion"
STEPS = 480
SEEDS = (42,7,109)
CASE = ["phase","domain","panel","file","member","origin","rate","input_sha256","target_sha256"]


def fold_plan(fit):
    files = {}
    for domain in DOMAINS:
        names = fit.loc[fit.domain.eq(domain),"file"].unique().tolist()
        names.sort(key=lambda x:hashlib.sha256(f"observed-context-folds-v1:{domain}:{x}".encode()).hexdigest())
        for i,n in enumerate(names):
            files[domain,n] = i%FOLDS
    return np.asarray([files[d,f] for d,f in zip(fit.domain,fit.file)])


def subset(rows,tensors,idx):
    return rows.iloc[idx].reset_index(drop=True),{k:v[idx] for k,v in tensors.items()}


def load_groups(with_shear):
    fixed = trusted(COVERAGE,"roster.csv.gz")
    registered = pd.read_csv(COVERAGE/"roster.csv.gz")
    rows,fields,_,identity = load()
    assert rows.input_sha256.tolist()==registered.input_sha256.tolist()
    assert rows.target_sha256.tolist()==registered.target_sha256.tolist()
    fit = subset(rows,fields,np.flatnonzero(rows.phase.eq("fit")))
    dev = subset(rows,fields,np.flatnonzero(rows.phase.eq("development")))
    held = [dev]
    if with_shear:
        s,fields,trace = transfer_data("valid","shear_flow",XOnlyCenter(),Support())
        assert set(s.input_sha256).isdisjoint(rows.input_sha256)
        assert set(s.target_sha256).isdisjoint(rows.target_sha256)
        held.append((s,fields))
        identity["shear_flow"] = trace
    return fit,held,fixed,identity


def rng_weights(rows):
    counts = rows.groupby(["domain","file"]).file.transform("size")
    files = rows.groupby("domain").file.transform("nunique")
    w = 1/(counts.to_numpy()*files.to_numpy())
    return w/w.mean()


def df_array(x):
    return x.detach().cpu().numpy()


def rms(x,dim,keepdim=False):
    return x.square().mean(dim,keepdim=keepdim).clamp_min(0).sqrt()


def cos(x,y,dims):
    a = (x*y).mean(dims)
    b = rms(x,dims)*rms(y,dims)
    return a/b.clamp_min(1e-16)


@torch.inference_mode()
def context_features(data,choice,a,m):
    # No future target is accepted by this feature function.
    x,n,h,p,e = (data[k].cuda() for k in ("x","native","strict_history",choice,"error"))
    u = sample_scale(x).reshape(-1)
    raw = {"unit":u.log()}
    d = a.cuda()-m.cuda()
    move = x[:,:,-5:].diff(dim=2)
    hist = x.diff(dim=2)
    physical = {
        "error":e,"motion":move,"early_motion":hist[:,:,:5],"late_motion":hist[:,:,-5:],
        "native_h":n-h,"native_p":n-p,"history_p":h-p,"head_difference":d,
        "native_fluct":n-n.mean(2,keepdim=True),"history_fluct":h-h.mean(2,keepdim=True),
        "anchor_fluct":p-p.mean(2,keepdim=True),
    }
    for name,value in physical.items():
        raw[name] = (rms(value,(1,2,3,4))/u.clamp_min(3e-6)).log1p()
    raw["correction_change_early"] = (rms(d[:,:,:5],(1,2,3,4))/u).log1p()
    raw["correction_change_late"] = (rms(d[:,:,-5:],(1,2,3,4))/u).log1p()
    raw["correction_change_mean"] = (rms(d.mean(2,keepdim=True),(1,2,3,4))/u).log1p()

    def matching(packet):
        packet = pool(packet)
        motion = pool(move)
        last = pool(x[:,:,-4:])
        shape = (p-m.cuda(),n-h,h-p,d,n-n.mean(2,keepdim=True))
        answer = {}
        for name,v in (("obs_movement",motion),("obs_level",last),("obs_change",last-last.mean(2,keepdim=True))):
            answer[name] = cos(packet,v,(1,2,3,4))
        for i,field in enumerate(shape):
            field = pool(field)
            answer[f"issue_{i}"] = cos(packet.mean(2,keepdim=True),field.mean(2,keepdim=True),(1,2,3,4))
            answer[f"early_{i}"] = cos(packet,field[:,:,:4],(1,2,3,4))
            answer[f"late_{i}"] = cos(packet,field[:,:,-4:],(1,2,3,4))
        return answer

    signed = matching(e)
    displaced = matching(e.roll((8,12),dims=(-2,-1)))
    assert set(signed)==set(displaced)
    return {**{f"common_{k}":df_array(v) for k,v in raw.items()},
            **{f"signed_{k}":df_array(v) for k,v in signed.items()},
            **{f"displaced_{k}":df_array(v) for k,v in displaced.items()}}


@torch.inference_mode()
def score_components(truth,anchor,a,m):
    d = a-m
    err = truth-m
    both = 2*err*d
    energy = d.square()
    def mean(x):
        return x.mean((1,2,3,4))
    baseline = mean(err.square())
    risk = mean((truth-a).square())
    gain = mean(both-energy)
    torch.testing.assert_close(baseline-risk,gain,atol=2e-7,rtol=8e-4)
    dc = d.mean(2,keepdim=True)
    ec = err.mean(2,keepdim=True)
    align_mean = mean(2*dc*ec)
    power_mean = mean(dc.square())
    return dict(risk_motion=baseline,risk_signed=risk,risk_anchor=mean((truth-anchor).square()),
                align=mean(both),power=mean(energy),align_mean=align_mean,power_mean=power_mean,
                align_dynamic=mean(both)-align_mean,power_dynamic=mean(energy)-power_mean,
                align_first5=mean(both[:,:,:5]),power_first5=mean(energy[:,:,:5]),
                align_last5=mean(both[:,:,-5:]),power_last5=mean(energy[:,:,-5:]))


def table(rows,fields,base,signed,motion):
    feats = context_features(fields,base,signed,motion)
    score = score_components(fields["y"],fields[base],signed,motion)
    return rows.assign(**feats,**{k:df_array(v) for k,v in score.items()})
