"""Test information carried by a first-error encoder before its issued velocity head."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from audit_exact_originals import draws, interval
from audit_first_native import OUT as FIRST_HISTORY
from block_data import assemble
from causal_transport import CausalHead, OUT as DIRECT_FIT, fit
from fit_block_state import SEEDS
from fit_continuous import STAGES
from fit_crossed_queries import curves
from fit_dynamic import setup
from fit_history_route import FIRST as HISTORY_FOLDS, observed_views, risks
from fit_phase import GZIP, output_rows, points, save, trusted
from fit_shear_transfer import OUT as SCHEDULE
from fit_transport_state import transport
from kinematics_data import digest
from prepare_initial_field import ARM as MOTION, FIRST, OUT as INITIAL, model_from
from probe_observability import features, score
from score_phase import pairs

from fit_phase_order import HERE, METRICS

OUT = HERE/"latent_fit"
ARMS = ("native_latent","shifted_latent","history_latent")
DIRECT = "causal_direct"


@torch.inference_mode()
def read_latent(model, x):
    v = torch.cat([model.layer[:-1](p) for p in x.split(48)],0)
    weight = model.layer[-1].weight[:,:,0,0].double()
    _,s,right = torch.linalg.svd(weight, full_matrices=False)
    r = right[s>s[0]*1e-9]
    z = v.double()
    visible = torch.einsum("kc,nchw->nkhw",r,z)
    u = z-torch.einsum("kc,nkhw->nchw",r,visible)
    readout = torch.einsum("kc,nchw->nkhw",weight,u)
    assert readout.abs().max()<8e-7
    return u.to(v.dtype), float(readout.abs().max().item())


def matched_norm(values, reference):
    norm = reference.norm(dim=1,keepdim=True)
    own = values.norm(dim=1,keepdim=True)
    return torch.where(own>1e-12,values*norm/own.clamp_min(1e-12),-reference)


@torch.inference_mode()
def conditioned(p,native,history):
    factor = native.square().mean((1,2,3),keepdim=True).clamp_min(1e-12).sqrt()
    native, history = native/factor, history/factor
    shift = native.roll((native.shape[-2]//2,native.shape[-1]//2),dims=(2,3))
    z = {ARMS[0]:native, ARMS[1]:matched_norm(shift,native), ARMS[2]:matched_norm(history,native)}
    f,s = p.features,p.features.phase
    outs, info = {},[]
    native_norm = native.norm(dim=1)
    for name,value in z.items():
        torch.testing.assert_close(value.norm(dim=1),native_norm,atol=2e-5,rtol=1e-5)
        fused = torch.cat((s.shared[:,:-2],value[:,:,None].expand(-1,-1,20,-1,-1),s.shared[:,-2:]),1)
        outs[name] = replace(p,features=replace(f,phase=replace(s,shared=fused)))
        info.append(pd.DataFrame(dict(arm=name, shift_rms=(value-native).square().mean((1,2,3)).sqrt().cpu().numpy(),
                                      norm_error=(value.norm(dim=1)-native_norm).abs().flatten(1).max(1).values.cpu().numpy())))
    return outs,pd.concat(info,ignore_index=True)


@torch.inference_mode()
def read_state(base, b, end, alpha, anchor, nfile, hfile, known_first):
    xs, scale, _ = features(base,b,end,alpha,anchor)
    nmodel = model_from(nfile,xs[MOTION].shape[1])
    actual = score(nmodel,xs[MOTION],scale)
    torch.testing.assert_close(actual,known_first,atol=7e-6,rtol=6e-4)
    h = observed_views(base,b,end[0])
    hmodel = model_from(hfile,h[-2].shape[1])
    v, a = read_latent(nmodel,xs[MOTION])
    q, z = read_latent(hmodel,h[-2])
    return v,q,max(a,z)


def prepare():
    (rows,fields,ends),held,alpha,w,identity = assemble()
    anchor = json.loads((SCHEDULE/"42"/"definition.json").read_text())["anchor"]
    trusted(INITIAL,"fields.pt")
    archive = torch.load(INITIAL/"fields.pt",map_location="cpu",weights_only=True)
    assert rows.input_sha256.tolist()==archive["source_input_sha256"]
    cf,c_eval = curves(rows)
    fold = rows.field_fold.to_numpy()
    dims = (len(rows),32,8,16)
    native,history = [torch.empty(dims,device="cuda") for _ in range(2)]
    null_max = 0.
    stamp = {}
    for j in range(3):
        take = np.flatnonzero(fold==j)
        nfile,hfile = INITIAL/str(j)/MOTION,HISTORY_FOLDS/str(j)/"motion"
        b = {k:v[take] for k,v in fields.items() if k!="y"}
        x,z,bound = read_state(rows.iloc[take],b,[e[take] for e in ends],alpha,anchor,nfile,hfile,archive["source_estimate"][take])
        native[take],history[take] = x,z
        null_max=max(null_max,bound)
        stamp[f"fold{j}"] = [digest(q/"receipt.json") for q in (nfile,hfile)]
    train = transport(rows,fields,ends,archive["source_estimate"],alpha,anchor,cf)
    altered, table = conditioned(train,native,history)
    audit = []
    keys = ["domain","panel","file","input_sha256"]
    for a in ARMS:
        audit.append(pd.concat((rows[keys].reset_index(drop=True),table[table.arm.eq(a)].reset_index(drop=True)),axis=1)
                     .assign(scope="source_original_fold"))
    dev = {a:[] for a in ARMS}
    nfile,hfile = FIRST/"42"/MOTION,FIRST_HISTORY/"42"/"history_only"
    stamp["dev"] = [digest(q/"receipt.json") for q in (nfile,hfile)]
    for (r,b,e),(ids,initial) in zip(held,archive["held"]):
        assert r.input_sha256.tolist()==ids
        v,q,bound = read_state(r,{k:x for k,x in b.items() if k!="y"},e,alpha,anchor,nfile,hfile,initial)
        null_max=max(null_max,bound)
        p=transport(r,b,e,initial,alpha,anchor,c_eval)
        views,z=conditioned(p,v,q)
        for a,pack in views.items():
            dev[a].append((r,b,pack))
            audit.append(pd.concat((r[keys].reset_index(drop=True),z[z.arm.eq(a)].reset_index(drop=True)),axis=1).assign(scope="opened"))
    pd.concat(audit,ignore_index=True).to_csv(OUT/"latent_invariants.csv.gz",index=False,compression=GZIP)
    p=OUT/"definition.json"
    write(p,dict(code=digest(Path(__file__)),protocol=digest(HERE/"LATENT_PROTOCOL.md"),data=identity,
                 inputs=digest(INITIAL/"receipt.json"),estimators=stamp,readout_null_max=null_max))
    return altered,fields["y"].cuda(),risks(rows,w),dev,digest(p)


def run(seed,p,y,w,known,definition):
    root=OUT/str(seed)
    root.mkdir(exist_ok=True)
    schedule=SCHEDULE/str(seed)
    trusted(schedule,"draws.csv.gz")
    d=pd.read_csv(schedule/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    spec=root/"definition.json"
    write(spec,dict(parent=definition,digest=digest(schedule/"draws.csv.gz"),seed=seed))
    receipts,raw={},[]
    for arm in ARMS:
        location=root/arm
        fit(location,p[arm],y,w,d,DIRECT,seed,digest(spec))
        receipts[arm]=digest(location/"receipt.json")
        for step in STAGES:
            trusted(location,f"step{step}.pt")
            head=CausalHead(p[arm].features.phase.shared.shape[1]).cuda().eval()
            head.load_state_dict(torch.load(location/f"step{step}.pt",weights_only=True,map_location="cpu"))
            with torch.inference_mode():
                for rows,b,q in known[arm]:
                    ids=torch.arange(len(rows),device=q.anchor.device)
                    velocity=torch.cat([head(q,j,DIRECT)[0].cpu() for j in ids.split(12)])
                    assert torch.equal(velocity[:,:,0],q.anchor[:,:,0].cpu())
                    output_rows(raw,rows,arm,step,seed,velocity,b["y"],q.anchor.cpu())
        print(seed,arm,"complete",flush=True)
    pd.DataFrame(raw).to_csv(root/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(root,definition=digest(spec),updates=len(d)*len(ARMS),fits=receipts,new_native_denoises=0,new_confirmation_opened=0)


def score_fit(seeds,folder):
    folder.mkdir(exist_ok=True)
    tables=[]
    for s in seeds:
        for path,name in ((OUT/str(s),"physical_leads.csv.gz"),(DIRECT_FIT/str(s),"causal_direct_physical.csv.gz")):
            trusted(path,name)
            tables.append(pd.read_csv(path/name,low_memory=False))
    raw=pd.concat(tables,ignore_index=True)
    key=["domain","panel","checkpoint","seed","arm","file"]
    value=points(raw).assign(seed=lambda p:p.seed.astype(str)).groupby(key)[METRICS].mean().reset_index()
    z=pd.concat((value,value.assign(seed="mean_seed").groupby(key)[METRICS].mean().reset_index()),ignore_index=True)
    z.to_csv(folder/"files.csv.gz",index=False,compression=GZIP)
    z.groupby(key[:-1])[METRICS].mean().reset_index().to_csv(folder/"absolute.csv",index=False)
    d=raw[raw.checkpoint.eq(480)].groupby(["domain","panel","arm","lead","file"]).mse.mean()
    d.groupby(level=[0,1,2,3]).mean().reset_index().to_csv(folder/"curves.csv",index=False)
    stats,exact,rng=[],{},np.random.default_rng(66348)
    for (domain,panel,ck,seed),p in z.groupby(key[:4]):
        tab=p.set_index(["arm","file"])
        left=tab.xs(ARMS[0],level="arm")
        for alt in (*ARMS[1:],DIRECT):
            right=tab.xs(alt,level="arm")
            assert left.index.equals(right.index)
            np.testing.assert_allclose(left["first"],right["first"],atol=1e-10,rtol=2e-6)
            for col in METRICS[:-1]:
                q=pairs(left,right,col,rng)
                if q and domain!="source" and seed=="mean_seed":
                    n=len(left)
                    if n not in exact:
                        exact[n]=draws(n)
                    low,high=interval(left[col].to_numpy(),right[col].to_numpy(),*exact[n])
                    q.update(group_lo=low,group_hi=high)
                if q:
                    stats.append(dict(domain=domain,panel=panel,checkpoint=ck,seed=seed,
                                      arm=ARMS[0],reference=alt,metric=col,**q))
    t=pd.DataFrame(stats)
    t.to_csv(folder/"paired.csv",index=False)
    save(folder,code=digest(Path(__file__)),fits={j:digest(OUT/str(j)/"receipt.json") for j in seeds},
         seeds=seeds,new_native_denoises=0,new_confirmation_opened=0)
    print(t.query('domain!="source" and seed=="mean_seed" and checkpoint==480 and metric in ["mse","dynamic","lag1"]')
          [["panel","reference","metric","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=[42])
    p.add_argument("--score-only",action="store_true")
    p.add_argument("--output",type=Path,default=HERE/"latent_screen")
    args=p.parse_args()
    setup()
    OUT.mkdir(exist_ok=True)
    if not args.score_only:
        data=prepare()
        for seed in args.seeds:
            run(seed,*data)
    score_fit(args.seeds,args.output)
