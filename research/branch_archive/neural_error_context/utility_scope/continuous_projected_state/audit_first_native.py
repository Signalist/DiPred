"""Refit matching early probes with history query and with history-only input."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from audit_coverage import write
from block_data import assemble
from fit_continuous import HERE,STAGES
from fit_dynamic import setup
from fit_phase import GZIP,save,trusted
from fit_shear_transfer import OUT as SCHEDULE
from kinematics_data import digest
from probe_observability import OUT as PROBE,Spatial,features,optimize,score
from score_phase import pairs

OUT = HERE/"first_native"
ARMS = ("history_query","history_only")


@torch.no_grad()
def variants(rows,b,ends,alpha,anchor):
    actual,scale,ref = features(rows,b,ends,alpha,anchor)
    mov = actual["motion"][:,-8:]
    h = ends[0].cuda()
    value = lambda q:(F.avg_pool3d(q.cuda(),(1,4,4))/scale[:,:,None]).asinh().flatten(1,2)
    hx = value(h[:,:,:4])
    q = torch.cat((actual["motion"][:,:16],hx,actual["motion"][:,24:]),1)
    z = value((h-b["strict_history"].cuda())[:,:,:4])
    h_only = torch.cat((actual["motion"][:,:8],hx,hx,z,mov),1)
    assert q.shape==h_only.shape==actual["motion"].shape
    assert torch.equal(q[:,-8:],h_only[:,-8:]) and torch.equal(h_only[:,-8:],mov)
    return {"history_query":q,"history_only":h_only},scale,{"history_query":ref["frozen_selector"],"history_only":ends[0][:,:,0]}


def run(seeds):
    OUT.mkdir(exist_ok=True)
    (rows,b,p),held,alpha,_,identity = assemble()
    anchor = json.loads((SCHEDULE/"42"/"definition.json").read_text())["anchor"]
    x,s,predictor = variants(rows,b,p,alpha,anchor)
    y = {k:(b["y"][:,:,0]-v).cuda() for k,v in predictor.items()}
    weight = {k:rows.assign(risk=v.square().mean((1,2,3)).cpu().numpy()).groupby(["domain","file"]).risk.mean().groupby(level=0).mean().to_dict() for k,v in y.items()}
    fixed = [(rows,b,*variants(rows,b,p,alpha,anchor)) for rows,b,p in held]
    common = ["domain","panel","file","member","origin","input_sha256"]
    refs,receipts = [],{}
    for seed in seeds:
        root = OUT/str(seed)
        root.mkdir(exist_ok=True)
        schedule = SCHEDULE/str(seed)
        trusted(schedule,"draws.csv.gz")
        draw = pd.read_csv(schedule/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
        trusted(PROBE/str(seed),"first_physical.csv.gz")
        baseline = pd.read_csv(PROBE/str(seed)/"first_physical.csv.gz",low_memory=False)
        baseline = baseline[baseline.arm.isin(("motion","frozen_selector","history_endpoint","native"))].rename(columns={})
        summary = root/"definition.json"
        write(summary,dict(code=digest(Path(__file__)),protocol=digest(HERE/"FIRST_NATIVE_PROTOCOL.md"),data=identity,
                           seed=seed,draws=digest(schedule/"draws.csv.gz"),weights=weight,
                           live=digest(PROBE/str(seed)/"receipt.json")))
        result = []
        fits = {}
        for name in ARMS:
            folder = root/name
            scale = y[name].new_tensor(rows.domain.map(weight[name]).to_numpy())
            optimize(folder,x[name],s,y[name],scale,draw,seed,name,digest(summary))
            fits[name] = digest(folder/"receipt.json")
            for stage in STAGES:
                trusted(folder,f"step{stage}.pt")
                net = Spatial(x[name].shape[1]).cuda().eval()
                net.load_state_dict(torch.load(folder/f"step{stage}.pt",map_location="cpu",weights_only=True))
                for r,bank,xdev,sd,p_live in fixed:
                    z = p_live[name]+score(net,xdev[name],sd)
                    v = (z-bank["y"][:,:,0]).square().mean((1,2,3)).numpy()
                    result.append(r[common].assign(arm=name,checkpoint=stage,seed=seed,mse=v))
        frame = pd.concat([*result,baseline[[*common,"arm","checkpoint","seed","mse"]]],ignore_index=True)
        frame.to_csv(root/"first_physical.csv.gz",index=False,compression=GZIP)
        save(root,definition=digest(summary),fits=fits,updates=len(ARMS)*len(draw),new_native_denoises=0,new_confirmation_opened=0)
        receipts[seed] = digest(root/"receipt.json")
        refs.append(frame)
        print(seed,len(draw),flush=True)
    a = pd.concat(refs,ignore_index=True)
    dims = ["domain","panel","checkpoint","seed"]
    vec = pd.concat((a.assign(seed=a.seed.astype(str)),a.assign(seed="mean_seed")),ignore_index=True)
    files = vec.groupby([*dims,"arm","file"]).mse.mean().to_frame()
    rng = np.random.default_rng(79266)
    report = []
    for k,g in files.groupby(level=dims):
        d = g.droplevel(dims)
        for first in ("motion",*ARMS):
            for second in ("frozen_selector","history_endpoint",*ARMS):
                if first==second:
                    continue
                r = pairs(d.xs(first,level="arm"),d.xs(second,level="arm"),"mse",rng)
                if r:
                    report.append(dict(zip(dims,k),arm=first,reference=second,**r))
    result = pd.DataFrame(report)
    result.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=digest(Path(__file__)),fit=receipts,seeds=seeds,actual_native_queries_conditioned_on_issued_point=True,
         new_native_denoises=0,new_confirmation_opened=0)
    rows = result.query('seed=="mean_seed" and checkpoint==480 and domain!="source" and arm=="motion" and reference in ("history_query","history_only")')
    print(rows[["domain","panel","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=(42,7,109))
    args = cli.parse_args()
    setup()
    run(args.seeds)
