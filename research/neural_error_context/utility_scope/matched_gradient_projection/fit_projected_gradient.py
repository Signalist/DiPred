"""Train the same mixed residual head with norm-controlled two-task projection."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from fit_blend import draws
from fit_dynamic import setup
from fit_mixed_piv import OUT as MIXED, STEPS, base_meta, dosage, numeric_model, subset, union, weights
from fit_phase import GZIP, save, trusted
from fit_split_state import prepare
from issue_anchor import data
from kinematics_data import digest
from piv_bridge import SPLITS, loaded_bridge
from split_field_net import StateCorrector
from split_state_data import assemble

HERE = Path(__file__).resolve().parent
OUT = HERE / "fits"
SEED, ARM = 42, "one_native"

sys.path.insert(0,str(HERE.parent/"mixed_risk_scale"))
from fit_risk_scale import records


def project(numeric, measured):
    a, b = (torch.cat([v.flatten() for v in group]) for group in (numeric, measured))
    aa, bb, ab = a.dot(a), b.dot(b), a.dot(b)
    raw = a+b
    clause = ab.clamp(max=0)
    projected = raw - clause*a/aa.clamp_min(1e-30) - clause*b/bb.clamp_min(1e-30)
    ordinary, after = raw.norm(), projected.norm()
    out = torch.where(after>0, projected*(ordinary/after.clamp_min(1e-30)), raw)
    residual = (ordinary-out.norm()).abs()
    cosine = ab/(aa*bb).clamp_min(1e-30).sqrt()
    return out, (cosine, ordinary, after, residual, aa.sqrt(), bb.sqrt())


def fit(p, y, weights_, schedule, folder, ticket):
    if (folder/"receipt.json").is_file():
        assert trusted(folder,"train.csv")["definition"]==ticket
        return
    folder.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    net=StateCorrector().cuda()
    params=tuple(net.parameters())
    opt=torch.optim.AdamW(params,lr=.0008,weight_decay=.001)
    report=[]
    start=perf_counter()
    for step,batch in enumerate(schedule,1):
        ids=torch.as_tensor(batch,device=y.device)
        point,d,z=net(p,ids,ARM)
        error=(point-y[ids]).square().mean((1,3,4))
        risk=error.mean(1)/weights_[ids]
        observed,numerical=risk[:2].sum()/8,risk[2:].sum()/8
        opt.zero_grad(set_to_none=True)
        g_n=torch.autograd.grad(numerical,params,retain_graph=True)
        if step==1:
            merged=torch.autograd.grad(risk.mean(),params,retain_graph=True)
            assert torch.equal(point,p.centre[ids])
        g_m=torch.autograd.grad(observed,params)
        if step==1:
            for n,m,ref in zip(g_n,g_m,merged):
                torch.testing.assert_close(n+m,ref,rtol=2e-5,atol=2e-7)
        vector, trace=project(g_n,g_m)
        for v,g in zip(params,vector.split([v.numel() for v in params])):
            v.grad=g.view_as(v)
        clipped=torch.nn.utils.clip_grad_norm_(params,.8)
        in_grad,query_grad,state_grad=(l.weight.grad.norm() for l in
                                      (net.observed[0],net.encoder[0],net.transition))
        if step==2:
            assert min(in_grad.item(),query_grad.item(),state_grad.item())>0
        opt.step()
        masks=(risk.mean(),error.mean(),error[:,0].mean(),error[:,:5].mean(),error[:,-5:].mean(),
               d.square().mean(),z.var(unbiased=False),clipped,in_grad,query_grad,state_grad,*trace)
        report.append([step,perf_counter()-start,*torch.stack(masks).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(net.state_dict(),folder/f"step{step}.pt")
    fields=("step","seconds","weighted_loss","mse","first","early5","late5","increment_energy","state_variance",
            "grad_norm","initial_gradient","query_gradient","state_gradient","cosine","ordinary_norm",
            "projected_norm","norm_matching_error","numeric_grad_norm","measured_grad_norm")
    log=pd.DataFrame(report,columns=fields)
    assert np.isfinite(log.to_numpy()).all()
    np.testing.assert_allclose(log.grad_norm,log.ordinary_norm,rtol=2e-6,atol=2e-7)
    log.to_csv(folder/"train.csv",index=False)
    save(folder,definition=ticket,updates=len(schedule),parameters=sum(v.numel() for v in params),
         training_negative_dot_steps=int(log.cosine.lt(0).sum()),new_native_denoises=0,new_confirmation_opened=0)


def run(r,x,stamp,fold):
    prior=MIXED/str(SEED)/str(fold)
    trusted(prior,"substitutions.csv.gz")
    old=json.loads((prior/"definition.json").read_text())
    p,y,w,norms,eligible,views,source=prepare(r,x,stamp,fold)
    m,q,truth,_,bridge=loaded_bridge(fold)
    groups=SPLITS[fold]
    allowed=np.flatnonzero(m.panel.eq("source_new")&~m.group.isin(groups))
    schedule=np.concatenate([draws(r,eligible,a) for a in (SEED,SEED+159,SEED+160)])
    mixed,donors=dosage(r,m,allowed,schedule,SEED)
    matched=pd.read_csv(prior/"substitutions.csv.gz")
    assert np.array_equal(matched[["measured_i","measured_j"]].to_numpy(),donors)
    assert np.array_equal(matched[["numeric_i","numeric_j"]].to_numpy(),schedule[:,:2])
    instructions=mixed["full"]
    assert (instructions[:,:2]>=len(r)).all() and (instructions[:,2:]<len(r)).all()
    observed,risk=weights(m,q,truth,allowed)
    assert norms==old["norms"]["numeric"] and risk==old["norms"]["measured"]
    folder=OUT/str(fold)
    folder.mkdir(exist_ok=True,parents=True)
    spec=folder/"definition.json"
    write(spec,dict(code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.md"),
                    seed=SEED,fold=fold,source_data=stamp,numeric_sources=source,measured_bridge=bridge,
                    previous=digest(prior/"receipt.json"),schedule=digest(prior/"substitutions.csv.gz")))
    fit(union(p,q),torch.cat((y,truth)),torch.cat((w,observed)),instructions,folder/"projected",digest(spec))
    print(fold,"trained",flush=True)
    models=dict(projected_gradient=folder/"projected",domain_risk=prior/"full"/ARM,numeric_only=numeric_model(SEED,fold,ARM))
    for scope,meta,raw,book,j,_ in views:
        if scope=="source_released":
            u,_=assemble(meta,raw,book,j,stamp,fold,scope)
            records(folder,scope,meta.iloc[j],u,raw["y"][j],models)
    panel="measured_expanded" if fold==3 else "measured_original"
    chosen=np.flatnonzero(m.panel.eq(panel)&m.group.isin(groups))
    records(folder,panel,base_meta(m.iloc[chosen]),subset(q,chosen),truth[chosen],models)
    save(folder,definition=digest(spec),updates=len(schedule),matched_mixed_budget=True,new_native_denoises=0,
         new_confirmation_opened=0)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--folds",nargs="+",type=int,choices=range(4),default=list(range(4)))
    opts=a.parse_args()
    setup()
    rows,raw,stamp=data("source")
    for fold in opts.folds:
        run(rows,raw,stamp,fold)
