"""Train matched observed-phase states and issue on the frozen 20-frame protocol."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from calibration_data import held_archive, held_fold, source, source_fold
from differential_data import Support
from fit_dynamic import setup
from fit_mixed_piv import base_meta
from fit_phase import GZIP, output_rows, save, trusted
from piv_bridge import SPLITS, common, loaded_bridge
from refinement_net import build
from ridge_field_refinement import choose, forecast, moments
from stage_refinement_fields import filestamp, trusted_bank

from phase_basis import basis, coordinates, descriptors, reconstruct, rms
from phase_state import ARMS, STEPS, PhaseState, spatial_jacobian, support_response
from run_phase import HERE, SEEDS, inputs, locked

OUT = HERE/"state"


@torch.no_grad()
def packet(p,x,n,delta,factor,scalar,helper,truth=None,units=1.):
    phase,d,raw,ref = inputs(p,x,n,delta,factor,scalar,units)
    scale = p.scale/units
    scale_t = scale.flatten()[:,None,None]
    q = basis(phase["aligned"],d,raw,"aligned")
    target = ref["two_band_scale"]
    obs = {a:z.clone() for a,z in support_response(x,helper).items()}
    features = dict(q=q,observed=obs,instant=descriptors(p,"unsigned"),
                    jac=spatial_jacobian(q,phase["aligned"],scale),cap=rms(raw)/scale_t.squeeze(-1),
                    scale=scale_t,base=target)
    if truth is None:
        return features
    error = truth.to(target.device)-target
    features["response"] = coordinates(q,error)/scale_t
    features["mse0"] = rms(error).square()
    return features


def take(p,arm,i):
    return p["observed"][arm][i],p["instant"][i],p["jac"][i],p["cap"][i]


def risk(a,pack,take_ids):
    d,e,s = (pack[k][take_ids] for k in ("mse0","response","scale"))
    return d+(a.square()-2*a*e).sum(-1)*s.squeeze(-1).square()


def draws(rows,seed):
    rng = np.random.default_rng(seed)
    groups = [x.index.to_numpy() for _,x in rows.groupby("file")]
    return [[rng.choice(groups[k]) for k in rng.integers(0,len(groups),size=8)] for _ in range(STEPS[-1])]


def fit(arm,train,rows,y,seed,root):
    torch.manual_seed(seed)
    net = PhaseState(train["instant"].shape[-1]).cuda()
    device = train["instant"].device
    all_ids = torch.arange(len(rows),device=device)
    factor = float(train["mse0"].mean().clamp_min(1e-12))
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.003)
    with torch.no_grad():
        z,_ = net(*take(train,arm,all_ids))
        assert torch.count_nonzero(z)==0
        torch.testing.assert_close(risk(z,train,all_ids),train["mse0"])
    out, logs = {},[]
    for step, ids in enumerate(draws(rows,seed),start=1):
        i = torch.as_tensor(ids,device=device)
        opt.zero_grad(set_to_none=True)
        z,state = net(*take(train,arm,i))
        lead = risk(z,train,i)
        ((lead.mean())/factor).backward()
        grad = nnorm(net)
        hgrad = nnorm(net.support)
        if step==2:
            assert grad>0 and hgrad>0
        energy = (z*train["scale"][i]).square().sum(-1)
        if step in (2,180):
            with torch.no_grad():
                d = reconstruct(train["q"][i],z*train["scale"][i],train["base"][i])
                physical = rms(train["base"][i]+d-y[i]).square()
                torch.testing.assert_close(lead,physical,rtol=2e-4,atol=5e-9)
        logs.append(dict(update=step,mse=float(lead.mean().detach()),first=float(lead[:,0].mean().detach()),
                         early=float(lead[:,:5].mean().detach()),late=float(lead[:,-5:].mean().detach()),
                         correction_energy=float(energy.mean().detach()),state_variance=float(state.detach()),
                         gradient_norm=grad,support_gradient_norm=hgrad))
        opt.step()
        if step in STEPS:
            out[step] = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    path = root/arm
    path.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(logs).to_csv(path/"train.csv",index=False)
    for step, model in out.items():
        torch.save(model,path/f"step{step}.pt")
    save(path,arm=arm,seed=seed,updates=STEPS[-1],parameters=sum(w.numel() for w in net.parameters()),
         source_originals=rows.file.nunique(),source_windows=len(rows),
         new_native_denoises=0,new_confirmation_opened=0)
    return out


def nnorm(net):
    gradients = [v.grad.detach().square().sum() for v in net.parameters() if v.grad is not None]
    return float(torch.stack(gradients).sum().sqrt())


@torch.inference_mode()
def predict(arm,features,model):
    net = PhaseState(features["instant"].shape[-1]).cuda()
    net.load_state_dict(model)
    i = torch.arange(len(features["q"]),device=features["q"].device)
    a,_ = net(*take(features,arm,i))
    d = reconstruct(features["q"],a*features["scale"],features["base"])
    return (features["base"]+d).cpu()


@torch.no_grad()
def source_data(seed,j,bank,factors,scalar,helper):
    m,p,y,ids = source_fold(j,seed)
    estimate = torch.empty_like(p.mean)
    record = moments(p,y,m)
    for g,r in m.groupby("group"):
        other = {f:v for f,v in record.items() if v["group"]!=g}
        w,_,_ = choose(other)
        i = r.index.to_numpy()
        estimate[i] = forecast(p,w)[i]-p.mean[i]
    x,n = (bank["raw"][k][ids].cuda() for k in ("x","native"))
    return m,y,packet(p,x,n,estimate,factors,scalar,helper,y)


def issue():
    from dataset_v5 import LOCAL

    setup()
    torch.set_num_threads(4)
    helper = Support()
    bank,_,_ = source()
    archive = held_archive()
    old,note = trusted_bank("poitiers_inputs")
    frozen,memo = trusted_bank("poitiers_predictions")
    raw = common(pd.DataFrame(dict(rate=[2]*len(old["rows"]))),old["raw"])
    assert old["rows"]==frozen["rows"] and not memo["read_future"]
    dest = LOCAL/"fixed_blend_residual"/"fixed_phase_state_poitiers.pt"
    f = note["scale"]
    prediction = {}
    for seed in SEEDS:
        for j in range(4):
            path = OUT/str(seed)/str(j)
            path.mkdir(exist_ok=True,parents=True)
            w,fac,scalar,id_ = locked(seed,j)
            train,y,u = source_data(seed,j,bank,fac,scalar,helper)
            models = {arm:fit(arm,u,train,y,seed,path) for arm in ARMS}
            scope,rows,p,truth,refs = held_fold(j,seed,archive)
            meta,*_ = loaded_bridge(j)
            i = np.flatnonzero(meta.panel.eq(scope)&meta.group.isin(SPLITS[j]))
            assert base_meta(meta.iloc[i]).input_sha256.tolist()==rows.input_sha256.tolist()
            held = packet(p,archive[2]["x"][i].cuda(),refs["native"].cuda(),forecast(p,w)-p.mean,fac,scalar,helper)
            results = []
            for arm in ARMS:
                for step in STEPS:
                    v = predict(arm,held,models[arm][step])
                    output_rows(results,rows,arm,step,seed,v,truth.cpu(),held["base"].cpu())
            output_rows(results,rows,"two_band_scale",180,seed,held["base"].cpu(),truth.cpu(),held["base"].cpu())
            frame = pd.DataFrame(results)
            original = HERE/"results"/str(seed)/str(j)
            trusted(original,"held_leads.csv.gz")
            fixed = pd.read_csv(original/"held_leads.csv.gz").query('arm=="two_band_scale"')
            x = frame.query('arm=="two_band_scale"').merge(fixed,on=["file","input_sha256","lead"],validate="one_to_one")
            assert len(x)==len(rows)*20
            np.testing.assert_allclose(x.mse_x,x.mse_y,rtol=4e-6,atol=3e-9)
            frame.to_csv(path/"held_leads.csv.gz",index=False,compression=GZIP)
            save(path,seed=seed,fold=j,scope=scope,source_groups=sorted(train.group.unique().astype(int).tolist()),
                 held_groups=sorted(map(int,SPLITS[j])),anchor=id_,source_files=sorted(train.file.unique()),
                 probes={arm:filestamp(path/arm/"receipt.json") for arm in ARMS},
                 code=filestamp(__file__),state_code=filestamp(HERE/"phase_state.py"),
                 new_native_denoises=0,new_confirmation_opened=0)
            if j==3:
                n=frozen["fields"]
                k=str(seed)
                p0=build(raw["x"],raw["signed"],np.full(len(old["rows"]),2),raw["native"],old["specialist"][k]*f,old["additive"][k]*f)
                d=n[f"{seed}/matched_ridge"].cuda()*f-p0.mean
                eval_=packet(p0,raw["x"].cuda(),raw["native"].cuda(),d,fac,scalar,helper,units=f)
                torch.testing.assert_close(eval_["base"].cpu(),n[f"{seed}/two_band_scale"],rtol=6e-6,atol=2e-7)
                prediction[k] = {f"{arm}/{step}":predict(arm,eval_,models[arm][step]) for arm in ARMS for step in STEPS}
            print(seed,j,scope,"state checkpoints issued",flush=True)
    tmp = dest.with_suffix(".part")
    torch.save(prediction,tmp)
    tmp.replace(dest)
    loc = OUT/"poitiers"
    loc.mkdir(exist_ok=True,parents=True)
    save(loc,bank=dest.name,bank_sha=filestamp(dest),labels_read=False,
         source_probation={str(s):filestamp(OUT/str(s)/"3"/"receipt.json") for s in SEEDS},
         new_native_denoises=0,new_confirmation_opened=0)


def score_old():
    from dataset_v5 import LOCAL
    from poitiers_refinement import old_data
    from score_external import measurements

    torch.set_num_threads(4)
    root = OUT/"poitiers"
    rec = json.loads((root/"receipt.json").read_text())
    path = LOCAL/"fixed_blend_residual"/rec["bank"]
    assert not rec["labels_read"] and filestamp(path)==rec["bank_sha"]
    p = torch.load(path,map_location="cpu",weights_only=True)
    old,truth_hash,future = old_data(True)
    rows = []
    for seed,values in p.items():
        for k,v in values.items():
            arm,step = k.split("/")
            stats = measurements(old["rows"],arm,int(seed),v,future["y"],future["mask"])
            rows.extend(dict(r,checkpoint=int(step)) for r in stats)
    frame = pd.DataFrame(rows)
    frame.to_csv(root/"held_leads.csv.gz",index=False,compression=GZIP)
    dest=root/"score"
    dest.mkdir(exist_ok=True,parents=True)
    save(dest,issue=filestamp(root/"receipt.json"),point_table=filestamp(root/"held_leads.csv.gz"),truth=truth_hash,
         new_native_denoises=0,new_confirmation_opened=0)
    print("Scored the frozen old Poitiers state outputs",flush=True)


if __name__=="__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("mode",choices=("issue","poitiers"))
    (issue if args.parse_args().mode=="issue" else score_old)()
