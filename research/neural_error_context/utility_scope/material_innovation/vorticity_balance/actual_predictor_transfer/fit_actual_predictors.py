"""Fit shared and single predictor residual heads under a matched issuance protocol."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from actual_transfer_model import (ALTERNATIVES, ARMS, STEPS, ActualPredictorReadout, bundle, index_tensor, predict)
from data_band import MatchedWindows
from episode_model import UNIT
from fit_episode import strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt, verify
from fit_blend_increment import source_history
from fit_forecast_stress import direct, source_point
from fit_joint_risk import DUAL_RUN, HISTORY_FITS, NATIVE_FITS, ORDER, by_rate
from fit_response_reliability import assemble
from fit_two_forecasts import data_profile, history_profile
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from fit_residual_coordinates import DEPENDENCY, coefficients
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from paired_windows import paired_indices
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent


def input_bundle(panel, idx, archive, base, proxy, nets, coeffs, fold=None):
    h = history_profile(panel,idx,proxy)
    z = assemble(panel,idx,archive,base,proxy)
    xs = panel.data["x"][idx]
    meta = panel.data["rows"].iloc[idx]
    if fold is None:
        a, hist = direct(nets[0],z), direct(nets[1],h)
    else:
        proof = read_json(DUAL_RUN/"receipt.json")["fits"]
        a = source_point(z,meta,fold,nets[0],"measured")
        hist = source_history(h,meta,fold,DUAL_RUN,proof)
    p,m,d = data_profile(panel,idx,z,a,hist)
    rate = xs.new_tensor(meta.rate.to_numpy())
    return bundle(xs,rate,panel.data["refs"]["native"][idx],a,hist,p,m,d,
                  *(by_rate(meta,w) for w in coeffs))


def paired_program(meta, schedule):
    result = []
    for step, draw in enumerate(schedule):
        x = meta.iloc[draw]
        fast, slow = paired_indices(x)
        choices, other = [-1]*len(draw), [-1]*len(draw)
        for j, (a,b) in enumerate(zip(fast,slow)):
            choices[a] = choices[b] = (j+step)%3
            other[a] = other[b] = 1+(j+step)%2
        assert min(choices)>=0 and min(other)>=1
        result.append((draw,choices,other))
    return result


def candidates(arm, mix, endpoints, ix):
    if arm in ("inverse_only", "inverse_orth"):
        return torch.zeros_like(ix)
    if arm == "native_expert_only":
        return torch.ones_like(ix)
    if arm == "history_only":
        return 2*torch.ones_like(ix)
    choice = endpoints if arm.startswith("endpoint") else mix
    return index_tensor(choice,ix.device)


def check(p, target, meta):
    a,b = paired_indices(meta)
    assert torch.equal(target[a,:,1::2],target[b,:,:10])
    assert torch.equal(p.past[a],p.past[b])
    u = p.direction[:3].double()
    r = target[:3] - p.centers[:3,0]
    from two_forecast_operator import orthogonal
    q = orthogonal(r.double(),u)
    h = orthogonal((target[:3] - p.centers[:3,2]).double(),u)
    torch.testing.assert_close(q,h,rtol=3e-5,atol=3e-7)
    nan = lambda z: torch.full_like(z,torch.nan)
    control = replace(p,native=nan(p.native),direction=nan(p.direction))
    fixed = torch.arange(3,device=p.native.device)
    for x,y in zip(p.reading(fixed,2,"history_only"),control.reading(fixed,2,"history_only")):
        assert torch.equal(x,y)
    s,t = p.sound[:,12:],p.movement[:,12:]
    torch.testing.assert_close(s,t,rtol=3e-5,atol=3e-6)


def fit(path, data, y, program, hold, arm, seed, definition, smoke):
    if not smoke and (path/"receipt.json").exists():
        assert verify(path)["definition"]==definition
        return
    torch.manual_seed(seed)
    model = ActualPredictorReadout().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    history, validation = [], []
    start = perf_counter()
    visits = torch.zeros(5,device=y.device,dtype=torch.long)
    for step,(indices,mix,other) in enumerate(program,1):
        ix = index_tensor(indices,y.device)
        center = candidates(arm,mix,other,ix)
        visits += torch.bincount(center,minlength=5)
        fields = data.reading(ix,center,arm)
        point, delta, state = model(*fields,arm)
        truth = (point-y[ix]).square()
        opt.zero_grad(set_to_none=True)
        (truth.mean()/UNIT**2).backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(),.8)
        groups = (model.query[0],model.past[0],model.join[0],model.readout)
        grad = [m.weight.grad.norm() for m in groups]
        if step==1:
            assert torch.equal(point,fields[3]) and grad[-1]>0
        if step==2:
            assert all(x>0 for x in grad)
        opt.step()
        row = (truth.mean(),truth[:,:,0].mean(),truth[:,:,:5].mean(),truth[:,:,-5:].mean(),
               delta.square().mean(),state.var(),norm,*grad)
        history.append([step,perf_counter()-start,*torch.stack(row).detach().cpu().tolist()])
        if step in STEPS and not smoke:
            path.mkdir(exist_ok=True,parents=True)
            torch.save(model.state_dict(),path/f"step{step}.pt")
            center = 2 if arm=="history_only" else 0
            for p,x in hold:
                energy = (predict(model,x,center,arm)[0] - p.data["y"]).square().mean((1,3,4))
                lead = pd.DataFrame(energy.cpu().numpy()).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                validation.append([step,p.scope,lead.mean(),lead.iloc[0],lead.iloc[:5].mean(),lead.iloc[-5:].mean()])
    frame = pd.DataFrame(history,columns=("step","seconds","mse","first","early5","late5",
                                        "action_energy","state_variance","gradient","query_grad",
                                        "support_grad","mixer_grad","head_grad"))
    assert np.isfinite(frame.to_numpy()).all()
    if not smoke:
        frame.to_csv(path/"train.csv",index=False)
        pd.DataFrame(validation,columns=("step","scope","mse","first","early5","late5")).to_csv(
            path/"validation.csv",index=False
        )
        save_receipt(path,"receipt.json",definition=definition,arm=arm,updates=len(program),
                     visits=dict(zip(ALTERNATIVES,visits.tolist())),parameters=sum(p.numel() for p in model.parameters()),
                     new_native_denoises=0,new_confirmation_opened=0)


def restore(path,step):
    w = path/f"step{step}.pt"
    assert sha_file(w)==read_json(path/"receipt.json")["products"][w.name]
    model = ActualPredictorReadout().cuda().eval()
    model.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
    return model


def measure_response(meta, arm, fold, seed, scope, output, x):
    da, dh = output[1][1], output[2][1]
    step = dh-da
    inner = (step*x.direction).mean((1,2,3,4))
    norm = x.direction.square().mean((1,2,3,4)).clamp_min(1e-12)
    shape = step.square().mean((1,2,3,4))
    changed = (output[2][0]-output[1][0]).square().mean((1,2,3,4))
    info = torch.stack((-inner/norm,shape/norm,changed/norm),dim=1).tolist()
    return [dict(**row,scope=scope,seed=seed,fold=fold,arm=arm,
                 cancellation=k[0],correction_displacement=k[1],issued_displacement=k[2])
            for row,k in zip(meta[["file","group","boundary","rate"]].to_dict("records"),info)]


def run(seed,budget,smoke):
    bank,archive = MatchedWindows(),HiddenArchive()
    root = ROOT/"fits"/f"{seed}_{budget}"
    definition = root/"definition.json"
    names = ("PROTOCOL.md","actual_transfer_model.py","fit_actual_predictors.py")
    identity = dict(native=sha_file(RECORD/"receipt.json"),source=bank.provenance,
                    files={k:sha_file(ROOT/k) for k in names},
                    dependencies={str(k.relative_to(ROOT.parent)):sha_file(k/"receipt.json")
                                  for k in (ORDER,DUAL_RUN,HISTORY_FITS,NATIVE_FITS,DEPENDENCY)},
                    seed=seed,budget=budget,arms=list(ARMS),alternatives=list(ALTERNATIVES))
    if not smoke:
        root.mkdir(exist_ok=True,parents=True)
        if not definition.exists():
            write(definition,identity)
        assert read_json(definition)==identity
    stages = {k:[] for k in ALTERNATIVES}
    gains, response, fits = [], [], {}
    for fold in range(len(FOLDS)):
        a,_,targets,matched,_,cutoff,*_ = bank.fold(fold)
        base,proxy = strategy("measured",fold,42,cutoff)
        endpoints = [load(p/str(fold)/"pair_mse",960) for p in (NATIVE_FITS,HISTORY_FITS)]
        inv = coefficients(fold)
        ids = matched_ids(matched,len(a.data["rows"]))["measured"]
        data = input_bundle(a,ids,archive,base,proxy,endpoints,inv,fold)
        meta = a.data["rows"].iloc[ids]
        y = a.data["y"][ids]
        check(data,y,meta)
        order = read_json(ORDER/str(fold)/"direct_moment"/"order.json")
        assert len(order)==480
        total = paired_program(meta,(order+order)[:budget])
        if smoke:
            for arm in ARMS:
                fit(root,data,y,total[:6],[],arm,seed,None,True)
            print("All matched arms use the issued add-back and have live gradients; projection invariant checked",flush=True)
            return
        write(root/f"order_{fold}.json",total)
        seen = set(tensor_keys(a.data["x"][ids]))
        held = []
        for p in targets:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            d = input_bundle(p,slice(None),archive,base,proxy,endpoints,inv)
            held.append((p,d))
            for j,k in enumerate(ALTERNATIVES):
                records(stages[k],p,fold,"frozen",0,seed,d.centers[:,j].cpu())
        for arm in ARMS:
            path = root/str(fold)/arm
            fit(path,data,y,total,held,arm,seed,sha_file(definition),False)
            fits[f"{fold}/{arm}"] = sha_file(path/"receipt.json")
            for step in (s for s in STEPS if s<=budget):
                model = restore(path,step)
                for p,d in held:
                    indices = (2,) if arm=="history_only" else (
                        (0,) if step!=budget else range(len(ALTERNATIVES))
                    )
                    value = {}
                    for j in indices:
                        point,delta = predict(model,d,j,arm)
                        value[j] = (point,delta)
                        records(stages[ALTERNATIVES[j]],p,fold,arm,step,seed,point.cpu())
                        if step==budget:
                            signed_rows(gains,p,arm,ALTERNATIVES[j],fold,seed,step,point.cpu(),delta.cpu())
                    if step==budget and 1 in value:
                        response.extend(measure_response(p.data["rows"],arm,fold,seed,p.scope,value,d))
            print(f"Fold {fold} {arm}: actual predictor training complete.",flush=True)
    args = ["scope","file","boundary","rate","arm","checkpoint","seed"]
    for name, q in stages.items():
        arr = with_columns(pd.DataFrame(q))
        assert not arr.duplicated(args+["lead"]).any() and arr.groupby(args).lead.nunique().eq(20).all()
        arr.to_csv(root/f"{name}_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(gains).to_csv(root/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(response).to_csv(root/"anchor_response.csv.gz",index=False,compression=GZIP)
    save_receipt(root,"receipt.json",definition=sha_file(definition),fits=fits,updates=len(fits)*budget,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    cli.add_argument("--steps",type=int,choices=STEPS,default=480)
    cli.add_argument("--smoke",action="store_true")
    a = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run(a.seed,a.steps,a.smoke)
