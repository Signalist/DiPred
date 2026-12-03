"""Read physical-frame contributions from a frozen four-stage DiPred decoder."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import groups
from .full_residual_train import atomic_save
from .local_pulse_credit import Trajectory
from .reflected_residual_training import Reference
from .score_patch_coefficients import as_matrix
from .signed_field_recurrence import UNIT
from .single_window_condition_transport import TAG as PRIOR, load_condition, roles
from .single_window_frozen_observer import TAG as HISTORY, state_scores
from .single_window_patch_transport import MODES, PATCHES
from .single_window_residual import BATCH, CHECK_EVERY, FRAMES, STEPS, checkpoint, measures, origins
from .single_window_residual import stratum_weights, summarize
from .single_window_ridge_state import TAG as RIDGE, reconstruction
from .single_window_supervised_state import TAG as MATCH, WIDE, count
from .train_signed_field import R

TAG = "single_window_stage_observer"
ARMS = {"decoder_direct": "decoder", "decoder_recurrent": "decoder",
        "visible_direct": "visible", "stage_output": "clean", "decoder_shifted": "shifted"}
BASE = "flow_current"
MAIN = "decoder_direct"
REFERENCES = (BASE, "frame_spatial", "observer_direct", "simple", "wide_simple", "no_corrector", WIDE)
EDITS = ("decoder_edited_shift", "recurrent_as_current")
PAIRS = tuple((MAIN, b) for b in (*[a for a in ARMS if a!=MAIN], "decoder_edited_shift", *REFERENCES))
PAIRS += (("decoder_recurrent","recurrent_as_current"), ("decoder_recurrent",BASE), ("decoder_recurrent",WIDE))
PAIRS += (("visible_direct",BASE), ("stage_output",BASE))
AUX_WEIGHT = .125
WIDTH = 10*MODES+3


def project(field, basis):
    return as_matrix(field).transpose(2,3) @ basis


def lag(window, history, n):
    return torch.cat((history[:,:,-n:],window[:,:,:-n]),dim=2)


@torch.inference_mode()
def trajectory_features(native, prior, history, *, verify=False):
    backbone=native.net.net
    stages=[]
    basis=prior.low

    def observe(layer,args,prediction):
        if not stages:
            stages.append(None)
            return
        x=args[0]
        half=x.shape[1]//2
        response=F.conv2d(x[:,:half],layer.weight[:,:half].contiguous(),padding=layer.padding)
        if verify:
            counterpart=F.conv2d(x[:,half:],layer.weight[:,half:].contiguous(),layer.bias,padding=layer.padding)
            torch.testing.assert_close(response+counterpart,prediction,atol=1.e-5,rtol=1.e-5)
        full=prediction.unflatten(1,(2,FRAMES))
        contrast=(2*response-prediction).unflatten(1,(2,FRAMES))
        stages.append((project(full,basis),project(contrast,basis)))

    handle=backbone.out.register_forward_hook(observe)
    try:
        with Trajectory(native) as trace:
            raw,_=trace.issue(Reference(None),None,history,0)
        assert trace.calls==4*len(history) and trace.stages==[99,66,33,0]
    finally:
        handle.remove()
    assert len(stages)==4 and stages[0] is None
    h=(history-native.mean)/native.std
    b=(raw-native.mean)/native.std
    now=project(b,basis)
    native_lag=project(b-lag(b,h,4),basis)
    last=project(h[:,:,-1:].expand_as(b),basis)
    direct=prior.correction(native,history,raw)
    base=project(direct/UNIT,basis)
    y,x=torch.meshgrid(torch.linspace(-1,1,8,device=b.device),torch.linspace(-1,1,16,device=b.device),indexing="ij")
    xy=torch.stack((x.flatten(),y.flatten()),dim=1)[None,None].expand(len(b),FRAMES,-1,-1)
    time=torch.linspace(-1,1,FRAMES,device=b.device)[None,:,None,None].expand(len(b),-1,PATCHES,-1)
    common=torch.cat((now,native_lag,last,base,xy,time),dim=-1)
    ordered=torch.cat([field for slot in stages[1:] for field in slot],dim=-1)
    shifted=torch.cat([field.roll(5,dims=1) for slot in stages[1:-1] for field in slot]+list(stages[-1]),dim=-1)
    clean=[]
    for full,_ in stages[1:]:
        previous=torch.cat((project(h[:,:,-4:],basis),full[:,:-4]),dim=1)
        clean.extend((full,full-previous))
    observed=project(h,basis)
    visible=[now,project(lag(b,h,1),basis),project(lag(b,h,4),basis),observed,
             project(h-h.roll(1,dims=2),basis),project(h-h.roll(4,dims=2),basis)]
    return raw,direct,dict(common=common,decoder=ordered,shifted=shifted,clean=torch.cat(clean,dim=-1),
                        visible=torch.cat(visible,dim=-1)),trace.calls


class StageObserver(nn.Module):
    def __init__(self,arm,prior):
        super().__init__()
        self.arm=arm
        self.prior=prior.eval().requires_grad_(False)
        self.encoder=nn.Sequential(nn.Linear(WIDTH,MODES),nn.SiLU(),nn.Linear(MODES,MODES))
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)
        self.transition=nn.Parameter(torch.zeros_like(prior.stencil))
        self.register_buffer("center",torch.zeros(WIDTH))
        self.register_buffer("scale",torch.ones(WIDTH))

    def state(self, proposal, recurrence):
        kernel=(.85*self.transition/(1.+self.transition.abs().sum(dim=1,keepdim=True))).repeat(2,1)
        if not recurrence:
            tail=proposal[:,1:].contiguous()
            update=self.prior.propagate(tail.flatten(0,1),kernel,False).reshape_as(tail)
            return torch.cat((proposal[:,:1],tail+update),dim=1)
        trajectory=[proposal[:,0]]
        for next_frame in proposal.unbind(dim=1)[1:]:
            trajectory.append(next_frame+self.prior.propagate(trajectory[-1],kernel,False))
        return torch.stack(trajectory,dim=1)

    def forward(self,common,slots,*,force_current=False):
        x=(torch.cat((common,slots),dim=-1)-self.center)/self.scale
        value=self.encoder(x).transpose(2,3)
        state=self.state(value,self.arm=="decoder_recurrent" and not force_current)
        state=state-state.mean(dim=1,keepdim=True)
        return reconstruction(state.transpose(2,3) @ self.prior.low.T),state


def load_stage(arm,seed):
    value=torch.load(checkpoint(arm,seed,TAG),map_location="cpu")
    assert (value["arm"],value["seed"],value["backbone"])==(arm,seed,sha(CHECKPOINT))
    net=StageObserver(arm,load_condition(BASE))
    missing,unexpected=net.load_state_dict(value["observer"],strict=False)
    assert not unexpected and all(k.startswith("prior.") for k in missing)
    return net.cuda().eval().requires_grad_(False)


@torch.inference_mode()
def collect(native,prior,dataset,cases):
    chunks,calls=[],0
    for batch in groups(cases,BATCH):
        measured=dataset.load(batch,FRAMES)
        raw,base,features,used=trajectory_features(native,prior,measured[:,:,:FRAMES].contiguous(),
                                                 verify=not chunks)
        target=(measured[:,:,FRAMES:]-raw-base)/UNIT
        low=project(target,prior.low).transpose(2,3)
        chunks.append(dict(**features,y=measured[:,:,FRAMES:].cpu(),target=target.cpu(),base=(raw+base).cpu(),
                           low=(low-low.mean(dim=1,keepdim=True)).cpu()))
        for arm in features:
            chunks[-1][arm]=chunks[-1][arm].cpu()
        calls+=used
    assert calls==4*len(cases)
    return {name:torch.cat([d[name] for d in chunks]) for name in chunks[0]},calls


@torch.inference_mode()
def validation(net,data,weights):
    pairs=[]
    for i in range(0,len(data["target"]),BATCH):
        ids=slice(i,i+BATCH)
        estimate,state=net(data["common"][ids],data[ARMS[net.arm]][ids])
        error=(estimate-data["target"][ids]).square().mean(dim=(1,2,3,4))
        low=(state-data["low"][ids]).square().mean(dim=(1,2,3))
        pairs.append(torch.stack((error,low),dim=1))
    return weights @ torch.cat(pairs).cpu().numpy()


def train(prior,panels,seeds):
    fit_rows,fit=panels["fit"]
    held_rows,held=panels["source_selection"]
    fit={k:v.cuda() for k,v in fit.items() if k not in ("y","base")}
    held={k:v.cuda() for k,v in held.items() if k not in ("y","base")}
    probs,weights=stratum_weights(fit_rows),stratum_weights(held_rows)
    moments={mode:(fit[mode].mean(dim=(0,1,2)),fit[mode].std(dim=(0,1,2),unbiased=False).clamp_min(1.e-4))
             for mode in ("common",*set(ARMS.values()))}
    for seed in seeds:
        batches=torch.as_tensor(np.random.default_rng(seed).choice(len(fit_rows),(STEPS,BATCH),p=probs),device="cuda")
        for arm,mode in ARMS.items():
            torch.manual_seed(seed)
            net=StageObserver(arm,prior).cuda()
            trained=[p for p in net.parameters() if p.requires_grad]
            assert count(net)==7136 and sum(p.numel() for p in trained)==764
            net.center.copy_(torch.cat((moments["common"][0],moments[mode][0])))
            net.scale.copy_(torch.cat((moments["common"][1],moments[mode][1])))
            optim=torch.optim.AdamW(trained,lr=.0018,weight_decay=1.e-4)
            decay=torch.optim.lr_scheduler.CosineAnnealingLR(optim,STEPS,eta_min=.00012)
            curve=[]
            for step in range(STEPS+1):
                if step:
                    indices=batches[step-1]
                    optim.zero_grad(set_to_none=True)
                    correction,state=net(fit["common"][indices],fit[mode][indices])
                    low=state-fit["low"][indices]
                    error=(correction-fit["target"][indices]).square().mean()
                    loss=error+AUX_WEIGHT*(low.square().mean()+low.diff(dim=1).square().mean())
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trained,2.)
                    optim.step()
                    decay.step()
                if step%CHECK_EVERY==0:
                    full,low=validation(net,held,weights)
                    if not curve or full < min(x["held_mse"] for x in curve):
                        state={k:v for k,v in net.state_dict().items() if not k.startswith("prior.")}
                        atomic_save(dict(seed=seed,arm=arm,steps=step,backbone=sha(CHECKPOINT),observer=state),
                                    checkpoint(arm,seed,TAG))
                    curve.append(dict(step=step,held_mse=full,held_low_mse=low))
            results=pd.DataFrame(curve)
            results.to_csv(R/f"{TAG}_{arm}_{seed}_curve.csv",index=False)
            print(arm,seed,curve[int(results.held_mse.argmin())],flush=True)


@torch.inference_mode()
def predictions(models,base,features):
    estimates={arm:net(features["common"],features[ARMS[arm]])[0] for arm,net in models.items()}
    estimates["decoder_edited_shift"]=models[MAIN](features["common"],features["shifted"])[0]
    estimates["recurrent_as_current"]=models["decoder_recurrent"](
        features["common"],features["decoder"],force_current=True)[0]
    return {BASE:base, **{arm:base+UNIT*field for arm,field in estimates.items()}}


@torch.inference_mode()
def score(native,prior,panels,seeds,live_h):
    rows,states=[],[]
    live_b,live_base,live_features,calls=trajectory_features(native,prior,live_h,verify=True)
    replay=0.
    for seed in seeds:
        nets={arm:load_stage(arm,seed) for arm in ARMS}
        for cohort,(cases,data) in panels.items():
            features={k:v.cuda() for k,v in data.items() if k not in ("target","y","base","low")}
            base,y=data["base"].cuda(),data["y"].cuda()
            for i in range(0,len(y),BATCH):
                indices=slice(i,i+BATCH)
                fields={k:v[indices] for k,v in features.items()}
                forecasts=predictions(nets,base[indices],fields)
                for arm,forecast in forecasts.items():
                    metrics=measures(forecast,y[indices])
                    low=state_scores(forecast,y[indices],prior.low)
                    for j,case in enumerate(cases[indices]):
                        key=dict(dataset=cohort,seed=seed,origin=case["start"],file=case["file"],condition=case["re"],arm=arm)
                        rows.append(dict(**key,**{k:v[j].item() for k,v in metrics.items()}))
                        states.append(dict(**key,**{k:v[j].item() for k,v in low.items()}))
                if cohort=="development" and i==0:
                    observed=predictions(nets,live_b+live_base,live_features)[MAIN]
                    torch.testing.assert_close(observed,forecasts[MAIN],atol=1.e-7,rtol=0.)
                    replay=max(replay,(observed-forecasts[MAIN]).abs().max().item())
    return pd.DataFrame(rows),pd.DataFrame(states),replay,calls


def run(seeds):
    native,prior=Native(),load_condition(BASE)
    source=R/f"{PRIOR}_verification.json"
    prior_weight=checkpoint(BASE,0,PRIOR)
    assert json.loads(source.read_text())["weights"][BASE]==sha(prior_weight)
    registry=json.loads((R/f"{RIDGE}_verification.json").read_text())
    panels,calls={},{}
    for name,(dataset,n) in roles().items():
        cases=origins(dataset,n)
        assert [[r["file"],r["start"]] for r in cases]==registry["starts"][name]
        if name=="development":
            live_h=dataset.load(cases[:BATCH],FRAMES)[:,:,:FRAMES].contiguous()
        data,calls[name]=collect(native,prior,dataset,cases)
        panels[name]=cases,data
        print(name,len(cases),calls[name],flush=True)
    train(prior,panels,seeds)
    del panels["fit"]
    current,low,replay,extra=score(native,prior,panels,seeds,live_h)
    old=R/f"{HISTORY}_windows.csv.gz"
    verified=R/f"{HISTORY}_verification.json"
    assert sha(old)==json.loads(verified.read_text())["output"]
    references=pd.read_csv(old).query("arm in @REFERENCES and arm != @BASE")
    path,low_path=(R/f"{TAG}_{suffix}.csv.gz" for suffix in ("windows","low_windows"))
    full=pd.concat((current,references),ignore_index=True)
    full.to_csv(path,index=False)
    low.to_csv(low_path,index=False)
    comparison=summarize(full,PAIRS)
    comparison.to_csv(R/f"{TAG}_paired.csv",index=False)
    low_pairs=tuple((a,b) for a,b in PAIRS if b in (*ARMS,BASE,*EDITS))
    summarize(low,low_pairs).to_csv(R/f"{TAG}_low_paired.csv",index=False)
    (R/f"{TAG}_verification.json").write_text(json.dumps(
        dict(code=sha(Path(__file__)),backbone=sha(CHECKPOINT),protocol=sha(PROTOCOL),frames=FRAMES,
             calls=calls,replay_calls=extra,replay_max_error=replay,steps=STEPS,batch=BATCH,
             prior=sha(prior_weight),reference=sha(verified),parameters=7136,learned_parameters=764,
             output=sha(path),low_output=sha(low_path),
             weights={str(seed):{arm:sha(checkpoint(arm,seed,TAG)) for arm in ARMS} for seed in seeds}),
        indent=2)+"\n")
    print(comparison.query('metric in ["mse","lag4"]').round(5).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",default=(42,7))
    run(parser.parse_args().seeds)
