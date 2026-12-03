"""Learn an ordered-history residual observer with an otherwise fixed 20-frame readout."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .full_residual_train import atomic_save
from .local_pulse_credit import Trajectory
from .reflected_residual_training import Reference
from .score_patch_coefficients import as_matrix
from .signed_field_recurrence import UNIT
from .single_window_condition_transport import TAG as PRIOR, load_condition, roles
from .single_window_patch_transport import MODES, PATCHES
from .single_window_residual import BATCH, CHECK_EVERY, FRAMES, STEPS, checkpoint, collect, measures, origins
from .single_window_residual import stratum_weights, summarize
from .single_window_ridge_state import TAG as RIDGE, reconstruction
from .single_window_supervised_state import TAG as SIMPLE_TRAIN, WIDE, count
from .train_signed_field import R

TAG = "single_window_frozen_observer"
PRIMARY = "observer_recurrent"
DIRECT = "observer_direct"
ARMS = {PRIMARY: ("previous", False), DIRECT: ("current", False),
        "recurrent_misaligned": ("previous", True), "direct_misaligned": ("current", True)}
BASE = "flow_current"
EDITORS = {"observer_current": {"mode": "current"}, "observer_permuted": {"misaligned": True}}
REFERENCE = ("no_corrector", "simple", "wide_simple", "frame_spatial", BASE)
PAIRS = tuple((PRIMARY, b) for b in (*[a for a in ARMS if a!=PRIMARY], *EDITORS, *REFERENCE, WIDE))
PAIRS += tuple((DIRECT, b) for b in ("direct_misaligned", BASE, WIDE, "simple"))
LATENT = 6
AUX_WEIGHT = .125
PERMUTATION = tuple(torch.randperm(FRAMES, generator=torch.Generator().manual_seed(370)).tolist())


class FrozenObserver(nn.Module):
    def __init__(self, arm, prior):
        super().__init__()
        self.arm = arm
        self.prior = prior.eval().requires_grad_(False)
        width = 2*MODES+3
        self.query = nn.Linear(width, LATENT)
        self.key = nn.Linear(MODES+3, LATENT)
        self.value = nn.Linear(2*MODES, MODES)
        self.innovation = nn.Sequential(nn.Linear(width+2*MODES, MODES), nn.SiLU(), nn.Linear(MODES, MODES))
        nn.init.zeros_(self.innovation[-1].weight)
        nn.init.zeros_(self.innovation[-1].bias)
        self.transition = nn.Parameter(torch.zeros_like(prior.stencil))
        y,x = torch.meshgrid(torch.linspace(-1,1,8), torch.linspace(-1,1,16), indexing="ij")
        t = torch.linspace(-1,1,FRAMES)[:,None,None].expand(-1,PATCHES,1)
        spatial = torch.stack((x.flatten(),y.flatten()),dim=-1)[None].expand(FRAMES,-1,-1)
        self.register_buffer("coordinates",torch.cat((spatial,t),dim=-1),persistent=False)

    def inputs(self, native, history, raw):
        mean,std = native.mean,native.std
        h,b = (history-mean)/std,(raw-mean)/std
        native_previous = torch.cat((h[:,:,-4:],b[:,:,:-4]),dim=2)
        history_previous = torch.cat((h[:,:,:4],h[:,:,:-4]),dim=2)
        basis = self.prior.low
        now,change,measured,history_change = (
            as_matrix(field).transpose(2,3) @ basis for field in (b,b-native_previous,h,h-history_previous))
        time = self.coordinates[None].expand(len(h),-1,-1,-1)
        direct = self.prior.correction(native,history,raw)
        base = as_matrix(direct/UNIT).transpose(2,3) @ basis
        return (torch.cat((now,change,time),dim=-1), torch.cat((measured,time),dim=-1),
                torch.cat((measured,history_change),dim=-1), base, direct)

    def proposal(self, query, key, values, base, misaligned):
        q = self.query(query).transpose(1,2)
        k = self.key(key).transpose(1,2)
        v = self.value(values).transpose(1,2)
        if misaligned:
            v = v[:,:,PERMUTATION]
        weights = torch.softmax((q @ k.transpose(-1,-2))/math.sqrt(LATENT),dim=-1)
        seen = (weights @ v).transpose(1,2)
        return self.innovation(torch.cat((query,seen,base),dim=-1)).transpose(2,3)

    def evolve(self, proposal, mode):
        kernel = (.85*self.transition/(1.+self.transition.abs().sum(dim=1,keepdim=True))).repeat(2,1)
        if mode=="current":
            tail = proposal[:,1:].contiguous()
            mixed = self.prior.propagate(tail.flatten(0,1),kernel,False).reshape_as(tail)
            return torch.cat((proposal[:,:1],tail+mixed),dim=1)
        states = [proposal[:,0]]
        for frame in range(1,FRAMES):
            states.append(proposal[:,frame]+self.prior.propagate(states[-1],kernel,False))
        return torch.stack(states,dim=1)

    def observer(self, query, key, values, base, *, mode=None, misaligned=None):
        default_mode,default_alignment = ARMS[self.arm]
        z=self.proposal(query,key,values,base,default_alignment if misaligned is None else misaligned)
        z=self.evolve(z,default_mode if mode is None else mode)
        z=z-z.mean(dim=1,keepdim=True)
        return reconstruction(z.transpose(2,3) @ self.prior.low.T),z

    def correction(self, native, history, raw, **override):
        *fields,direct=self.inputs(native,history,raw)
        addition,_=self.observer(*fields,**override)
        return direct+UNIT*addition


def load_observer(arm,seed):
    value=torch.load(checkpoint(arm,seed,TAG),map_location="cpu")
    assert (value["arm"],value["seed"],value["backbone"]) == (arm,seed,sha(CHECKPOINT))
    net=FrozenObserver(arm,load_condition(BASE))
    missing,unexpected=net.load_state_dict(value["observer"],strict=False)
    assert not unexpected and all(k.startswith("prior.") for k in missing)
    return net.cuda().eval().requires_grad_(False)


@torch.no_grad()
def prepare_cache(net,native,fields):
    chunks=[]
    for h,b,y in fields.cuda().split(BATCH,dim=1):
        *inputs,base=net.inputs(native,h,b)
        truth=((y-b)-base)/UNIT
        state=(as_matrix(truth).transpose(2,3) @ net.prior.low).transpose(2,3)
        chunks.append((*inputs,truth,state-state.mean(dim=1,keepdim=True)))
    return tuple(torch.cat(values) for values in zip(*chunks))


@torch.inference_mode()
def loss_by_source(net,held,weights):
    entries=[]
    for *inputs,truth,state in zip(*(field.split(BATCH) for field in held)):
        z,latent=net.observer(*inputs)
        entries.append(torch.stack(((z-truth).square().mean((1,2,3,4)),
                                    (latent-state).square().mean((1,2,3))),dim=1))
    return weights @ torch.cat(entries).cpu().numpy()


def learn(native,panels,seeds):
    ref=load_condition(BASE)
    feature_net=FrozenObserver(PRIMARY,ref).cuda()
    rows,fields=panels["fit"]
    held_rows,held_fields=panels["source_selection"]
    cache=prepare_cache(feature_net,native,fields)
    held=prepare_cache(feature_net,native,held_fields)
    fit_weights,weights=stratum_weights(rows),stratum_weights(held_rows)
    for seed in seeds:
        order=torch.as_tensor(np.random.default_rng(seed).choice(len(rows),(STEPS,BATCH),p=fit_weights),device="cuda")
        for arm in ARMS:
            torch.manual_seed(seed)
            net=FrozenObserver(arm,ref).cuda()
            trainable=[p for p in net.parameters() if p.requires_grad]
            assert count(net)==7080 and sum(p.numel() for p in trainable)==708
            opt=torch.optim.AdamW(trainable,lr=.0018,weight_decay=1.e-4)
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00012)
            curve=[]
            for step in range(STEPS+1):
                if step:
                    *inputs,target,low=(field[order[step-1]] for field in cache)
                    opt.zero_grad(set_to_none=True)
                    delta,state=net.observer(*inputs)
                    e=state-low
                    loss=(delta-target).square().mean()+AUX_WEIGHT*(e.square().mean()+e.diff(dim=1).square().mean())
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable,2.)
                    opt.step()
                    scheduler.step()
                if step%CHECK_EVERY==0:
                    full,low=loss_by_source(net,held,weights)
                    if not curve or full < min(r["held_mse"] for r in curve):
                        observer={k:v for k,v in net.state_dict().items() if not k.startswith("prior.")}
                        atomic_save(dict(arm=arm,seed=seed,steps=step,backbone=sha(CHECKPOINT),observer=observer),
                                    checkpoint(arm,seed,TAG))
                    curve.append(dict(step=step,held_mse=full,held_low_mse=low))
            table=pd.DataFrame(curve)
            table.to_csv(R/f"{TAG}_{arm}_{seed}_curve.csv",index=False)
            print(arm,seed,curve[int(table.held_mse.argmin())],flush=True)


@torch.inference_mode()
def predictions(models,native,h,b):
    main=models[PRIMARY]
    *inputs,base=main.inputs(native,h,b)
    available={arm:net.observer(*inputs)[0] for arm,net in models.items()}
    available.update({arm:main.observer(*inputs,**edit)[0] for arm,edit in EDITORS.items()})
    return {BASE:b+base, **{arm:b+base+UNIT*field for arm,field in available.items()}}


def state_scores(value,target,basis):
    z=as_matrix(value-target).transpose(2,3) @ basis
    z=z-z.mean(dim=1,keepdim=True)
    return {"low_mse":z.square().mean((1,2,3)), "low_lag1":z.diff(dim=1).square().mean((1,2,3))}


@torch.inference_mode()
def score(native,panels,seeds):
    records,state_rows,replay=[],[],0.
    for seed in seeds:
        nets={a:load_observer(a,seed) for a in ARMS}
        prior=nets[PRIMARY].prior
        for cohort,(cases,fields) in panels.items():
            for i,(h,b,y) in enumerate(fields.cuda().split(BATCH,dim=1)):
                issued=predictions(nets,native,h,b)
                torch.testing.assert_close(issued[BASE],b+prior.correction(native,h,b),rtol=0.,atol=0.)
                for arm,value in issued.items():
                    metrics=measures(value,y)
                    low=state_scores(value,y,prior.low)
                    for j,case in enumerate(cases[i*BATCH:i*BATCH+len(h)]):
                        row=dict(dataset=cohort,seed=seed,file=case["file"],condition=case["re"],origin=case["start"],arm=arm)
                        records.append(dict(**row,**{k:v[j].item() for k,v in metrics.items()}))
                        state_rows.append(dict(**row,**{k:v[j].item() for k,v in low.items()}))
            if cohort=="development":
                h,b,_=fields[:,:BATCH].cuda().contiguous()
                with Trajectory(native) as trace:
                    raw,_=trace.issue(Reference(None),None,h,0)
                assert trace.calls==4*len(h)
                direct=raw+nets[PRIMARY].correction(native,h,raw)
                expected=predictions(nets,native,h,b)[PRIMARY]
                torch.testing.assert_close(direct,expected,atol=1.e-7,rtol=0.)
                replay=max(replay,(direct-expected).abs().max().item())
    return pd.DataFrame(records),pd.DataFrame(state_rows),replay


def run(seeds):
    native=Native()
    registry=json.loads((R/f"{RIDGE}_verification.json").read_text())
    panels,calls={},{}
    for role,(dataset,size) in roles().items():
        cases=origins(dataset,size)
        assert [[r["file"],r["start"]] for r in cases]==registry["starts"][role]
        fields,calls[role]=collect(native,dataset,cases)
        panels[role]=cases,fields
        print(role,len(cases),calls[role],flush=True)
    old=R/f"{PRIOR}_verification.json"
    frozen=checkpoint(BASE,0,PRIOR)
    assert json.loads(old.read_text())["weights"][BASE]==sha(frozen)
    learn(native,panels,seeds)
    del panels["fit"]
    current,low,replay=score(native,panels,seeds)
    prior=R/f"{PRIOR}_windows.csv.gz"
    simple=R/f"{SIMPLE_TRAIN}_windows.csv.gz"
    simple_receipt=R/f"{SIMPLE_TRAIN}_verification.json"
    assert sha(prior)==json.loads(old.read_text())["output"]
    assert sha(simple)==json.loads(simple_receipt.read_text())["output"]
    refs=pd.read_csv(prior).query("arm in @REFERENCE and arm != @BASE")
    matched=pd.read_csv(simple).query("arm == @WIDE and seed in @seeds")
    table=pd.concat((current,refs,matched),ignore_index=True)
    path,low_path=(R/f"{TAG}_{tail}.csv.gz" for tail in ("windows","low_windows"))
    table.to_csv(path,index=False)
    low.to_csv(low_path,index=False)
    comparison=summarize(table,PAIRS)
    comparison.to_csv(R/f"{TAG}_paired.csv",index=False)
    low_pairs=tuple((a,b) for a,b in PAIRS if b in (*ARMS,*EDITORS,BASE))
    summarize(low,low_pairs).to_csv(R/f"{TAG}_low_paired.csv",index=False)
    (R/f"{TAG}_verification.json").write_text(json.dumps(
        dict(backbone=sha(CHECKPOINT),protocol=sha(PROTOCOL),code=sha(Path(__file__)),frames=FRAMES,
             calls=calls,steps=STEPS,batch=BATCH,baseline=sha(frozen),matching_simple=sha(simple_receipt),
             parameters=7080,trained_parameters=708,max_replay_error=replay,output=sha(path),low_output=sha(low_path),
             models={str(s):{a:sha(checkpoint(a,s,TAG)) for a in ARMS} for s in seeds}),indent=2)+"\n")
    print(comparison.query('metric in ["mse","lag4"]').round(5).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",default=(42,7))
    run(parser.parse_args().seeds)
