"""Estimate a residual state from measured history and one frozen 20-frame forecast."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .full_residual_train import atomic_save
from .gated_patch_state import WideSimple
from .local_pulse_credit import Trajectory
from .reflected_residual_training import Reference
from .score_patch_coefficients import as_matrix
from .signed_field_recurrence import UNIT
from .single_window_condition_transport import roles
from .single_window_patch_transport import MODES, PATCHES, PatchTransport
from .single_window_residual import BATCH, CHECK_EVERY, FRAMES, STEPS, checkpoint, collect, fit as fit_simple
from .single_window_residual import load_one, measures, origins, predict_cached, stratum_weights, summarize
from .single_window_ridge_state import OUTPUT, TAG as RIDGE, features, reconstruction
from .single_window_split_state import MEAN_WIDTH, split_features
from .single_window_transport_tangent import TAG as FIXED
from .train_signed_field import R

TAG = "single_window_supervised_state"
ARMS = {"state_recurrent": (True, True), "state_direct": (False, True),
        "recurrent_mse": (True, False), "direct_mse": (False, False)}
PRIMARY = "state_recurrent"
WIDE = "capacity_simple"
EDITS = ("state_reset", "state_current")
REFERENCES = ("frame_spatial", "lead_ordered", "split_ordered", "simple", "wide_simple", "no_corrector")
PAIRS = tuple((PRIMARY, arm) for arm in (*[a for a in ARMS if a != PRIMARY], *EDITS, WIDE, *REFERENCES))
PAIRS += (("state_direct", "direct_mse"), ("state_direct", WIDE), ("state_direct", "frame_spatial"),
          ("recurrent_mse", "direct_mse"), ("state_direct", "simple"))
AUX_WEIGHT = .125
BASE_RATE = .00012
ADDED_RATE = .0018


class MatchingSimple(WideSimple):
    def __init__(self):
        super().__init__()
        self.corrector.net = nn.Sequential(nn.Conv3d(4, 13, 3, padding=1), nn.SiLU(),
                                           nn.Conv3d(13, 14, 3, padding=1), nn.SiLU(),
                                           nn.Conv3d(14, 2, 3, padding=1))
        nn.init.zeros_(self.corrector.net[-1].weight)
        nn.init.zeros_(self.corrector.net[-1].bias)


class LearnedState(PatchTransport):
    def __init__(self, arm):
        super().__init__("frame_spatial")
        self.arm = arm
        self.state_encoder = nn.Sequential(nn.Linear(6*MODES+3,12), nn.SiLU(), nn.Linear(12,MODES))
        nn.init.zeros_(self.state_encoder[-1].weight)
        nn.init.zeros_(self.state_encoder[-1].bias)
        self.transition = nn.Parameter(torch.zeros_like(self.stencil))

    def inputs(self, native, h, b):
        original = features(native,h,b,"ordered")
        basis = self.common,self.low,self.phase,self.permutation
        design = (split_features(original,basis)-self.center)/self.standard
        observed = ((h-native.mean)/native.std)
        previous = torch.cat((observed[:,:,:4], observed[:,:,:-4]),dim=2)
        observed = as_matrix(observed).transpose(2,3)
        difference = as_matrix((h-native.mean)/native.std-previous).transpose(2,3)
        context = (original[..., :OUTPUT], original[..., 2*OUTPUT:3*OUTPUT],
                   original[..., 3*OUTPUT:4*OUTPUT], original[..., 4*OUTPUT:5*OUTPUT], observed,difference)
        return design, torch.cat((*(part @ self.low for part in context),original[..., 6*OUTPUT:]),dim=-1)

    def evolve_state(self, proposal, mode, pulse=None):
        kernel = (.85*self.transition/(1.+self.transition.abs().sum(dim=1,keepdim=True))).repeat(2,1)
        if mode == "reset":
            return proposal
        if mode == "current":
            tail = proposal[:,1:].contiguous()
            result = self.propagate(tail.flatten(0,1),kernel,False).reshape_as(tail)
            return torch.cat((proposal[:,:1],tail+result),dim=1)
        states = [proposal[:,0]]
        for i in range(1,FRAMES):
            next_state = proposal[:,i]+self.propagate(states[-1],kernel,False)
            if pulse is not None and i == pulse[0]:
                next_state = next_state+pulse[1]
            states.append(next_state)
        return torch.stack(states,dim=1)

    def decode(self, design, context, mode=None):
        variation = self.change(design[...,MEAN_WIDTH:])
        old_low = (variation @ self.low).transpose(2,3)
        proposal = self.evolve(old_low,"frame_spatial") + self.state_encoder(context).transpose(2,3)
        mode = ("previous" if ARMS[self.arm][0] else "current") if mode is None else mode
        physical_state = self.evolve_state(proposal,mode)
        high = variation-(old_low.transpose(2,3) @ self.low.T)
        state = physical_state-physical_state.mean(dim=1,keepdim=True)
        var = high-high.mean(dim=1,keepdim=True) + (state.transpose(2,3) @ self.low.T)
        level = self.level(design[:,:1,:, :MEAN_WIDTH])
        return reconstruction(level+var), state

    def correction(self, native, history, raw, mode=None):
        return UNIT*self.decode(*self.inputs(native,history,raw),mode=mode)[0]


def load_state(arm,seed):
    value = torch.load(checkpoint(arm,seed,TAG),map_location="cpu")
    assert (value["arm"],value["seed"],value["backbone"]) == (arm,seed,sha(CHECKPOINT))
    net = LearnedState(arm)
    net.load_state_dict(value["model"])
    return net.cuda().eval().requires_grad_(False)


def count(model):
    return sum(p.numel() for p in model.parameters())


@torch.inference_mode()
def prepare_cache(net,native,fields):
    design, context, states = [],[],[]
    target = (fields[2].cuda()-fields[1].cuda())/UNIT
    for (h,b,_), truth in zip(fields.cuda().split(BATCH,dim=1),target.split(BATCH)):
        x,z = net.inputs(native,h,b)
        design.append(x)
        context.append(z)
        low = (as_matrix(truth).transpose(2,3) @ net.low).transpose(2,3)
        states.append(low-low.mean(dim=1,keepdim=True))
    return torch.cat(design),torch.cat(context),target,torch.cat(states)


@torch.inference_mode()
def held_loss(net,held,weights):
    scores=[]
    for x,c,y,z in zip(*(field.split(BATCH) for field in held)):
        correction,state = net.decode(x,c)
        total = (correction-y).square().mean(dim=(1,2,3,4))
        low = (state-z).square().mean(dim=(1,2,3))
        scores.append(torch.stack((total,low),dim=1))
    return weights @ torch.cat(scores).cpu().numpy()


def learn(native,panels,seeds):
    fixed_file = checkpoint("frame_spatial",0,FIXED)
    fixed = torch.load(fixed_file,map_location="cpu")["model"]
    fit_rows,fields = panels["fit"]
    held_rows,held_fields = panels["source_selection"]
    net=LearnedState(PRIMARY)
    net.load_state_dict(fixed,strict=False)
    net=net.cuda()
    inputs = prepare_cache(net,native,fields)
    held = prepare_cache(net,native,held_fields)
    proportions, weights = stratum_weights(fit_rows),stratum_weights(held_rows)
    for seed in seeds:
        ids = torch.as_tensor(np.random.default_rng(seed).choice(len(fit_rows),(STEPS,BATCH),p=proportions),device="cuda")
        for arm,(_,auxiliary) in ARMS.items():
            torch.manual_seed(seed)
            net = LearnedState(arm)
            net.load_state_dict(fixed,strict=False)
            net=net.cuda()
            assert count(net)==7040
            groups = [{"params":[*net.state_encoder.parameters(),net.transition],"lr":ADDED_RATE},
                      {"params":[*net.level.parameters(),*net.change.parameters(),net.stencil],"lr":BASE_RATE}]
            opt = torch.optim.AdamW(groups,weight_decay=1.e-4)
            decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.000012)
            results=[]
            best=float("inf")
            for i in range(STEPS+1):
                if i:
                    x,context,truth,low = (field[ids[i-1]] for field in inputs)
                    opt.zero_grad(set_to_none=True)
                    estimate,state = net.decode(x,context)
                    error = (estimate-truth).square().mean()
                    if auxiliary:
                        state_error = state-low
                        error = error + AUX_WEIGHT*(state_error.square().mean()+state_error.diff(dim=1).square().mean())
                    error.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
                    opt.step()
                    decay.step()
                if i % CHECK_EVERY == 0:
                    full,low = held_loss(net,held,weights)
                    results.append(dict(step=i,held_mse=full,held_low_mse=low))
                    if full < best:
                        best=full
                        atomic_save(dict(arm=arm,seed=seed,steps=i,backbone=sha(CHECKPOINT),initial=sha(fixed_file),
                                         model=net.state_dict()),checkpoint(arm,seed,TAG))
            curve = pd.DataFrame(results)
            curve.to_csv(R/f"{TAG}_{arm}_{seed}_curve.csv",index=False)
            print(arm,seed,results[int(curve.held_mse.argmin())],flush=True)


def forecasts(models,native,h,b):
    shared = models[PRIMARY]
    design,context=shared.inputs(native,h,b)
    normalized = {arm:(model.decode(design,context)[0]) for arm,model in models.items()}
    normalized["state_reset"] = shared.decode(design,context,mode="reset")[0]
    normalized["state_current"] = shared.decode(design,context,mode="current")[0]
    return {arm:b+UNIT*value for arm,value in normalized.items()}


@torch.inference_mode()
def score(native,panels,seeds):
    rows,low_metrics,pulses=[],[],[]
    replay=0.
    for seed in seeds:
        models={arm:load_state(arm,seed) for arm in ARMS}
        shared=models[PRIMARY]
        matched = load_one(WIDE,seed,tag=TAG,factory=lambda _: MatchingSimple())
        for cohort,(cases,fields) in panels.items():
            for i,(h,b,y) in enumerate(fields.cuda().split(BATCH,dim=1)):
                variants=forecasts(models,native,h,b)
                variants[WIDE]=predict_cached(matched,native,h,b)
                for arm,value in variants.items():
                    scores=measures(value,y)
                    residual=as_matrix(value-y).transpose(2,3) @ shared.low
                    time=residual-residual.mean(dim=1,keepdim=True)
                    low=time.square().mean(dim=(1,2,3))
                    lag=time.diff(dim=1).square().mean(dim=(1,2,3))
                    for j,case in enumerate(cases[i*BATCH:i*BATCH+len(h)]):
                        keys=dict(dataset=cohort,condition=case["re"],file=case["file"],origin=case["start"],seed=seed,arm=arm)
                        rows.append(dict(**keys,**{k:v[j].item() for k,v in scores.items()}))
                        low_metrics.append(dict(**keys,low_mse=low[j].item(),low_lag1=lag[j].item()))
            if cohort=="development":
                h,b,_=fields[:,:BATCH].cuda().contiguous()
                with Trajectory(native) as trace:
                    raw,_=trace.issue(Reference(None),None,h,0)
                assert trace.calls==4*len(h)
                static,live=(forecasts(models,native,h,field)[PRIMARY] for field in (b,raw))
                torch.testing.assert_close(static,live,atol=1.e-7,rtol=0.)
                replay=max(replay,(static-live).abs().max().item())
        device=shared.low.device
        initial=torch.zeros(1,FRAMES,MODES,PATCHES,device=device)
        pulse=torch.zeros_like(initial[:,0])
        patch=4*16+8
        pulse[...,patch]=1.
        response=shared.evolve_state(initial,"previous",pulse=(5,pulse))
        assert response[:,:5].count_nonzero()==0 and torch.equal(response[:,5],pulse)
        for i in range(5,10):
            energy=response[:,i].square()
            outside=energy[...,:patch].sum()+energy[...,patch+1:].sum()
            pulses.append(dict(seed=seed,injection_frame=6,response_frame=i+1,neighbor_energy=outside.item(),
                               local_energy=energy[...,patch].sum().item()))
    return pd.DataFrame(rows),pd.DataFrame(low_metrics),pd.DataFrame(pulses),replay


def run(seeds):
    native=Native()
    baseline=json.loads((R/f"{RIDGE}_verification.json").read_text())
    panels,counts={},{}
    for cohort,(dataset,n) in roles().items():
        cases=origins(dataset,n)
        assert [[r["file"],r["start"]] for r in cases]==baseline["starts"][cohort]
        records,counts[cohort]=collect(native,dataset,cases)
        panels[cohort]=cases,records
        print(cohort,len(cases),counts[cohort],flush=True)
    initial=checkpoint("frame_spatial",0,FIXED)
    receipt=R/f"{FIXED}_verification.json"
    original=json.loads(receipt.read_text())
    assert sha(initial)==original["models"]["0"]["frame_spatial"]
    learn(native,panels,seeds)
    fit_rows,fit=panels.pop("fit")
    held_rows,held=panels["source_selection"]
    fit_simple(native,fit,fit_rows,held,held_rows,seeds,tag=TAG,arms=(WIDE,),factory=lambda _: MatchingSimple())
    del fit
    scores,low,pulse,replay=score(native,panels,seeds)
    historic=R/f"{FIXED}_windows.csv.gz"
    assert sha(historic)==original["output"]
    previous=pd.read_csv(historic)
    table=pd.concat((scores,previous[previous.arm.isin(REFERENCES)]),ignore_index=True)
    path=R/f"{TAG}_windows.csv.gz"
    table.to_csv(path,index=False)
    comparison=summarize(table,PAIRS)
    comparison.to_csv(R/f"{TAG}_paired.csv",index=False)
    low.to_csv(R/f"{TAG}_low_windows.csv.gz",index=False)
    low_pairs=tuple((PRIMARY, a) for a in (*[a for a in ARMS if a!=PRIMARY], *EDITS,WIDE))
    low_pairs+=(("state_direct","direct_mse"),("state_direct",WIDE))
    summarize(low,low_pairs).to_csv(R/f"{TAG}_low_paired.csv",index=False)
    pulse.to_csv(R/f"{TAG}_pulse.csv",index=False)
    (R/f"{TAG}_verification.json").write_text(json.dumps(
        dict(backbone=sha(CHECKPOINT),protocol=sha(PROTOCOL),code=sha(Path(__file__)),initial=sha(initial),
             frames=FRAMES,calls=counts,training_steps=STEPS,batch=BATCH,parameters=count(LearnedState(PRIMARY)),
             wide_parameters=count(MatchingSimple()),low_weight=AUX_WEIGHT,max_replay_error=replay,output=sha(path),
             weights={str(s):{a:sha(checkpoint(a,s,TAG)) for a in (*ARMS,WIDE)} for s in seeds}),indent=2)+"\n")
    print(comparison.query('metric in ["mse","lag4"]').round(5).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",default=(42,7))
    run(parser.parse_args().seeds)
