"""Supervise the reliability of transporting a signed residual state inside one forecast."""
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
from .signed_field_recurrence import UNIT
from .single_window_condition_transport import TAG as PRIOR, load_condition, roles
from .single_window_endpoint import BASE, center
from .single_window_frozen_observer import state_scores
from .single_window_patch_transport import MODES, PATCHES, PatchTransport
from .single_window_residual import BATCH, CHECK_EVERY, FRAMES, STEPS, checkpoint, measures, origins
from .single_window_residual import stratum_weights, summarize
from .single_window_ridge_state import TAG as RIDGE, reconstruction
from .single_window_stage_amplitude import AmplitudeSpace
from .single_window_stage_observer import project, trajectory_features
from .single_window_stage_shape import TAG as SHAPE
from .train_signed_field import R

TAG = "single_window_direction_gate"
MAIN = "direction_gate_recurrent"
ARMS = {MAIN: ("direction", "previous"), "direction_gate_direct": ("direction", "current"),
        "lead_gate_recurrent": ("lead", "previous"), "norm_gate_recurrent": ("norm", "previous"),
        "fixed_gate_recurrent": ("fixed", "previous")}
EDITS = {"gate_same_weight_fixed": {"fixed": True}, "gate_same_weight_current": {"current": True}}
CONTROLS = ("shape_decoder", BASE, "linear_decoder", "capacity_simple", "simple")
PAIRS = tuple((MAIN,b) for b in (*[a for a in ARMS if a!=MAIN], *EDITS, *CONTROLS))
PAIRS += (("direction_gate_direct","shape_decoder"),("lead_gate_recurrent","shape_decoder"),
          ("norm_gate_recurrent","shape_decoder"),("fixed_gate_recurrent","shape_decoder"))
GATE_LOSS = .003
RMS_FLOOR = 1.e-8


def project_direction(update, vectors, inverse):
    x = center(update).flatten(2).double()
    rhs = (x[:, :, None]*vectors).sum(dim=-1)
    weights = (inverse @ rhs.flatten(1).unsqueeze(-1)).reshape(len(x),FRAMES,2)
    magnitude = center((weights[:,:,:,None]*vectors).sum(dim=2))
    return (x-magnitude).reshape_as(update).float()


class DirectionGate(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.predict = nn.Sequential(nn.Linear(4, 8), nn.SiLU(), nn.Linear(8, 1))
        nn.init.zeros_(self.predict[-1].weight)
        nn.init.zeros_(self.predict[-1].bias)
        self.stencil = nn.Parameter(torch.zeros((4,5)))
        y,x = torch.meshgrid(torch.arange(8),torch.arange(16),indexing="ij")
        cells = y*16+x
        padded = F.pad(cells,(1,1,1,1),value=PATCHES)
        index = torch.stack((cells,padded[1:-1,:-2],padded[1:-1,2:],padded[:-2,1:-1],padded[2:,1:-1]))
        self.register_buffer("neighbors",index.flatten(1),persistent=False)
        self.register_buffer("clock",torch.linspace(-1,1,FRAMES),persistent=False)

    def gate(self, proposal, carry, first, last, frame, kind):
        if kind == "fixed":
            return torch.zeros_like(proposal[...,0])
        clock = self.clock[frame].expand_as(proposal[...,0])
        if kind == "lead":
            polar = (clock, clock.square(), torch.sin(torch.pi*clock), torch.cos(torch.pi*clock))
        elif kind == "norm":
            polar = tuple(v.norm(dim=-1).log1p() for v in (first,last,carry))+(clock,)
        else:
            polar = tuple(F.cosine_similarity(v,carry,dim=-1,eps=1.e-6) for v in (first,last,proposal))+(clock,)
        return self.predict(torch.stack(polar,dim=-1)).squeeze(-1)

    def forward(self, observed, early, late, *, current=False, fixed=False):
        kind,mode = ARMS[self.arm]
        if fixed:
            kind="fixed"
        if current:
            mode="current"
        cap=.85*self.stencil/(1.+self.stencil.abs().sum(dim=1,keepdim=True))
        kernel=cap.repeat(2,1)
        start=observed[:,0]
        states,logits,carriers=[start],[torch.zeros_like(start[...,0])],[torch.zeros_like(start)]
        for t in range(1,FRAMES):
            message=observed[:,t]
            incoming=(states[-1] if mode=="previous" else message).transpose(1,2)
            shifted=F.pad(incoming,(0,1))[...,self.neighbors]
            carried=(shifted*kernel[None,:,:,None]).sum(dim=2).transpose(1,2)
            score=self.gate(message,carried,early[:,t],late[:,t],t,kind)
            states.append(message+score.sigmoid()[...,None]*carried)
            carriers.append(carried)
            logits.append(score)
        return torch.stack(states,dim=1),torch.stack(carriers,dim=1),torch.stack(logits,dim=1)


@torch.inference_mode()
def observations(native,prior,weight,sequence):
    h,y=sequence[:,:,:FRAMES].contiguous(),sequence[:,:,FRAMES:]
    raw,c,feature,calls=trajectory_features(native,prior,h)
    fixed=raw+c
    x=center(torch.cat((feature["common"],feature["decoder"]),dim=-1))
    proposal=x@weight
    early,_,middle,_,late,_=feature["decoder"].split(MODES,dim=-1)
    raw_signal=center(project(raw/UNIT,prior.low))
    fixed_signal=center(project(fixed/UNIT,prior.low))
    span=AmplitudeSpace(raw_signal,fixed_signal)
    observed=center(project((y-fixed)/UNIT,prior.low))
    return dict(proposal=proposal,early=middle-early,late=late-middle,vectors=span.vectors,
                inverse=span.inverse,target=observed,base=fixed,truth=y),calls


@torch.inference_mode()
def collect(native,prior,weight,dataset,cases):
    batches,calls=[],0
    for rows in groups(cases,BATCH):
        data,n=observations(native,prior,weight,dataset.load(rows,FRAMES))
        batches.append({k:v.cpu() for k,v in data.items()})
        calls+=n
    assert calls==4*len(cases)
    return {k:torch.cat([d[k] for d in batches]) for k in batches[0]},calls


def evaluate(net,data,override=None):
    args=tuple(data[k] for k in ("proposal","early","late"))
    state,transport,logits=net(*args,**(override or {}))
    vectors,inverse=data["vectors"],data["inverse"]
    result=project_direction(state,vectors,inverse)
    with torch.no_grad():
        local=project_direction(data["proposal"],vectors,inverse)
        candidate=project_direction(transport,vectors,inverse)
        power=candidate.square().sum(dim=-1)
        gain=(2*(data["target"]-local)*candidate).sum(dim=-1)-power
        good=(gain>0).float()
        active=power>RMS_FLOOR
        active[:,0]=False
    return result,logits,good,active


@torch.inference_mode()
def held_loss(net,data,weights):
    values=[]
    for i in range(0,len(data["target"]),BATCH):
        batch={k:v[i:i+BATCH] for k,v in data.items()}
        prediction,_,_,_=evaluate(net,batch)
        values.append((prediction-batch["target"]).square().mean((1,2,3)))
    return float(weights @ torch.cat(values).cpu().numpy())


def train(fit,held,seeds):
    rows,data=fit
    hold_rows,hold=held
    data={k:v.cuda() for k,v in data.items() if k not in ("base","truth")}
    hold={k:v.cuda() for k,v in hold.items() if k not in ("base","truth")}
    probabilities,weights=stratum_weights(rows),stratum_weights(hold_rows)
    for seed in seeds:
        batches=torch.as_tensor(np.random.default_rng(seed).choice(len(rows),(STEPS,BATCH),p=probabilities),device="cuda")
        for arm in ARMS:
            torch.manual_seed(seed)
            gate=DirectionGate(arm).cuda()
            opt=torch.optim.AdamW(gate.parameters(),lr=.0018,weight_decay=1.e-4)
            decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00012)
            curve=[]
            for step in range(STEPS+1):
                if step:
                    ids=batches[step-1]
                    batch={k:v[ids] for k,v in data.items()}
                    opt.zero_grad(set_to_none=True)
                    value,logits,good,active=evaluate(gate,batch)
                    loss=(value-batch["target"]).square().mean()
                    if arm!="fixed_gate_recurrent":
                        utility=F.binary_cross_entropy_with_logits(logits,good,reduction="none")
                        loss=loss+GATE_LOSS*(utility*active).sum()/active.sum().clamp_min(1)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(gate.parameters(),2.)
                    opt.step()
                    decay.step()
                if step%CHECK_EVERY==0:
                    score=held_loss(gate,hold,weights)
                    if not curve or score<min(row["held_low_mse"] for row in curve):
                        atomic_save(dict(arm=arm,seed=seed,steps=step,backbone=sha(CHECKPOINT),model=gate.state_dict()),
                                    checkpoint(arm,seed,TAG))
                    curve.append(dict(step=step,held_low_mse=score))
            frame=pd.DataFrame(curve)
            frame.to_csv(R/f"{TAG}_{arm}_{seed}_curve.csv",index=False)
            print(arm,seed,curve[int(frame.held_low_mse.argmin())],flush=True)


def load_gate(arm,seed):
    snapshot=torch.load(checkpoint(arm,seed,TAG),map_location="cpu")
    assert (snapshot["arm"],snapshot["seed"],snapshot["backbone"])==(arm,seed,sha(CHECKPOINT))
    gate=DirectionGate(arm)
    gate.load_state_dict(snapshot["model"])
    return gate.cuda().eval().requires_grad_(False)


@torch.inference_mode()
def release(prior,nets,data,keys,rows,confidence):
    fixed=data["base"]
    origin=project_direction(data["proposal"],data["vectors"],data["inverse"])
    proposals={"shape_decoder":origin}
    evaluated={arm:evaluate(net,data) for arm,net in nets.items()}
    evaluated.update({arm:evaluate(nets[MAIN],data,edit) for arm,edit in EDITS.items()})
    for arm,(value,logits,observed,active) in evaluated.items():
        proposals[arm]=value
        probabilities=logits.sigmoid()
        # Save bin totals, allowing exact per-file aggregation on later passes.
        q=(probabilities*5).floor().clamp_max(4)
        for j,key in enumerate(keys):
            for bucket in range(5):
                idx=active[j] & (q[j]==bucket)
                if idx.any():
                    p=probabilities[j][idx]
                    y=observed[j][idx]
                    confidence.append(dict(**key,arm=arm,bucket=bucket,support=len(p),
                                           sum_prediction=p.sum().item(),sum_positive=y.sum().item(),
                                           brier_sum=(p-y).square().sum().item()))
    forecasts={BASE:fixed,**{arm:fixed+UNIT*reconstruction(v@prior.low.T) for arm,v in proposals.items()}}
    for arm,value in forecasts.items():
        metrics={**measures(value,data["truth"]),**state_scores(value,data["truth"],prior.low)}
        rows.extend(dict(**key,arm=arm,**{k:v[j].item() for k,v in metrics.items()}) for j,key in enumerate(keys))


@torch.inference_mode()
def score(prior,panels,seeds):
    rows,confidence=[],[]
    for seed in seeds:
        nets={arm:load_gate(arm,seed) for arm in ARMS}
        for cohort,(cases,data) in panels.items():
            for i,batch in enumerate(groups(cases,BATCH)):
                s=slice(i*BATCH,i*BATCH+len(batch))
                packed={k:v[s].cuda() for k,v in data.items()}
                keys=[dict(dataset=cohort,file=r["file"],condition=r["re"],origin=r["start"],seed=seed) for r in batch]
                release(prior,nets,packed,keys,rows,confidence)
    return pd.DataFrame(rows),pd.DataFrame(confidence)


def run(seeds):
    native,prior=Native(),load_condition(BASE)
    model=checkpoint("shape_decoder",0,SHAPE)
    initial=R/f"{SHAPE}_verification.json"
    receipt=json.loads(initial.read_text())
    assert sha(model)==receipt["models"]["shape_decoder"]
    weight=torch.load(model,map_location="cuda")["weight"]
    reference=R/f"{RIDGE}_verification.json"
    starts=json.loads(reference.read_text())["starts"]
    panels,calls={},{}
    for cohort,(dataset,n) in roles().items():
        cases=origins(dataset,n)
        assert [[r["file"],r["start"]] for r in cases]==starts[cohort]
        records,calls[cohort]=collect(native,prior,weight,dataset,cases)
        panels[cohort]=cases,records
        print(cohort,len(cases),calls[cohort],flush=True)
    train(panels["fit"],panels["source_selection"],seeds)
    del panels["fit"]
    scores,confidence=score(prior,panels,seeds)
    previous=R/f"{SHAPE}_windows.csv.gz"
    assert sha(previous)==receipt["output"]
    shape=pd.read_csv(previous).query('arm in ["linear_decoder"]')
    from .single_window_stage_linear import TAG as LINEAR

    linear=R/f"{LINEAR}_windows.csv.gz"
    assert sha(linear)==json.loads((R/f"{LINEAR}_verification.json").read_text())["output"]
    competitors=pd.read_csv(linear).query('arm in ["simple","capacity_simple"]')
    aligned=scores.query('arm=="shape_decoder"').groupby(["dataset","file","origin"]).mse.mean()
    target=pd.read_csv(previous).query('arm=="shape_decoder"').set_index(["dataset","file","origin"]).mse
    np.testing.assert_allclose(aligned.sort_index(),target.sort_index(),rtol=1.e-5,atol=1.e-11)
    paths={k:R/f"{TAG}_{k}.csv.gz" for k in ("windows","confidence")}
    table=pd.concat((scores,shape,competitors),ignore_index=True)
    table.to_csv(paths["windows"],index=False)
    confidence.to_csv(paths["confidence"],index=False)
    diagnostic={"low_mse","low_lag1"}
    comparison=summarize(table.drop(columns=list(diagnostic)),PAIRS)
    comparison.to_csv(R/f"{TAG}_paired.csv",index=False)
    summarize(scores[["dataset","file","origin","condition","seed","arm",*sorted(diagnostic)]],
              tuple((a,b) for a,b in PAIRS if b not in ("linear_decoder","simple","capacity_simple"))).to_csv(
                  R/f"{TAG}_low_paired.csv",index=False)
    (R/f"{TAG}_verification.json").write_text(json.dumps(
        dict(code=sha(Path(__file__)),protocol=sha(PROTOCOL),backbone=sha(CHECKPOINT),frames=FRAMES,calls=calls,
             proposal=sha(model),source=sha(initial),steps=STEPS,batch=BATCH,gate_weight=GATE_LOSS,
             learned_parameters=sum(p.numel() for p in DirectionGate(MAIN).parameters()),
             output={k:sha(v) for k,v in paths.items()},
             weights={str(s):{a:sha(checkpoint(a,s,TAG)) for a in ARMS} for s in seeds}),indent=2)+"\n")
    print(comparison.query('metric in ["mse","lag4"]').round(5).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",default=(42,7))
    run(parser.parse_args().seeds)
