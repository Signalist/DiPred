"""Learn physical-time relations from disjoint source observations and test residual transfer."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .boundary_supervision import release
from .conditional_window_corrector import STEPS, plan_for
from .data import Episodes, ROOT
from .downstream_residual import FoldedFrameBlock
from .full_residual_train import atomic_save, validation
from .local_pulse_credit import Trajectory
from .matched_full_score import load
from .matched_temporal_gradient import signature
from .multiscale_residual import trained as matched_simple
from .six_window_feedback import LEADS

TAG = "phase_relation_encoder"
R = ROOT/"results"
LEARNERS = ("ordered","shuffled")
ARMS = (*LEARNERS,"field")
BLOCK = 8
FRAMES = 20
WIDTH = 14
GAPS = (8,16,32)
CLASSES = 2*len(GAPS)
PRETRAIN = 480
PRETRAIN_BATCH = 18
LATENT = 6


def block_order(v):
    # A single rank is used at all grid locations, preserving each physical
    # frame's complete vector field and removing the order within the block.
    return v.gather(2,v.square().mean((1,3,4)).argsort(dim=1)[:,None,:,None,None].expand_as(v))


class Relation(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.encode=nn.Sequential(nn.Conv2d(2*BLOCK,12,3,padding=1),nn.SiLU(),nn.Conv2d(12,LATENT,1))
        self.classify=nn.Sequential(nn.Linear(4*2*LATENT,24),nn.SiLU(),nn.Linear(24,CLASSES))

    def forward(self,first,second):
        pair=torch.cat((first,second),2)
        mean=pair.mean(2,keepdim=True)
        unit=(pair-mean).square().mean((1,2,3,4),keepdim=True).clamp_min(.005**2).sqrt()
        a,b=[(v-mean)/unit for v in (first,second)]
        if self.arm=="shuffled":
            a,b=block_order(a),block_order(b)
        f,g=self.encode(torch.cat((a.flatten(1,2),b.flatten(1,2)))).chunk(2)
        return torch.cat((g-f,f*g),1)

    def logits(self,first,second):
        x=self(first,second)
        return self.classify(F.avg_pool2d(x,(8,16)).flatten(1))


def pretrain_path(seed,arm):
    return ROOT/"weights"/f"{TAG}_{seed}_{arm}_phase.pt"


def physical_pairs(data,rows,labels):
    # Each pair uses two disjoint blocks from within one file.
    horizon=BLOCK+max(GAPS)-20
    truth=data.load(rows,horizon)
    offsets=torch.arange(BLOCK,device=truth.device)[None,:]+truth.new_tensor(GAPS,dtype=torch.long)[labels%len(GAPS),None]
    a=truth[:,:,:BLOCK]
    b=truth.gather(2,offsets[:,None,:,None,None].expand_as(a))
    normal=(labels<len(GAPS))[:,None,None,None,None]
    a,b=torch.where(normal,a,b),torch.where(normal,b,a)
    return F.avg_pool3d(a,(1,2,2)),F.avg_pool3d(b,(1,2,2))


def source_plan(data,seed):
    rng=np.random.default_rng(seed+1440)
    weights=np.array([1/sum(item["re"]==row["re"] for item in data.rows) for row in data.rows])
    probs=weights/weights.sum()
    examples=[]
    for _ in range(PRETRAIN):
        selected=rng.choice(len(data.rows),PRETRAIN_BATCH,p=probs)
        rows=[]
        labels=rng.permutation(np.repeat(np.arange(CLASSES),PRETRAIN_BATCH//CLASSES))
        for i in selected:
            row=data.rows[i]
            length=data.arrays[row["file"]].shape[1]
            rows.append(dict(row,start=int(rng.integers(length-BLOCK-max(GAPS)+1))))
        examples.append((rows,labels.tolist(),rng.permutation(labels).tolist()))
    return examples


@torch.inference_mode()
def assess_phase(model,data,seed):
    results=[]
    for i,item in enumerate(data.rows):
        width=data.arrays[item["file"]].shape[1]-BLOCK-max(GAPS)
        starts=np.linspace(0,width,6,dtype=int)
        rows=[dict(item,start=int(s)) for s in starts for _ in range(CLASSES)]
        labels=torch.arange(CLASSES,device="cuda").repeat(len(starts))
        a,b=physical_pairs(data,rows,labels)
        got=model.logits(a,b).argmax(1)
        for label,target in zip(got.tolist(),labels.tolist()):
            results.append(dict(seed=seed,arm=model.arm,file=item["file"],condition=item["re"],correct=int(label==target),
                                sign=int((label<len(GAPS))==(target<len(GAPS))),label=target))
    return results


def pretrain(source,dev,seed,arm):
    torch.manual_seed(seed)
    model=Relation(arm).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0016,weight_decay=1.e-5)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,PRETRAIN,eta_min=.00012)
    plan=source_plan(source,seed)
    path=pretrain_path(seed,arm)
    cfg=dict(seed=seed,arm=arm,steps=PRETRAIN,batch=PRETRAIN_BATCH,block=BLOCK,gaps=GAPS,
             code=sha(Path(__file__)),native_calls=0)
    values,train=[],[]
    for i,(rows,target,dummy) in enumerate(plan,1):
        labels=torch.tensor(target,device="cuda")
        a,b=physical_pairs(source,rows,labels)
        if arm=="field":
            labels=torch.tensor(dummy,device="cuda")
        logits=model.logits(a,b)
        loss=F.cross_entropy(logits,labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        values.append((float(loss.detach()),float(logits.detach().argmax(1).eq(labels).float().mean())))
        if i%120==0:
            m=np.mean(values,axis=0)
            train.append(dict(step=i,loss=m[0],accuracy=m[1]))
            values.clear()
    atomic_save(dict(config=cfg,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                     curve=train,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),path)
    pd.DataFrame(train).to_csv(R/f"{TAG}_{seed}_{arm}_phase_curve.csv",index=False)
    stats=pd.DataFrame(assess_phase(model.eval(),dev,seed))
    stats.to_csv(R/f"{TAG}_{seed}_{arm}_phase_dev.csv.gz",index=False)
    print(seed,arm,"phase training",train[-1],"dev",stats[["correct","sign"]].mean().to_dict(),flush=True)


class PhaseResidual(nn.Module):
    def __init__(self,core,relation):
        super().__init__()
        core.blocks=nn.ModuleList(FoldedFrameBlock(block) for block in core.blocks)
        self.core=core
        relation.classify=None
        self.relation=relation.requires_grad_(False)
        self.encode=nn.Conv3d(8,WIDTH,3,stride=(1,2,2),padding=1)
        self.phase=nn.Conv3d(2*LATENT,WIDTH,1)
        self.read=nn.Sequential(nn.Conv3d(WIDTH,WIDTH,(3,1,1),padding=(1,0,0)),nn.SiLU(),nn.Conv3d(WIDTH,8,1))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def prepare(self,initial):
        ctx=self.core.prepare(initial)
        center,unit=ctx[:2]
        return ctx,(initial-center)/unit

    def pair_features(self,history,raw):
        pooled=F.avg_pool3d(torch.cat((history[:,:,-(2*BLOCK-1):],raw),2),(1,2,2))
        # For every physical lead split the 16-frame suffix into adjacent,
        # nonoverlapping blocks. No later raw frame is needed for this feature.
        windows=pooled.unfold(2,2*BLOCK,1).permute(0,2,1,5,3,4)
        n=len(raw)
        cut=windows.flatten(0,1)
        states=self.relation(cut[:,:,:BLOCK],cut[:,:,BLOCK:])
        return states.unflatten(0,(n,FRAMES)).transpose(1,2)

    def context_fields(self,ctx,history,raw,a,b):
        center,unit=ctx[0][:2]
        z=torch.cat(((history-center)/unit,(raw-center)/unit,(a+b)/unit,ctx[1]),1)
        return self.encode(z.contiguous(memory_format=torch.channels_last_3d))

    def decode(self,ctx,features,phase):
        v=self.read(F.silu(features+self.phase(phase))).transpose(1,2).flatten(0,1)
        return F.pixel_shuffle(v,2).unflatten(0,(len(features),FRAMES)).transpose(1,2)*ctx[0][1]

    def issue(self,native,context,history,t):
        raw,a,b=self.core.issue(native,context[0],history,t)
        z=self.context_fields(context,history,raw,a,b)
        d=self.decode(context,z,self.pair_features(history,raw))
        return raw,a,b+d


def paths(seed,arm):
    stem=f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{stem}.pt",ROOT/"weights"/f"{stem}_resume.pt",R/f"{stem}_curve.csv"


def build(native,seed,arm):
    core,digest,size=load(native,"independent",seed)
    if arm=="parent":
        return core,digest,size
    assert arm in ARMS
    relation=Relation(arm)
    relation.load_state_dict(torch.load(pretrain_path(seed,arm),map_location="cpu")["model"])
    return PhaseResidual(core,relation).cuda(),digest,size


def fit(native, source, dev, seed, arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, parent, _ = build(native, seed, arm)
    plan = plan_for(source, seed)
    config = dict(arm=arm, seed=seed, parent=parent, schedule=signature(plan), steps=STEPS, unroll=LEADS,
                  parameters=sum(p.numel() for p in model.parameters()), trainable=sum(p.numel() for p in model.parameters() if p.requires_grad), width=WIDTH,
                  pretrain=sha(pretrain_path(seed,arm)), code=sha(Path(__file__)),
                  readout_source=sha(Path(__file__).with_name("downstream_residual.py")),
                  backbone=sha(CHECKPOINT), extra_label_calls=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00055, weight_decay=1.e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.00003)
    best, last, log = paths(seed, arm)
    offset, calls, seconds, curve = 0, 0, 0., []
    if last.is_file():
        saved = torch.load(last, map_location="cpu")
        assert saved["config"] == config
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        offset, calls, seconds, curve = (saved[k] for k in ("step", "calls", "seconds", "curve"))
    cases = dev.cases(200, "dev")

    def evaluate(step, stats):
        model.eval()
        val = validation(model, native, dev, cases)
        model.train()
        if not curve or val["primary"] < min(row["primary"] for row in curve):
            atomic_save(dict(config=config, step=step, metric=val, model=model.state_dict()), best)
        curve.append(dict(step=step, calls=calls, seconds=seconds, **val, **stats))
        print(seed, arm, step, val, stats, flush=True)

    model.train()
    if not curve:
        evaluate(0, {})
    start = perf_counter()
    samples = []
    for step, (batch, burn) in enumerate(plan[offset:], offset+1):
        truth = source.load(batch, FRAMES*(burn+LEADS))
        h = truth[:, :, :FRAMES].contiguous()
        ctx = model.prepare(h)
        unit = ctx[0][1]
        with torch.no_grad():
            for j in range(burn):
                h, _ = release(model, native, ctx, h, FRAMES*j)
        optimizer.zero_grad(set_to_none=True)
        terms = []
        for j in range(burn, burn+LEADS):
            h, _ = release(model, native, ctx, h, FRAMES*j)
            target = truth[:, :, FRAMES*(j+1):FRAMES*(j+2)]
            terms.append(((h-target)/unit).square().mean())
        loss = torch.stack(terms).mean()
        loss.backward()
        outlet = model.read[-1].weight.grad.norm()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        calls += 4*len(batch)*(burn+LEADS)
        samples.append([loss.detach().item(), terms[-1].detach().item(), outlet.item(), gradient.item()])
        if step % 80 == 0:
            seconds += perf_counter()-start
            means = np.mean(samples, axis=0)
            evaluate(step, dict(zip(("train_loss", "train_last", "branch_gradient", "gradient"), means)))
            atomic_save(dict(config=config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                             scheduler=scheduler.state_dict(), rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all(), step=step, calls=calls, seconds=seconds,
                             curve=curve), last)
            pd.DataFrame(curve).to_csv(log, index=False)
            start = perf_counter()
            samples.clear()


def model_for(native, seed, arm, last=False, tag=TAG):
    assert tag == TAG
    if arm == "simple":
        return matched_simple(native, seed, arm, last)
    model, parent, size = build(native, seed, arm)
    if arm == "parent":
        return model, dict(seed=seed, arm=arm, sha256=parent, size=size)
    best, end, _ = paths(seed, arm)
    state = torch.load(end, map_location="cpu")
    path = end if last else best
    chosen = state if last else torch.load(path, map_location="cpu")
    cfg = state["config"]
    assert cfg == chosen["config"] and cfg["parent"] == parent and state["step"] == STEPS
    assert cfg["backbone"] == sha(CHECKPOINT) and cfg["code"] == sha(Path(__file__))
    assert cfg["readout_source"] == sha(Path(__file__).with_name("downstream_residual.py"))
    assert cfg["pretrain"]==sha(pretrain_path(seed,arm))
    if not last:
        assert chosen["step"] == min(state["curve"], key=lambda row: row["primary"])["step"]
    model.load_state_dict(chosen["model"])
    return model.eval(), dict(seed=seed, arm=arm, size=path.stat().st_size, sha256=sha(path), steps=STEPS,
                              selected=chosen["step"], calls=state["calls"], exposures=0, seconds=state["seconds"],
                              schedule=cfg["schedule"], parameters=cfg["parameters"])


def audit(native,source,seed):
    prefix=source.load(source.cases(40,"fit",seed)[:1],0).contiguous()
    candidate,_,_=build(native,seed,"ordered")
    parent,_,_=build(native,seed,"parent")
    ctx=candidate.prepare(prefix)
    with Trajectory(native) as trace:
        with torch.no_grad():
            baseline,_=trace.issue(parent,parent.prepare(prefix),prefix,0)
            release0,_=trace.issue(candidate,ctx,prefix,0)
            torch.testing.assert_close(release0,baseline,atol=2.e-7,rtol=2.e-6)
            shape = candidate.pair_features(prefix,release0)
            perturbed=release0.clone()
            perturbed[:,:,-1]+=.015
            shifted=candidate.pair_features(prefix,perturbed)
            torch.testing.assert_close(shape[:,:,:-1],shifted[:,:,:-1],atol=0,rtol=0)
            assert (shape[:,:,-1]-shifted[:,:,-1]).norm()>0
            candidate.read[-1].weight.normal_(std=.025)
        first,_=trace.issue(candidate,ctx,prefix,0)
        second,_=trace.issue(candidate,ctx,first,FRAMES)
        history,embedding=torch.autograd.grad(second.square().mean(),(first,candidate.phase.weight))
        assert history.norm()>0 and embedding.norm()>0 and trace.calls==16
    result=dict(first_release_max_difference=float((baseline-release0).abs().max()),causal_features=True,
                phase_gradient=float(embedding.norm()),parent_gradient=float(history.norm()),trace=trace.stages,
                sample_denoiser_calls=trace.calls,native_frozen=not any(p.requires_grad for p in native.net.parameters()))
    assert result["native_frozen"] and not any(p.requires_grad for p in candidate.relation.parameters())
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("all","pretrain","audit","train"))
    p.add_argument("--seeds",nargs="+",type=int,default=(42,))
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    args=p.parse_args()
    source=Episodes("dipred","fit")
    dev=Episodes("dipred","dev") if args.task!="audit" else None
    native=Native() if args.task!="pretrain" else None
    for seed in args.seeds:
        if args.task in ("all","pretrain"):
            for arm in args.arms:
                pretrain(source,dev,seed,arm)
        if args.task in ("all","audit"):
            audit(native,source,seed)
        if args.task in ("all","train"):
            for arm in args.arms:
                fit(native,source,dev,seed,arm)
