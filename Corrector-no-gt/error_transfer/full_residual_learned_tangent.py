"""Estimate a parent perturbation from available releases; train on measured parent or child velocities."""
import argparse
from collections import Counter
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.autograd import forward_ad
import torch.nn.functional as F
from flow import sha,CHECKPOINT
from .data import Episodes, ROOT, groups
from .full_residual import draw as native_draw
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_native_tangent import wave,linearized
from .full_residual_train import atomic_save
from .single_diffusion import SingleDiffusion
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


MODES = ("parent","direct","tangent")


class ErrorEstimate(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.spatial = nn.Sequential(nn.Conv2d(166,width,3,padding=1,stride=2),nn.SiLU(),
                                     nn.Conv2d(width,width,3,padding=2,dilation=2),nn.SiLU(),
                                     nn.Conv2d(width,width,3,padding=1),nn.SiLU())
        self.head = nn.Conv2d(width+122,40,1)
        nn.init.normal_(self.head.weight,std=.002)
        nn.init.zeros_(self.head.bias)

    def forward(self,x,old_h,old_b,h,age):
        n = len(x)
        mu = x.mean(2,keepdim=True)
        scale = wave(x).square().mean((1,2,3,4),keepdim=True).clamp_min(.005**2).sqrt()
        speed = x.square().mean((1,2,3,4),keepdim=True).clamp_min(.02**2).sqrt()
        inputs = [((v-mu)/scale).flatten(1,2) for v in (x,old_h,old_b,h)]
        flat = torch.ones_like(x[:,0,0:1])
        pos = age.to(x.dtype).view(n,1,1,1)
        meta = torch.cat((mu[:,:,0]/speed[:,:,0],flat*(scale[:,:,0]/.02).log(),
                          flat*(speed[:,:,0]/.2).log(),flat*pos/(pos+4),flat*(pos==1)),1)
        latent = self.spatial(torch.cat(inputs+[meta],1))
        latent = F.interpolate(latent,size=x.shape[-2:],mode="bilinear",align_corners=False)
        local = torch.cat([latent,inputs[0],inputs[2],inputs[3],meta[:,:2]],1)
        return wave(self.head(local).unflatten(1,(2,20))*scale)


class Bank:
    def __init__(self,model,draw,ds,role,seeds):
        true,raw,issued,metadata = [],[],[],[]
        for seed in seeds:
            for batch in groups(ds.cases(200,role,seed),4):
                seq = ds.load(batch,200)
                x = seq[:,:,:20].contiguous()
                h,bases = x,[x]
                def observed(t,history,p):
                    nonlocal h
                    assert torch.equal(h,history)
                    h = p
                    bases.append(draw.field)
                if role=="fit":
                    p = predict_without_source_donors(model,x,10,batch,observed)
                else:
                    p = model(x,200,observe=observed)
                true.append(seq.cpu())
                raw.append(torch.cat(bases,2).cpu())
                issued.append(torch.cat((x,p),2).cpu())
                metadata.extend([dict(file=r["file"],origin=r["start"],condition=r["re"],origin_seed=seed) for r in batch])
        def windows(v):
            return torch.cat(v).unflatten(2,(11,20)).transpose(1,2).contiguous().cuda()
        self.truth,self.raw,self.issued = windows(true),windows(raw),windows(issued)
        self.meta = pd.DataFrame(metadata)

    def get(self,ids,j):
        ix = torch.as_tensor(ids,device="cuda")
        age = torch.as_tensor(j,device="cuda")
        h = self.issued[ix,age]
        inputs = (self.issued[ix,0],self.issued[ix,age-1],self.raw[ix,age],h,age)
        p = self.issued[ix,age+1]
        return inputs,self.truth[ix,age]-h,self.truth[ix,age+1]-p,p


def response(native,h,q,training):
    if training:
        # Reverse differentiation through the tangent gives J^T on the measured
        # child loss. Source histories are fixed for this mechanism experiment.
        with forward_ad.dual_level():
            dual = forward_ad.make_dual(h.contiguous(),q.contiguous())
            normalized = (dual-native.mean)/native.std
            value = native.net.rollout.__wrapped__(native.net,normalized,sign=0)*native.std+native.mean
            _,j = forward_ad.unpack_dual(value)
            return wave(j)
    _,j = linearized(SingleDiffusion(native).draw,h,q)
    return wave(j)


def checkpoint(mode,seed):
    return ROOT/"weights"/f"full_residual_learned_tangent_{mode}_{seed}.pt"


@torch.no_grad()
def evaluate(net,native,bank,pairs,mode):
    rows = []
    for batch in groups(pairs,8):
        ids,age = np.asarray(batch).T
        args,past,e,p = bank.get(ids,age)
        q = net(*args)
        field = q if mode=="direct" else response(native,args[3],q,False)
        strong = wave(p)
        dims = (2,3,4)
        parallel = (strong*field).sum(dims,keepdim=True)/strong.square().sum(dims,keepdim=True).clamp_min(1e-18)
        ortho = field-parallel*strong
        dims = (1,2,3,4)
        values = torch.stack([e.square().mean(dims),(e*field).mean(dims),field.square().mean(dims),
                              (e*ortho).mean(dims),ortho.square().mean(dims),(e*field.flip(2)).mean(dims),
                              (q*wave(past)).mean(dims),q.square().mean(dims),wave(past).square().mean(dims)],1).cpu().tolist()
        for i,j,v in zip(ids,age,values):
            rows.append(dict(**bank.meta.iloc[i].to_dict(),window=int(j+1),mse=v[0],dot=v[1],power=v[2],
                             ortho_dot=v[3],ortho_power=v[4],reverse_dot=v[5],parent_dot=v[6],
                             parent_power=v[7],parent_truth=v[8]))
    return pd.DataFrame(rows)


def macro(frame):
    cols=["mse","dot","power","ortho_dot","ortho_power","reverse_dot","parent_dot","parent_power","parent_truth"]
    return frame.groupby(["condition","file"])[cols].mean().groupby("condition").mean().mean()


def collect_banks():
    model = Forecast()
    sampler = IssuedDraw(model.gain.path.native.native)
    model.gain.path.native = sampler
    with torch.no_grad():
        source = Bank(model,sampler,Episodes("dipred","fit"),"fit",(42,7))
        dev = Bank(model,sampler,Episodes("dipred","dev"),"dev",(42,))
    return sampler.native,source,dev


def train(mode,seed,steps,native,source,dev):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    held = sorted(source.meta.condition.unique())[2::3]
    fit = source.meta[~source.meta.condition.isin(held)]
    valid = source.meta[source.meta.condition.isin(held)]
    counts = Counter(fit.condition)
    prob = np.array([1/counts[c] for c in fit.condition])
    prob /= prob.sum()
    # Checkpoints use only three source Re, the same two origins/file and all nine late windows.
    fixed = valid[valid.origin_seed==42].groupby("file").head(2)
    val_pairs = [(i,j) for i in fixed.index for j in range(1,10)]
    dev_pairs = [(i,j) for i in dev.meta.index for j in range(1,10)]
    net = ErrorEstimate().cuda()
    optim = torch.optim.AdamW(net.parameters(),lr=.0012)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim,steps,eta_min=.00008)
    path = checkpoint(mode,seed)
    resume = path.with_name(path.stem+"_resume.pt")
    code_sha = {p:sha(ROOT/p) for p in ("full_residual_learned_tangent.py","full_residual_native_tangent.py")}
    selected = float("inf")
    start = 0
    curves,progress = [],[]
    if resume.is_file():
        ck = torch.load(resume,map_location="cpu")
        assert ck["steps"]==steps and ck["code_sha256"]==code_sha
        net.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        rng.bit_generator.state = ck["numpy_rng"]
        torch.set_rng_state(ck["torch_rng"])
        torch.cuda.set_rng_state_all(ck["cuda_rng"])
        start,selected,progress,curves = ck["step"],ck["best"],ck["progress"],ck["curve"]
    elif path.exists():
        raise FileExistsError(path)
    tic = perf_counter()
    for step in range(start+1,steps+1):
        ids = rng.choice(fit.index,8,p=prob)
        j = rng.integers(1,10,8)
        args,prev,e,p = source.get(ids,j)
        q = net(*args)
        residual = prev if mode=="parent" else e
        pred = response(native,args[3],q,True) if mode=="tangent" else q
        scale = wave(args[0]).square().mean((1,2,3,4)).clamp_min(.005**2)
        loss = ((wave(residual)-pred).square().mean((1,2,3,4))/scale).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(net.parameters(),2.))
        if not np.isfinite(grad):
            raise FloatingPointError(step)
        optim.step()
        sched.step()
        progress.append(dict(step=step,loss=float(loss.detach()),grad=grad,source_ids=ids.tolist(),ages=j.tolist()))
        if step%100==0 or step==steps:
            val = evaluate(net,native,source,val_pairs,mode)
            vv = macro(val)
            metric = vv.mse-2*vv["dot"]+vv.power
            gain = 100*(vv.mse-metric)/vv.mse
            alpha = vv["dot"]/max(vv.power,1e-16)
            curves.append(dict(step=step,source_held_mse=metric,source_held_gain_pct=gain,source_scale=alpha))
            if metric<selected:
                selected=metric
                atomic_save(dict(model=net.state_dict(),mode=mode,seed=seed,step=step,alpha=float(alpha),
                                 held_Re=held,code_sha256=code_sha,backbone_sha256=sha(CHECKPOINT)),path)
            print(mode,seed,step,"source held",round(gain,4),"scale",round(alpha,4),flush=True)
        if step%50==0 or step==steps:
            atomic_save(dict(model=net.state_dict(),optimizer=optim.state_dict(),scheduler=sched.state_dict(),
                             step=step,steps=steps,best=selected,progress=progress,curve=curves,code_sha256=code_sha,
                             numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all()),resume)
    ck = torch.load(path,map_location="cuda")
    net.load_state_dict(ck["model"])
    rows = []
    for role,bank,pairs in (("source_held",source,val_pairs),("dev",dev,dev_pairs)):
        table=evaluate(net,native,bank,pairs,mode)
        for label,alpha in (("unit",1.),("source_scale",ck["alpha"])):
            rows.append(table.assign(role=role,mode=mode,seed=seed,scale=label,alpha=alpha,
                gain=2*alpha*table["dot"]-alpha**2*table.power,
                orthogonal_gain=2*alpha*table.ortho_dot-alpha**2*table.ortho_power,
                reversed_gain=2*alpha*table.reverse_dot-alpha**2*table.power))
    tab=pd.concat(rows,ignore_index=True)
    tag=f"full_residual_learned_tangent_{mode}_{seed}"
    tab.to_csv(ROOT/"results"/(tag+"_records.csv.gz"),index=False)
    pd.DataFrame(curves).to_csv(ROOT/"results"/(tag+"_curve.csv"),index=False)
    costs=dict(steps=steps,batch=8,parameters=sum(p.numel() for p in net.parameters()),
               selected_step=ck["step"],selected_alpha=ck["alpha"],train_files=fit.file.nunique(),
               held_files=valid.file.nunique(),validation_cases=len(val_pairs),seconds=perf_counter()-tic,
               optimization_tangent_draws=steps*8 if mode=="tangent" else 0,
               selection_tangent_draws=len(curves)*len(val_pairs) if mode!="direct" else 0,
               final_scoring_tangent_draws=(len(val_pairs)+len(dev_pairs)) if mode!="direct" else 0)
    (ROOT/"results"/(tag+"_cost.json")).write_text(json.dumps(costs,indent=2)+"\n")
    print(mode,"dev",tab.query('role=="dev" and scale=="source_scale"').groupby(["condition","file"])[
        ["gain","mse"]].mean().groupby("condition").mean().mean().to_dict(),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--steps",type=int,default=400)
    args = parser.parse_args()
    configure("cuda")
    native,source,dev=collect_banks()
    print("source and dev trajectories",len(source.meta),len(dev.meta),flush=True)
    for mode in args.modes:
        train(mode,args.seed,args.steps,native,source,dev)
