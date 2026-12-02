"""Learn signed latent transport between physical frames of a single DiPred trajectory."""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, sha
from .boundary_time_corrector import score, summarize
from .data import ROOT
from .full_residual import draw
from .full_residual_train import atomic_save
from .parent_error_state import BATCH, SEEDS, STEPS, Trajectories, schedule
from .simple_res_dynamics import SCALE

TAG = "neighbor_frame_corrector"
ARMS = ("prior_frame", "same_frame")
R = ROOT / "results"
LAG = 4
PATCH_SCALE = 4
QUERY_DIM = 4


def neighborhoods(field):
    b,c,t,h,w = field.shape
    images = field.permute(0,2,1,3,4).reshape(b*t,c,h,w)
    values = F.unfold(images,3,padding=1)
    return values.reshape(b,t,c,9,h,w).permute(0,2,1,3,4,5)


class NeighborCorrector(nn.Module):
    def __init__(self, std, width, arm):
        super().__init__()
        self.arm = arm
        self.action = "normal"
        self.register_buffer("units", SCALE/std.detach().clone())
        self.encoder = nn.Sequential(nn.Conv3d(2,width,3,padding=1),nn.SiLU())
        self.query = nn.Conv3d(width,QUERY_DIM,1)
        self.key = nn.Conv3d(width,QUERY_DIM,1)
        self.value = nn.Conv3d(width,width,1)
        self.offset_logits = nn.Parameter(torch.zeros(1,1,9,1,1))
        self.local = nn.Sequential(nn.Conv3d(4,width,(3,5,5),padding=(1,2,2)),nn.SiLU())
        self.decoder = nn.Sequential(nn.Conv3d(2*width,width,3,padding=1),nn.SiLU(),nn.Conv3d(width,2,1))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def messages(self, history, raw):
        frames = torch.cat((history,raw),dim=2)
        pooled = F.avg_pool3d(frames,(1,PATCH_SCALE,PATCH_SCALE))
        features = self.encoder(pooled.contiguous(memory_format=torch.channels_last_3d))
        current = features[:,:,20:]
        donors = features[:,:,20-LAG:40-LAG] if self.arm=="prior_frame" else current
        q = self.query(current)
        k = neighborhoods(self.key(donors))
        v = neighborhoods(self.value(donors))
        if self.action=="center":
            return v[:,:,:,4]
        logits = (q.unsqueeze(3)*k).sum(dim=1)*QUERY_DIM**-.5 + self.offset_logits
        valid = neighborhoods(torch.ones_like(q[:1,:1,:1]))[0,0,0].to(torch.bool)
        if self.action=="uniform":
            logits = torch.zeros_like(logits)
        weights = logits.masked_fill(~valid,torch.finfo(logits.dtype).min).softmax(dim=2)
        if self.action=="reverse":
            reflected = weights.unflatten(2,(3,3)).flip(3).flatten(2,3)
            weights = torch.where(valid.all(0),reflected,weights)
        return (v*weights.unsqueeze(1)).sum(dim=3)

    def correct(self, history, raw):
        data = torch.cat((history,raw),dim=1).contiguous(memory_format=torch.channels_last_3d)
        local = self.local(data)
        message = F.interpolate(self.messages(history,raw),size=local.shape[2:],mode="trilinear",align_corners=False)
        x = torch.cat((local,message),dim=1).contiguous(memory_format=torch.channels_last_3d)
        return self.decoder(x)

    def forward(self, fields):
        previous_raw, previous_correction, raw, _ = fields.chunk(4,dim=1)
        history = previous_raw+self.units*previous_correction
        return self.correct(history,raw)


def release(model, native, history):
    raw = draw(native,history)
    x,p = [(v-native.mean)/native.std for v in (history,raw)]
    return (raw+SCALE*model.correct(x,p)).contiguous()


def paths(arm, seed, width):
    key = f"{TAG}_{arm}_{seed}_w{width}"
    return ROOT/"weights"/f"{key}.pt",ROOT/"weights"/f"{key}_resume.pt",R/f"{key}_curve.csv"


def build(arm, seed, width, std):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return NeighborCorrector(std,width,arm).to(device="cuda",memory_format=torch.channels_last_3d)


def fit_readout(arm, seed, width, std, fit, dev):
    plan = schedule(fit,seed)
    source = Path(__file__)
    cfg = dict(arm=arm,seed=seed,width=width,steps=STEPS,batch=BATCH,
               code=sha(source),fit=fit.digest,dev=dev.digest,lag=LAG,
               schedule=hashlib.sha256(np.stack([np.stack(pair) for pair in plan]).tobytes()).hexdigest())
    net = build(arm,seed,width,std)
    cfg["params"] = sum(v.numel() for v in net.parameters())
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1.e-5)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00005)
    best_file,resume,curve_file = paths(arm,seed,width)
    last,best,elapsed,curve = 0,float("inf"),0.,[]
    if resume.exists():
        ck = torch.load(resume,map_location="cpu")
        assert ck["config"]==cfg
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        lr.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state_all(ck["cuda_rng"])
        last,best,elapsed,curve = [ck[k] for k in ("step","best","seconds","curve")]
    tick=perf_counter()
    values=[]
    for step,(ids,j) in enumerate(plan[last:],last+1):
        x,target,*_ = fit.batch(torch.as_tensor(ids,device="cuda"),torch.as_tensor(j,device="cuda"))
        opt.zero_grad(set_to_none=True)
        loss=(net(x)-target).square().mean()
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        lr.step()
        values.append((float(loss.detach()),float(grad)))
        if step%80==0:
            elapsed += perf_counter()-tick
            result=summarize(score(net,dev))
            train_mse,gradient=np.mean(values,axis=0)
            curve.append(dict(step=step,seconds=elapsed,train_mse=train_mse,grad=gradient,**result))
            if result["mse"]<best:
                best=result["mse"]
                atomic_save(dict(config=cfg,step=step,model=net.state_dict(),dev=result),best_file)
            atomic_save(dict(config=cfg,step=step,best=best,seconds=elapsed,curve=curve,model=net.state_dict(),
                             optimizer=opt.state_dict(),scheduler=lr.state_dict(),rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all()),resume)
            pd.DataFrame(curve).to_csv(curve_file,index=False)
            print(arm,seed,width,step,result,flush=True)
            values.clear()
            tick=perf_counter()


def score_readout(arm, seed, width, std, data, role):
    best,resume,_=paths(arm,seed,width)
    assert torch.load(resume,map_location="cpu")["step"]==STEPS
    ck=torch.load(best,map_location="cpu")
    assert ck["config"][role]==data.digest
    model=build(arm,seed,width,std).eval()
    model.load_state_dict(ck["model"])
    for action in (("normal","center","uniform","reverse") if arm=="prior_frame" and role=="dev" else ("normal",)):
        model.action=action
        rows=score(model,data).assign(weight_sha256=sha(best))
        key=f"{TAG}_{arm}_{seed}_w{width}_{role}_{action}"
        rows.to_csv(R/f"{key}.csv.gz",index=False)
        print(key,summarize(rows),flush=True)


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=("train","score"))
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    parser.add_argument("--widths",nargs="+",type=int,default=(12,))
    parser.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    args=parser.parse_args()
    std=torch.load(CHECKPOINT,map_location="cpu")["normalization"]["std"].cuda()
    for seed in args.seeds:
        fit,dev=[Trajectories(seed,role,std) for role in ("fit","dev")]
        for width in args.widths:
            for arm in args.arms:
                if args.task=="train":
                    fit_readout(arm,seed,width,std,fit,dev)
                else:
                    score_readout(arm,seed,width,std,fit,"fit")
                    score_readout(arm,seed,width,std,dev,"dev")
