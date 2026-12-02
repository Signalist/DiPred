"""Learn the signed change of a remaining velocity error on consecutive physical windows."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from flow import sha
from .data import ROOT
from .full_residual_train import atomic_save
from .residual_change_data import TAG, cache_path

ARMS = ("evolve", "direct", "reset", "flat", "oracle", "oracle_direct", "oracle_flat")
STEPS = 480
BATCH = 8


class ChangeHead(nn.Module):
    def __init__(self, width, arm):
        super().__init__()
        self.arm = arm
        self.net = nn.Sequential(nn.Conv3d(10,width,(3,5,5),padding=(1,2,2)), nn.SiLU(),
                                 nn.Conv3d(width,width,3,padding=(1,2,2),dilation=(1,2,2)), nn.SiLU(),
                                 nn.Conv3d(width,2,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, previous):
        if previous is None or self.arm == "reset":
            previous = torch.zeros_like(x[:, :2])
        if self.arm in ("flat","oracle_flat"):
            previous = previous.mean(2, keepdim=True).expand_as(previous)
        inputs = torch.cat((x,previous),dim=1).contiguous(memory_format=torch.channels_last_3d)
        delta = self.net(inputs)
        if self.arm in ("direct", "reset", "oracle_direct", "oracle_flat"):
            return delta
        return delta + previous[:,:,-1:]


def files(seed, arm, width):
    stem = f"{TAG}_{arm}_w{width}_{seed}"
    return ROOT/"weights"/(stem+".pt"), ROOT/"weights"/(stem+"_resume.pt"), ROOT/"results"/(stem+"_curve.csv")


def dataset(seed, role):
    path = cache_path(seed,role)
    manifest = json.loads((ROOT/"results"/f"{TAG}_{seed}_{role}_inputs.json").read_text())
    assert manifest["cache_sha256"] == sha(path)
    d = torch.load(path,map_location="cpu")
    assert d["config"]["pool"] == manifest["pool"]
    return {k:v.cuda() if isinstance(v,torch.Tensor) else v for k,v in d.items()}


def schedule(cases, seed):
    cond = np.array([r[2] for r in cases])
    levels, counts = np.unique(cond,return_counts=True)
    prob = np.array([1 / counts[np.where(levels==c)[0][0]] for c in cond])
    rng = np.random.default_rng(seed+1907)
    return [(rng.choice(len(cases),BATCH,p=prob/prob.sum()).tolist(),
             int(rng.integers(0,8))) for _ in range(STEPS)]


def state_for(net, estimate, label):
    return label if net.arm.startswith("oracle") else estimate


def error_terms(estimate, target, previous, past_target):
    level = (estimate-target).square().mean()
    if past_target is None:
        return level, level
    delta = (target-past_target[:,:,-1:])
    predicted = (estimate-previous[:,:,-1:])
    return level, (predicted-delta).square().mean()


def per_case(v):
    return v.mean((1,2,3,4))


def measure(v, e, previous, past, base):
    # e and v contain means of each five-frame segment. Their energy difference
    # maps exactly to the full-field MSE change when v is repeated within segments.
    difference = e if past is None else e-past[:,:,-1:]
    step = v if previous is None else v-previous[:,:,-1:]
    wave = lambda z:z-z.mean(2,keepdim=True)
    gain = 2*v*e-v.square()
    return torch.stack((base,per_case(gain),per_case(2*wave(v)*wave(e)-wave(v).square()),
                        per_case(difference.square()), per_case((step-difference).square()),
                        per_case(e.square()),per_case((v-e).square()),
                        per_case(step*difference),per_case(step.square())),1)


@torch.inference_mode()
def assess(net, ds):
    rows=[]
    cases = ds["config"]["episodes"]
    for i in range(0,len(cases),8):
        x, e, base = (ds[k][i:i+8] for k in ("x","e","mse"))
        estimate=past=None
        for j in range(10):
            prev=state_for(net,estimate,past)
            value=net(x[:,j],prev)
            numbers=measure(value,e[:,j],prev,past,base[:,j]).cpu().tolist()
            for (file,origin,re),values in zip(cases[i:i+8],numbers):
                rows.append(dict(file=file,origin=origin,condition=re,t=j*20,**dict(zip(
                    ("base","gain","wave_gain","delta_energy","delta_error","level_energy","level_error","delta_dot","step_energy"),values))))
            estimate,past=value,e[:,j]
    return pd.DataFrame(rows)


def aggregate(rows):
    x = rows[rows.t>=20].groupby(["condition","file"]).mean(numeric_only=True).groupby(level=0).mean().mean()
    return dict(gain_pct=100*x.gain/x.base, wave_pp=100*x.wave_gain/x.base,
                change_r2_pct=100*(1-x.delta_error/x.delta_energy),
                change_cos=x.delta_dot/(x.delta_energy*x.step_energy)**.5 if x.step_energy>0 else 0.)


def fit(seed, arm, width, train, dev, plan):
    torch.manual_seed(seed)
    net=ChangeHead(width,arm).to(device="cuda",memory_format=torch.channels_last_3d)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00003)
    selected,resume,log=files(seed,arm,width)
    config=dict(seed=seed,arm=arm,width=width,updates=STEPS,batch=BATCH,
                code=sha(Path(__file__)),dataset_source=train["config"]["source"],pool=train["config"]["pool"],
                schedule=hashlib.sha256(json.dumps(plan).encode()).hexdigest(),
                params=sum(p.numel() for p in net.parameters()))
    first,best,seconds=0,-float("inf"),0.
    curve=[]
    if resume.exists():
        state=torch.load(resume,map_location="cpu")
        archived="108d86fdcaa232c40afc51b544fc1f3121c778db50079e33c4722a3eb45e57af"
        if arm in ARMS[:5] and state["config"]["code"]==archived:
            config["code"]=archived
        assert state["config"]==config
        first,best,seconds,curve=[state[k] for k in ("step","best","seconds","curve")]
        net.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"]);sched.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"]);torch.cuda.set_rng_state_all(state["cuda_rng"])
    start=perf_counter(); losses=[]
    for step in range(first+1,STEPS+1):
        ids,burn=plan[step-1]
        x,e=train["x"][ids,:burn+3],train["e"][ids,:burn+3]
        estimate=past=None
        with torch.no_grad():
            for j in range(burn):
                estimate=net(x[:,j],state_for(net,estimate,past));past=e[:,j]
        opt.zero_grad(set_to_none=True)
        loss=0.
        for j in range(burn,burn+3):
            prev=state_for(net,estimate,past)
            v=net(x[:,j],prev)
            level,change=error_terms(v,e[:,j],prev,past)
            loss=loss+(level+.5*change)/3
            estimate,past=v,e[:,j]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step();sched.step();losses.append(float(loss.detach()))
        if step%160==0:
            seconds+=perf_counter()-start
            stats=aggregate(assess(net,dev))
            curve.append(dict(step=step,train_loss=np.mean(losses),seconds=seconds,**stats))
            losses.clear()
            if stats["gain_pct"]>best:
                best=stats["gain_pct"]
                atomic_save(dict(config=config,step=step,model=net.state_dict(),development=stats),selected)
            atomic_save(dict(config=config,step=step,best=best,seconds=seconds,curve=curve,model=net.state_dict(),
                             optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all()),resume)
            pd.DataFrame(curve).to_csv(log,index=False)
            print(seed,arm,width,step,stats,flush=True)
            start=perf_counter()
    net.load_state_dict(torch.load(selected,map_location="cpu")["model"])
    for name,ds in (("fit",train),("dev",dev)):
        out=assess(net,ds)
        out.assign(arm=arm,width=width,seed=seed,weight_sha256=sha(selected)).to_csv(
            ROOT/"results"/f"{TAG}_{arm}_w{width}_{seed}_{name}.csv.gz",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--width",type=int,default=12)
    args=p.parse_args()
    from reliability.backbone import configure
    configure()
    for seed in args.seeds:
        train,dev=(dataset(seed,role) for role in ("fit","dev"))
        plan=schedule(train["config"]["episodes"],seed)
        for arm in args.arms:
            fit(seed,arm,args.width,train,dev,plan)
