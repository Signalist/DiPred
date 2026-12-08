"""Isolate the learnable first-lead direction under matched legal observations."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from audit_coverage import write
from block_data import assemble
from context_data import MOTION,SIGNED
from continuous_head import prepare
from fit_continuous import HERE,OUT as CONTINUOUS,STAGES
from fit_dynamic import setup
from fit_phase import GZIP,save,trusted
from fit_shear_transfer import OUT as SOURCE
from kinematics_data import digest
from score_phase import pairs

OUT = HERE/"first_probe"
ARMS = ("signed","motion","magnitude")


class Spatial(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.layer = nn.Sequential(nn.Conv2d(c,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,8,1))
        nn.init.zeros_(self.layer[-1].weight)
        nn.init.zeros_(self.layer[-1].bias)

    def forward(self,x,scale):
        return F.interpolate(F.pixel_shuffle(self.layer(x),2),size=(32,64),mode="bilinear",align_corners=False)*scale


@torch.no_grad()
def features(rows,b,points,alpha,anchor):
    p,_ = prepare(rows,b,points,alpha,anchor)
    scale = p.features.phase.scale
    common = (b["x"][:,:,-4:].cuda(),p.anchor[:,:,:4],b["native"][:,:,:4].cuda(),p.raw_difference[:,:,:4])
    shared = [(F.avg_pool3d(a,(1,4,4))/scale).asinh().flatten(1,2) for a in common]
    exact = p.features.phase.support[SIGNED]
    motion = p.features.phase.support[MOTION]
    mag = exact.sinh().square().sum(1,keepdim=True).sqrt().asinh()
    amplitude = torch.cat((mag,torch.zeros_like(mag)),1)
    data = {k:torch.cat((*shared,v.flatten(1,2)),1) for k,v in zip(ARMS,(exact,motion,amplitude))}
    refs = dict(frozen_selector=p.anchor[:,:,0].cpu(),history_endpoint=points[0][:,:,0],native_endpoint=points[1][:,:,0],
                strict_history=b["strict_history"][:,:,0],native=b["native"][:,:,0],simple_refit=b["simple_refit"][:,:,0])
    return data,scale[:,:,0],refs


def optimize(folder,x,scale,target,sc,draw,seed,arm,identity):
    if (folder/"receipt.json").is_file():
        assert trusted(folder,"train.csv")["definition"]==identity
        return
    folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    net = Spatial(x.shape[1]).cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.001)
    trace = []
    for i,choice in enumerate(draw,1):
        indexes = torch.as_tensor(choice,device=x.device)
        d = net(x[indexes],scale[indexes])
        y = target[indexes]
        v = (d-y).square().mean((1,2,3))
        loss = (v/sc[indexes]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(),.8)
        if i==1:
            assert not d.count_nonzero() and net.layer[-1].weight.grad.norm()>0
        if i==2:
            assert net.layer[0].weight.grad.norm()>0
        opt.step()
        trace.append([i,loss.item(),v.mean().item(),grad.item(),d.square().mean().item(),(2*d*y).mean().item()])
        if i in STAGES:
            torch.save(net.state_dict(),folder/f"step{i}.pt")
    t = pd.DataFrame(trace,columns=("step","objective","mse","gradient","energy","alignment"))
    assert np.isfinite(t.to_numpy()).all()
    t.to_csv(folder/"train.csv",index=False)
    save(folder,definition=identity,steps=len(trace),parameters=sum(p.numel() for p in net.parameters()),
         arm=arm,seed=seed,new_native_denoises=0,new_confirmation_opened=0)


@torch.inference_mode()
def score(net,x,scale):
    return torch.cat([net(a,b).cpu() for a,b in zip(x.split(24),scale.split(24))])


def run(seeds):
    OUT.mkdir(exist_ok=True)
    (r,b,p),held,alpha,_,identity = assemble()
    anchor = json.loads((SOURCE/"42"/"definition.json").read_text())["anchor"]
    x,scale,refs = features(r,b,p,alpha,anchor)
    y = (b["y"][:,:,0]-refs["frozen_selector"]).cuda()
    weights = r.assign(risk=y.square().mean((1,2,3)).cpu().numpy()).groupby(["domain","file"]).risk.mean().groupby(level=0).mean().to_dict()
    sc = y.new_tensor(r.domain.map(weights).to_numpy())
    held = [(h,g,*features(h,g,v,alpha,anchor)) for h,g,v in held]
    all_rows,ids = [],{}
    cols = ["domain","panel","file","member","origin","input_sha256"]
    for seed in seeds:
        root = OUT/str(seed)
        root.mkdir(exist_ok=True)
        archive = SOURCE/str(seed)
        trusted(archive,"draws.csv.gz")
        draw = pd.read_csv(archive/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
        path = root/"definition.json"
        write(path,dict(code=digest(Path(__file__)),protocol=digest(HERE/"FIRST_LEAD_PROTOCOL.md"),source=identity,
                        scale=weights,draw=digest(archive/"draws.csv.gz"),seed=seed,true_first_target_source_only=True))
        all_arms = {}
        result = []
        for arm in ARMS:
            folder = root/arm
            optimize(folder,x[arm],scale,y,sc,draw,seed,arm,digest(path))
            all_arms[arm] = digest(folder/"receipt.json")
            for step in STAGES:
                trusted(folder,f"step{step}.pt")
                model = Spatial(x[arm].shape[1]).cuda().eval()
                model.load_state_dict(torch.load(folder/f"step{step}.pt",map_location="cpu",weights_only=True))
                for rows,bank,a,s,z in held:
                    truth = bank["y"][:,:,0]
                    delta = score(model,a[arm],s)
                    e = truth-z["frozen_selector"]
                    v = (e-delta).square().mean((1,2,3)).numpy()
                    result.append(rows[cols].assign(arm=arm,checkpoint=step,seed=seed,mse=v,
                                  energy=delta.square().mean((1,2,3)).numpy(),alignment=(2*e*delta).mean((1,2,3)).numpy()))
        for h,g,_,_,refs in held:
            truth = g["y"][:,:,0]
            for name,value in refs.items():
                ms = (truth-value).square().mean((1,2,3)).numpy()
                for ck in STAGES:
                    result.append(h[cols].assign(arm=name,checkpoint=ck,seed=seed,mse=ms))
        fixed = CONTINUOUS_SOURCE/str(seed)
        for mode in ("signed_parallel","boundary_parallel"):
            f = f"{mode}_physical.csv.gz"
            trusted(fixed,f)
            ray = pd.read_csv(fixed/f,low_memory=False).query('lead==1')
            result.append(ray[[*cols,"checkpoint","seed","mse"]].assign(arm="joint_"+mode))
        q = pd.concat(result,ignore_index=True)
        q.to_csv(root/"first_physical.csv.gz",index=False,compression=GZIP)
        save(root,definition=digest(path),fits=all_arms,updates=len(ARMS)*len(draw),new_native_denoises=0,new_confirmation_opened=0)
        ids[seed] = digest(root/"receipt.json")
        all_rows.append(q)
        print(seed,len(draw),flush=True)
    data = pd.concat(all_rows,ignore_index=True)
    data.to_csv(OUT/"first_physical.csv.gz",index=False,compression=GZIP)
    dims = ["domain","panel","checkpoint","seed"]
    records = pd.concat((data.assign(seed=data.seed.astype(str)),data.assign(seed="mean_seed")),ignore_index=True)
    f = records.groupby([*dims,"arm","file"]).mse.mean().to_frame()
    results = []
    rng = np.random.default_rng(109237)
    for level,d in f.groupby(level=dims):
        table = d.droplevel(dims)
        for s in ARMS:
            for z in table.index.get_level_values("arm").unique():
                if z==s:
                    continue
                result = pairs(table.xs(s,level="arm"),table.xs(z,level="arm"),"mse",rng)
                if result:
                    results.append(dict(zip(dims,level),arm=s,reference=z,**result))
    out = pd.DataFrame(results)
    out.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=digest(Path(__file__)),fit=ids,seeds=seeds,source_first_lead_probe_only=True,
         updates=len(ids)*len(ARMS)*len(draw),new_native_denoises=0,new_confirmation_opened=0)
    print(out.query('seed=="mean_seed" and checkpoint==480 and domain!="source" and arm=="signed" and reference in ("frozen_selector","motion","magnitude","strict_history")')[
          ["domain","panel","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    from fit_continuous import OUT as CONTINUOUS_SOURCE

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=[42])
    x = cli.parse_args()
    setup()
    run(x.seeds)
