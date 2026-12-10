"""Fit matched within-file, exchanged-file and absolute utility objectives."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import load_pool, sample_scale
from readout_data import FIT
from utility_data import CROSSED, WITHIN, key_rows, label, legal_pairs, schedule
from utility_model import ANCHORS, ARMS, UtilityModel


HERE = Path(__file__).resolve().parent
SCREEN = HERE/"screen"
KEYS = ("x","h","combo","native","error","y")


def risk_loss(arm, pred, target):
    if arm=="point":
        return pred.new_zeros(()),pred.new_zeros(())
    simple = F.smooth_l1_loss(pred,target,beta=.35)
    if arm=="current_utility":
        return .15*simple,pred.new_zeros(())
    a,b = (CROSSED if arm=="cross_file" else WITHIN).T
    difference = F.smooth_l1_loss(pred[a]-pred[b],target[a]-target[b],beta=.35)
    return .05*simple+.10*difference,difference


def fit_arm(pool, plan, arm, scale, seed, out, info, target=label, objective=risk_loss, factory=UtilityModel):
    torch.manual_seed(seed)
    model = factory(scale,arm).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0005)
    stats = []
    for step,idx in enumerate(plan):
        x,h,c,q,e,y = (pool[k][idx] for k in KEYS)
        true = target(h,c,q,y,scale)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            result, utility, state = model(x,h,c,q,e)
        components = torch.stack([(result[a]-y).square().mean((0,1,3,4)) for a in ANCHORS])
        primary = components.mean()/scale**2
        auxiliary, contrast = objective(arm,utility.get("strong_history"),true)
        if step==0:
            assert torch.equal(result["strong_history"],h) and torch.equal(result["ordinary"],c)
        opt.zero_grad(set_to_none=True)
        (primary+auxiliary).backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        opt.step()
        with torch.no_grad():
            v = result["ordinary"]-c
            stats.append(dict(step=step,loss=float(primary),auxiliary=float(auxiliary),contrast=float(contrast),
                              mse=float(components.mean()),first=float(components[:,0].mean()),
                              early5=float(components[:,:5].mean()),late5=float(components[:,-5:].mean()),
                              correction_energy=float(v.square().mean()),alignment=float((v*(y-c)).mean()),
                              state_variance=float(state.float().var(dim=1).mean()),gradient=float(gradient),
                              context_gradient=float(model.head.context.weight.grad.norm())))
        if (step+1)%150==0:
            print(arm,seed,step+1,round(stats[-1]["mse"],8),round(stats[-1]["auxiliary"],6),flush=True)
    trace = pd.DataFrame(stats)
    assert np.isfinite(trace.to_numpy()).all() and trace.correction_energy.iloc[0]==0
    assert trace.correction_energy.iloc[1]>0 and trace.context_gradient.iloc[1:6].max()>0
    path = out/f"{arm}.pt"
    torch.save(model.state_dict(),path)
    trace.to_csv(out/f"{arm}_training.csv",index=False)
    path.with_suffix(".json").write_text(json.dumps(dict(
        arm=arm,seed=seed,scale=scale,updates=len(plan),weights=digest(path),
        implementation=digest(Path(inspect.getsourcefile(factory))),
        code=digest(Path(__file__)),data_module=digest(HERE/"utility_data.py"),trainable=sum(p.numel() for p in model.parameters()),
        draws=hashlib.sha256(plan.tobytes()).hexdigest(),fit=info,new_denoises=0,validation_selection=False,
    ),indent=2)+"\n")


def restore(root, seed, arm):
    path = root/str(seed)/f"{arm}.pt"
    info = json.loads(path.with_suffix(".json").read_text())
    assert info["weights"]==digest(path) and info["implementation"]==digest(HERE/"utility_model.py")
    model = UtilityModel(info["scale"],arm).cuda().eval()
    model.load_state_dict(torch.load(path,map_location="cpu"))
    return model,info


def main(a):
    device()
    native_defaults()
    pool,table,identity = load_pool(FIT)
    plan = schedule(table,a.steps,a.seed)
    legal_pairs(table,plan)
    assert len(table)==2199
    scale = float(sample_scale(pool["x"]).median())
    assert scale>1e-5
    output = a.output/str(a.seed)
    output.mkdir(parents=True,exist_ok=True)
    selected = pd.DataFrame([dict(step=t,slot=j,**g) for t,row in enumerate(plan)
                             for j,g in enumerate(key_rows(table.iloc[row]))])
    selected.to_csv(output/"training_pairs.csv.gz",index=False)
    fit = dict(roles=identity,available=len(table),evaluated_draws=len(selected),
               same_window_schedule=digest(output/"training_pairs.csv.gz"),
               observed_files=selected.groupby(["role","domain","file"]).ngroups)
    for arm in a.arms:
        fit_arm(pool,plan,arm,scale,a.seed,output,fit)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=SCREEN)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=900)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    main(p.parse_args())
