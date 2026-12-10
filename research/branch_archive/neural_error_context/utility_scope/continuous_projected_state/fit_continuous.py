"""Fit continuous field states on the locked twenty-frame physical loss."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from block_data import AXES,assemble,blocks
from continuous_head import MODES,PILOT,ContinuousHead,issue,prepare,replace_query
from fit_block_state import SEEDS
from fit_dynamic import setup
from fit_phase import GZIP,output_rows,save,trusted
from fit_shear_transfer import OUT as SCHEDULE
from kinematics_data import digest
from replay_slow_anchor import OUT as PRIOR

HERE = Path(__file__).resolve().parent
OUT = HERE/"fits"
STAGES = (240,480)
EDGE_LEADS = (6,11,16)


def train(root,data,truth,weights,draw,mode,seed,spec,stages):
    if (root/"receipt.json").is_file():
        assert trusted(root,"train.csv")["definition"]==spec
        return
    root.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    model = ContinuousHead(data.features.phase.shared.shape[1]).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.001)
    start = perf_counter()
    history = []
    for step,b in enumerate(draw,1):
        index = torch.as_tensor(b,device=truth.device)
        point,d,state,low = model(data,index,mode)
        target = truth[index]
        risk = (point-target).square().mean((1,3,4))
        objective = (risk.mean(1)/weights[index]).mean()
        opt.zero_grad(set_to_none=True)
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        channels = (model.decode[-1],model.initialize,model.transition,model.key,model.value)
        gradients = [layer.weight.grad.norm() for layer in channels]
        if step==1:
            assert torch.equal(point,data.anchor[index]) and gradients[0]>0
        if step==2:
            assert min(gradients)>0
        opt.step()
        bdir = blocks(data.raw_difference[index])
        unit = bdir/bdir.square().mean(AXES,keepdim=True).clamp_min(1e-20).sqrt()
        inner = (blocks(d)*unit).mean(AXES).abs().max()
        residual_mean = d.mean(2).abs().max()
        assert inner<3e-6 and residual_mean<3e-6,(mode,step,inner,residual_mean)
        high = d-low
        error = target-data.anchor[index]
        measures = (objective,risk.mean(),risk[:,0].mean(),risk[:,:5].mean(),risk[:,-5:].mean(),
                    high.square().mean(),low.square().mean(),2*(high*low).mean(),2*(error*high).mean(),
                    2*(error*low).mean(),state.var(unbiased=False),norm,inner,residual_mean,*gradients)
        history.append([step,perf_counter()-start,*torch.stack(measures).detach().cpu().tolist()])
        if step in stages:
            torch.save(model.state_dict(),root/f"step{step}.pt")
    columns = ("step","seconds","objective","mse","first","early5","late5","fast_energy","slow_energy","cross_energy",
               "fast_alignment","slow_alignment","state_variance","gradient","block_inner_max","window_mean_max",
               "output_grad","initial_grad","state_grad","key_grad","value_grad")
    t = pd.DataFrame(history,columns=columns)
    assert np.isfinite(t.to_numpy()).all()
    t.to_csv(root/"train.csv",index=False)
    save(root,definition=spec,parameters=sum(p.numel() for p in model.parameters()),steps=len(draw),
         windows_presented=draw.size,original_windows=len(np.unique(draw)),seed=seed,mode=mode,
         new_native_denoises=0,new_confirmation_opened=0)


def edges(rows,incumbent,point,truth,mode,stage,seed):
    names = ["domain","panel","file","member","origin","rate","input_sha256"]
    a,b = ((truth-u).diff(dim=2).square().mean((1,3,4)).numpy() for u in (incumbent,point))
    return [rows[names].assign(arm=mode,checkpoint=stage,seed=seed,lead=j+2,crosses=j+2 in EDGE_LEADS,
             incumbent=a[:,j],point=b[:,j]) for j in range(19)]


def components(r,y,a,z,slow,mode,stage,seed):
    fast = z-slow
    e = y-a
    norm = lambda v:v.mean((1,2,3,4)).numpy()
    keys = ["domain","panel","file","member","origin","rate","input_sha256"]
    return r[keys].assign(arm=mode,checkpoint=stage,seed=seed,base=norm(e.square()),
                          fast_alignment=2*norm(e*fast),slow_alignment=2*norm(e*slow),
                          fast_energy=norm(fast.square()),slow_energy=norm(slow.square()),
                          cross_energy=2*norm(fast*slow),gain=norm(e.square()-(e-z).square()))


def run(seed,arms,max_steps):
    (rs,bank,points),dev,alpha,scales,identity = assemble()
    source = SCHEDULE/str(seed)
    trusted(source,"draws.csv.gz")
    draw = pd.read_csv(source/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    assert max_steps%len(draw)==0
    stages = (*STAGES,max_steps) if max_steps>480 else STAGES
    schedule = np.tile(draw,(max_steps//len(draw),1))
    anchor = json.loads((SCHEDULE/"42"/"definition.json").read_text())["anchor"]
    root = OUT/str(seed) if max_steps==480 else HERE/f"budget_{max_steps}"/str(seed)
    root.mkdir(parents=True,exist_ok=True)
    spec = root/"definition.json"
    code = ("fit_continuous.py","continuous_head.py","PROTOCOL.md")
    prev = trusted(PRIOR,"selector_physical_leads.csv.gz")
    write(spec,dict(code={f:digest(HERE/f) for f in code},data=identity,seed=seed,stages=stages,scales=scales,
                    draws=digest(source/"draws.csv.gz"),endpoints_seed=42,source_original_folds=3,
                    frozen_selector=prev["products"]["selector_physical_leads.csv.gz"]))
    cached_selector = pd.read_csv(PRIOR/"selector_physical_leads.csv.gz",low_memory=False)
    known_risk = cached_selector.groupby("input_sha256").mse.mean()
    train_data,_ = prepare(rs,bank,points,alpha,anchor)
    y = bank["y"].cuda()
    weights = y.new_tensor(rs.domain.map(scales).to_numpy())
    fixed = []
    for r,b,ps in dev:
        packet,_ = prepare(r,b,ps,alpha,anchor)
        score = (packet.anchor.cpu()-b["y"]).square().mean((1,2,3,4)).numpy()
        np.testing.assert_allclose(score,known_risk.loc[r.input_sha256],atol=2e-8,rtol=3e-5)
        fixed.append((r,b,ps,packet))
    for name in arms:
        trained = root/name
        restricted = name=="history_query_parallel"
        p = train_data if not restricted else replace_query(train_data,rs,bank,points,alpha)
        eval_packs = [(r,b,q if not restricted else replace_query(q,r,b,pts,alpha)) for r,b,pts,q in fixed]
        train(trained,p,y,weights,schedule,name,seed,digest(spec),stages)
        results,detail,pairs = [],[],[]
        for step in stages:
            trusted(trained,f"step{step}.pt")
            model = ContinuousHead(p.features.phase.shared.shape[1]).cuda().eval()
            model.load_state_dict(torch.load(trained/f"step{step}.pt",map_location="cpu",weights_only=True))
            for r,b,q in eval_packs:
                forecast,delta,low = issue(model,q,name)
                fixed_point = q.anchor.cpu()
                output_rows(results,r,name,step,seed,forecast,b["y"],fixed_point)
                detail.append(components(r,b["y"],fixed_point,delta,low,name,step,seed))
                pairs.extend(edges(r,fixed_point,forecast,b["y"],name,step,seed))
        pd.DataFrame(results).to_csv(root/f"{name}_physical.csv.gz",index=False,compression=GZIP)
        utility = pd.concat(detail,ignore_index=True)
        terms = utility.fast_alignment+utility.slow_alignment-utility.fast_energy-utility.slow_energy-utility.cross_energy
        np.testing.assert_allclose(utility.gain,terms,atol=3e-8,rtol=8e-4)
        utility.to_csv(root/f"{name}_components.csv.gz",index=False,compression=GZIP)
        pd.concat(pairs,ignore_index=True).to_csv(root/f"{name}_edges.csv.gz",index=False,compression=GZIP)
        print(seed,name,len(schedule),flush=True)
    fits = {name:digest(root/name/"receipt.json") for name in MODES if (root/name/"receipt.json").exists()}
    save(root,definition=digest(spec),fits=fits,steps_per_arm=len(schedule),updates=len(schedule)*len(fits),
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=SEEDS,default=42)
    cli.add_argument("--arms",nargs="+",choices=tuple(MODES),default=PILOT)
    cli.add_argument("--steps",type=int,choices=(480,960,1440),default=480)
    args = cli.parse_args()
    setup()
    run(args.seed,args.arms,args.steps)
