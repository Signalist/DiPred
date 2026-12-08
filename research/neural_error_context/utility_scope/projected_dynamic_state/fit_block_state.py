"""Train a zero-increment field update using the true twenty-frame loss."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from block_data import AXES, HERE, OUT as AUDIT, assemble, blocks, project, temporal_smooth_delta
from fit_dynamic import setup
from fit_members import HERE as MEMBER_ROOT, STAGES
from fit_phase import GZIP, output_rows, save, trusted
from fit_shear_transfer import OUT as SHEAR
from kinematics_data import digest
from state_head import ARMS, BlockHead, forecast, pack

OUT = HERE/"fit"
SEEDS = (42,7,109)
INITIAL = ("signed_recurrent","signed_parallel","motion_recurrent")


def optimize(folder,pack,y,scale,schedule,arm,seed,fingerprint):
    if (folder/"receipt.json").exists():
        receipt = trusted(folder,"train.csv")
        assert receipt["definition"]==fingerprint
        return
    folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    model = BlockHead(pack.phase.shared.shape[1]).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.001)
    trace = []
    start = perf_counter()
    for j,b in enumerate(schedule,1):
        idx = torch.as_tensor(b,device=y.device)
        point,d,z = model(pack,idx,arm)
        truth = y[idx]
        lead = (point-truth).square().mean((1,3,4))
        loss = (lead.mean(1)/scale[idx]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        layers = (model.decode[-1],model.query[0],model.key,model.value,model.initialize,model.transition,model.gate)
        grads = [p.weight.grad.norm() for p in layers]
        if j==1:
            assert torch.equal(point,pack.anchor[idx]) and grads[0]>0
        if j==2:
            assert min(grads)>0
        opt.step()
        delta = blocks(d)
        pp = (delta*pack.unit[idx]).mean(AXES).abs().max()
        mu = delta.mean(3).abs().max()
        assert pp<2e-6 and mu<2e-6
        v = (loss,lead.mean(),lead[:,0].mean(),lead[:,:5].mean(),lead[:,-5:].mean(),d.square().mean(),
             (2*(truth-pack.anchor[idx])*d).mean(),z.var(unbiased=False),g,pp,mu,*grads)
        trace.append([j,perf_counter()-start,*torch.stack(v).detach().cpu().tolist()])
        if j in STAGES:
            torch.save(model.state_dict(),folder/f"step{j}.pt")
    names = ("step","seconds","objective","mse","first","early5","late5","action_energy","twice_alignment",
             "state_variance","gradient","max_inner","max_block_mean","output_gradient","query_gradient","key_gradient",
             "value_gradient","init_gradient","transition_gradient","gate_gradient")
    t = pd.DataFrame(trace,columns=names)
    assert np.isfinite(t.to_numpy()).all()
    t.to_csv(folder/"train.csv",index=False)
    save(folder,definition=fingerprint,arm=arm,seed=seed,steps=len(schedule),windows_presented=schedule.size,
         unique_windows=len(np.unique(schedule)),parameters=sum(p.numel() for p in model.parameters()),
         entire_window_unroll=True,new_native_denoises=0,new_confirmation_opened=0)


def run(seed,arms):
    audit = trusted(AUDIT,"summary.csv")
    source,held,alpha,scale,identity = assemble()
    assert json.dumps(audit["data"],sort_keys=True)==json.dumps(identity,sort_keys=True)
    meta,data,points = source
    original = SHEAR/str(seed)
    trusted(original,"draws.csv.gz")
    draw_table = pd.read_csv(original/"draws.csv.gz")
    draw = draw_table.source_index.to_numpy().reshape(-1,8)
    y = data["y"].cuda()
    w = y.new_tensor(meta.domain.map(scale).to_numpy())
    target = OUT/str(seed)
    target.mkdir(parents=True,exist_ok=True)
    definition = target/"definition.json"
    names = ("fit_block_state.py","state_head.py","block_data.py","PROTOCOL.md")
    write(definition,dict(code={name:digest(HERE/name) for name in names},data=identity,seed=seed,scale=scale,
                          draws=digest(original/"draws.csv.gz"),audit=digest(AUDIT/"receipt.json"),source_fold_seed=42,
                          endpoint_seed=42,stages=list(STAGES)))
    p = pack(meta,data,points,alpha)
    held_cases = [(r,b,pts,pack(r,b,pts,alpha)) for r,b,pts in held]
    ref_rows = []
    for r,b,pts,unit in held_cases:
        points = dict(zip(("history_endpoint","native_endpoint"),pts))
        points.update({k:b[k] for k in ("native","simple_refit","strict_history","strong_direct","fforma6","empirical","past_mean","persistence")})
        points["constant_blend"] = unit.anchor.cpu()
        smooth = project(temporal_smooth_delta(unit.anchor),unit.unit)
        points["projected_temporal_smooth"] = (unit.anchor+audit["full_source_smoothing"]*smooth).cpu()
        for name,velocity in points.items():
            output_rows(ref_rows,r,name,0,seed,velocity,b["y"],unit.anchor.cpu())
    earlier = MEMBER_ROOT/"fits_42"
    trusted(earlier,"references.csv.gz")
    dated = pd.read_csv(earlier/"references.csv.gz",low_memory=False).query('arm in ["prior_odd","prior_final"]')
    refs = pd.concat([pd.DataFrame(ref_rows),dated.assign(seed=seed)],ignore_index=True)
    refs.to_csv(target/"references.csv.gz",index=False,compression=GZIP)
    for arm in arms:
        live = p if arm!="history_query_recurrent" else pack(meta,data,source[2],alpha,history_query=True)
        deploy = held_cases if arm!="history_query_recurrent" else [(r,b,pts,pack(r,b,pts,alpha,history_query=True)) for r,b,pts,_ in held_cases]
        folder = target/arm
        optimize(folder,live,y,w,draw,arm,seed,digest(definition))
        at_lead = []
        for j in STAGES:
            trusted(folder,f"step{j}.pt")
            head = BlockHead(live.phase.shared.shape[1]).cuda().eval()
            head.load_state_dict(torch.load(folder/f"step{j}.pt",map_location="cpu",weights_only=True))
            for r,b,_,p_held in deploy:
                a = forecast(head,p_held,arm).cpu()
                output_rows(at_lead,r,arm,j,seed,a,b["y"],p_held.anchor.cpu())
        pd.DataFrame(at_lead).to_csv(target/f"{arm}_physical_leads.csv.gz",index=False,compression=GZIP)
        print(seed,arm,len(draw),flush=True)
    built = {arm:digest(target/arm/"receipt.json") for arm in ARMS if (target/arm/"receipt.json").is_file()}
    save(target,definition=digest(definition),fits=built,updates=len(draw)*len(built),
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=SEEDS,default=42)
    cli.add_argument("--arms",choices=tuple(ARMS),nargs="+",default=INITIAL)
    args = cli.parse_args()
    setup()
    run(args.seed,args.arms)
