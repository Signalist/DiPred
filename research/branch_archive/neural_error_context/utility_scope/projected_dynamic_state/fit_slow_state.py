"""Fit matched field heads that also resolve variation between lead blocks."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from block_data import AXES, HERE, assemble, blocks
from fit_block_state import OUT as HIGH, SEEDS
from fit_dynamic import setup
from fit_members import STAGES
from fit_phase import GZIP, output_rows, save, trusted
from fit_shear_transfer import OUT as SHEAR
from kinematics_data import digest
from slow_state import SLOW_ARMS, SlowHead, slow_pack

OUT = HERE/"slow_fit"


def optimize(folder,p,truth,weights,draw,arm,seed,definition):
    if (folder/"receipt.json").is_file():
        assert trusted(folder,"train.csv")["definition"]==definition
        return
    folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    model = SlowHead(p.high.phase.shared.shape[1]).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.001)
    begin = perf_counter()
    trace = []
    for step,b in enumerate(draw,1):
        i = torch.as_tensor(b,device=truth.device)
        point,d,z,slow = model(p,i,arm)
        y = truth[i]
        leads = (point-y).square().mean((1,3,4))
        loss = (leads.mean(1)/weights[i]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        end = model.decode[-1].weight.grad.norm()
        state = model.transition.weight.grad.norm()
        if step==1:
            assert torch.equal(point,p.anchor[i]) and end>0
        if step==2:
            assert state>0
        opt.step()
        mu = d.mean(2).abs().max()
        raw_dir = blocks(p.raw_difference[i])
        unit = raw_dir/raw_dir.square().mean(AXES,keepdim=True).clamp_min(1e-20).sqrt()
        ortho = (blocks(d)*unit).mean(AXES).abs().max()
        assert mu<3e-6 and ortho<3e-6,(step,mu,ortho)
        e = y-p.anchor[i]
        fast = d-slow
        energy_slow = slow.square().mean()
        energy_fast = fast.square().mean()
        assert (slow*fast).mean().abs()<1e-7
        values = (loss,leads.mean(),leads[:,0].mean(),leads[:,:5].mean(),leads[:,-5:].mean(),energy_fast,energy_slow,
                  (2*e*fast).mean(),(2*e*slow).mean(),z.var(unbiased=False),grad,end,state,mu,ortho)
        trace.append([step,perf_counter()-begin,*torch.stack(values).detach().cpu().tolist()])
        if step in STAGES:
            torch.save(model.state_dict(),folder/f"step{step}.pt")
    names = ("step","seconds","objective","mse","first","early5","late5","fast_energy","slow_energy","fast_alignment",
             "slow_alignment","state_variance","gradient","output_grad","state_grad","window_mean_max","block_inner_max")
    rows = pd.DataFrame(trace,columns=names)
    assert np.isfinite(rows.to_numpy()).all()
    rows.to_csv(folder/"train.csv",index=False)
    save(folder,definition=definition,seed=seed,arm=arm,steps=len(draw),windows_presented=draw.size,
         parameters=sum(q.numel() for q in model.parameters()),new_native_denoises=0,new_confirmation_opened=0)


@torch.inference_mode()
def eval_arm(head,p,arm):
    keys = torch.arange(len(p.anchor),device=p.anchor.device)
    issued = [head(p,idx,arm) for idx in keys.split(12)]
    point,delta,_,slow = (torch.cat([z[k] for z in issued]) for k in range(4))
    return point.cpu(),delta.cpu(),slow.cpu()


def run(seed,arms):
    (rows,bank,points),held,alpha,scales,identity = assemble()
    fit = slow_pack(rows,bank,points,alpha)
    y = bank["y"].cuda()
    scales = y.new_tensor(rows.domain.map(scales).to_numpy())
    p = SHEAR/str(seed)
    trusted(p,"draws.csv.gz")
    draws = pd.read_csv(p/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    earlier = HIGH/"42"
    ref = trusted(earlier,"references.csv.gz")
    out = OUT/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    spec = out/"definition.json"
    write(spec,dict(code={k:digest(HERE/k) for k in ("slow_state.py","fit_slow_state.py","SLOW_PROTOCOL.md","state_head.py","block_data.py")},
                    data=identity,seed=seed,draws=digest(p/"draws.csv.gz"),earlier=ref["products"]["references.csv.gz"],
                    endpoint_seed=42))
    ev = [(r,b,slow_pack(r,b,h,alpha)) for r,b,h in held]
    for arm in arms:
        f = out/arm
        optimize(f,fit,y,scales,draws,arm,seed,digest(spec))
        rows,components = [],[]
        for stage in STAGES:
            model = SlowHead(fit.high.phase.shared.shape[1]).cuda().eval()
            trusted(f,f"step{stage}.pt")
            model.load_state_dict(torch.load(f/f"step{stage}.pt",map_location="cpu",weights_only=True))
            for r,b,book in ev:
                prediction,delta,slow = eval_arm(model,book,arm)
                anchor = book.anchor.cpu()
                output_rows(rows,r,arm,stage,seed,prediction,b["y"],anchor)
                error = b["y"]-anchor
                columns = ["domain","panel","file","member","origin","rate","input_sha256"]
                m = lambda tensor: tensor.mean((1,2,3,4)).numpy()
                fast = delta-slow
                components.append(r[columns].assign(seed=seed,arm=arm,checkpoint=stage,anchor=m(error.square()),
                    slow_alignment=2*m(error*slow),slow_energy=m(slow.square()),
                    fast_alignment=2*m(error*fast),fast_energy=m(fast.square()),
                    physical_gain=m(error.square()-(error-delta).square())))
        pd.DataFrame(rows).to_csv(out/f"{arm}_physical_leads.csv.gz",index=False,compression=GZIP)
        component = pd.concat(components,ignore_index=True)
        np.testing.assert_allclose(component.physical_gain,component.slow_alignment+component.fast_alignment-
                                   component.slow_energy-component.fast_energy,atol=2e-8,rtol=2e-4)
        component.to_csv(out/f"{arm}_components.csv.gz",index=False,compression=GZIP)
        print(seed,arm,len(draws),flush=True)
    active = {a:digest(out/a/"receipt.json") for a in SLOW_ARMS if (out/a/"receipt.json").exists()}
    save(out,definition=digest(spec),fits=active,updates=len(active)*len(draws),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=SEEDS,default=42)
    cli.add_argument("--arms",nargs="+",choices=SLOW_ARMS,default=SLOW_ARMS)
    a = cli.parse_args()
    setup()
    run(a.seed,a.arms)
