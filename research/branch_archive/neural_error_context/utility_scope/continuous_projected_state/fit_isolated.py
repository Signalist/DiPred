"""Fit the split-coordinate control and the legal local readout."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from block_data import AXES,assemble,blocks
from fit_block_state import SEEDS
from fit_continuous import HERE,OUT as PREVIOUS,STAGES,components,edges
from fit_dynamic import setup
from fit_phase import GZIP,output_rows,save,trusted
from fit_shear_transfer import OUT as SCHEDULE
from isolated_head import MODES,EndpointHead,packet
from kinematics_data import digest

OUT = HERE/"isolated"


def live(model,p,mode):
    with torch.inference_mode():
        k = torch.arange(len(p.anchor),device=p.anchor.device)
        outputs = [model(p,s,mode) for s in k.split(12)]
        return tuple(torch.cat([batch[j].cpu() for batch in outputs]) for j in (0,1,3))


def optimize(path,p,y,weight,draw,mode,seed,fingerprint):
    if (path/"receipt.json").exists():
        assert trusted(path,"train.csv")["definition"]==fingerprint
        return
    path.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    net = EndpointHead(p.original.features.phase.shared.shape[1]).cuda()
    optimizer = torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.001)
    all_steps = []
    for j,k in enumerate(draw,1):
        ix = torch.as_tensor(k,device=y.device)
        point,d,state,slow = net(p,ix,mode)
        truth = y[ix]
        risk = (point-truth).square().mean((1,3,4))
        loss = (risk.mean(1)/weight[ix]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(),.8)
        end = net.decode[-1].weight.grad.norm()
        initialize = net.initialize.weight.grad.norm()
        if j==1:
            assert torch.equal(point,p.anchor[ix]) and end>0
        if j==2:
            assert initialize>0 and net.transition.weight.grad.norm()>0
        optimizer.step()
        own = blocks(p.original.raw_difference[ix])
        own = own/own.square().mean(AXES,keepdim=True).clamp_min(1e-20).sqrt()
        orth = (own*blocks(d)).mean(AXES).abs().max()
        mu = d.mean(2).abs().max()
        assert orth<3e-6 and mu<3e-6,(mode,j,orth,mu)
        e = truth-p.anchor[ix]
        high = d-slow
        metrics = (loss,risk.mean(),risk[:,0].mean(),risk[:,:5].mean(),risk[:,-5:].mean(),high.square().mean(),slow.square().mean(),
                   2*(high*slow).mean(),2*(e*high).mean(),2*(e*slow).mean(),state.var(),gn,end,initialize,orth,mu)
        all_steps.append([j,*torch.stack(metrics).detach().cpu().tolist()])
        if j in STAGES:
            torch.save(net.state_dict(),path/f"step{j}.pt")
    labels = ("step","objective","mse","first","early5","late5","fast_energy","slow_energy","cross_energy","fast_alignment",
              "slow_alignment","state_variance","gradient","output_grad","initial_grad","block_inner_max","window_mean_max")
    a = pd.DataFrame(all_steps,columns=labels)
    assert np.isfinite(a.to_numpy()).all()
    a.to_csv(path/"train.csv",index=False)
    save(path,definition=fingerprint,parameters=sum(p.numel() for p in net.parameters()),seed=seed,mode=mode,steps=len(draw),
         new_native_denoises=0,new_confirmation_opened=0)


def run_seed(seed,identity,train,dev,y,weights):
    root = OUT/str(seed)
    root.mkdir(parents=True,exist_ok=True)
    base = SCHEDULE/str(seed)
    trusted(base,"draws.csv.gz")
    draw = pd.read_csv(base/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    spec = root/"definition.json"
    code = ("fit_isolated.py","isolated_head.py","continuous_head.py","ENDPOINT_PROTOCOL.md")
    write(spec,dict(code={k:digest(HERE/k) for k in code},data=identity,draws=digest(base/"draws.csv.gz"),seed=seed,
                    matched_continuous=digest(PREVIOUS/str(seed)/"signed_parallel"/"receipt.json"),
                    first_coordinate_trainable=True,endpoint_weights_frozen=True))
    registered = {}
    for mode in MODES:
        sub = root/mode
        optimize(sub,train,y,weights,draw,mode,seed,digest(spec))
        out,terms,crossings = [],[],[]
        for stage in STAGES:
            trusted(sub,f"step{stage}.pt")
            net = EndpointHead(train.original.features.phase.shared.shape[1]).cuda().eval()
            net.load_state_dict(torch.load(sub/f"step{stage}.pt",map_location="cpu",weights_only=True))
            for r,b,p in dev:
                point,delta,slow = live(net,p,mode)
                baseline = p.anchor.cpu()
                output_rows(out,r,mode,stage,seed,point,b["y"],baseline)
                terms.append(components(r,b["y"],baseline,delta,slow,mode,stage,seed))
                crossings.extend(edges(r,baseline,point,b["y"],mode,stage,seed))
        pd.DataFrame(out).to_csv(root/f"{mode}_physical.csv.gz",index=False,compression=GZIP)
        c = pd.concat(terms,ignore_index=True)
        true = c.fast_alignment+c.slow_alignment-c.fast_energy-c.slow_energy-c.cross_energy
        np.testing.assert_allclose(c.gain,true,atol=3e-8,rtol=8e-4)
        c.to_csv(root/f"{mode}_components.csv.gz",index=False,compression=GZIP)
        pd.concat(crossings,ignore_index=True).to_csv(root/f"{mode}_edges.csv.gz",index=False,compression=GZIP)
        registered[mode] = digest(sub/"receipt.json")
        print(seed,mode,len(draw),flush=True)
    save(root,definition=digest(spec),fits=registered,updates=len(MODES)*len(draw),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=list(SEEDS))
    args = cli.parse_args()
    setup()
    (rows,bank,points),held,alpha,weights,identity = assemble()
    anchor = json.loads((SCHEDULE/"42"/"definition.json").read_text())["anchor"]
    train,_ = packet(rows,bank,points,alpha,anchor)
    dev = [(r,b,packet(r,b,k,alpha,anchor)[0]) for r,b,k in held]
    y = bank["y"].cuda()
    weights = y.new_tensor(rows.domain.map(weights).to_numpy())
    for seed in args.seeds:
        run_seed(seed,identity,train,dev,y,weights)
