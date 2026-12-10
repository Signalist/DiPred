"""Test a learned first-error field as a spatial initial state, above its fitted scalar transport."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from audit_coverage import write
from block_data import AXES,assemble,blocks
from continuous_head import ContinuousHead,issue,prepare
from fit_block_state import SEEDS
from fit_continuous import HERE,STAGES,components,edges
from fit_dynamic import setup
from fit_phase import GZIP,output_rows,save,trusted
from fit_shear_transfer import OUT as SCHEDULE
from kinematics_data import digest
from prepare_initial_field import OUT as INITIAL,profile

OUT = HERE/"transport_fit"
ARMS = ("transport_direct","transport_initial")


class TransportHead(ContinuousHead):
    def __init__(self,C,initialize_from_first):
        super().__init__(C)
        self.initialize_from_first = initialize_from_first

    def initial(self,p,idx,support,boundary):
        if not self.initialize_from_first:
            return super().initial(p,idx,support,boundary)
        scale = p.phase.scale[idx,:,0]
        observed = F.avg_pool3d(p.x[idx,:,-1:],(1,4,4))[:,:,0]
        velocity = (observed/scale).asinh()
        error = p.phase.shared[idx,-2:,0]
        return self.initialize(torch.cat((velocity,error),1)).tanh()


@torch.no_grad()
def transport(rows,b,ends,early,alpha,anchor,curve):
    p,_ = prepare(rows,b,ends,alpha,anchor)
    d = early.cuda()
    t = torch.as_tensor(curve,device=d.device,dtype=d.dtype)
    if t.ndim==1:
        t = t.expand(len(rows),-1)
    corrected = p.anchor+d[:,:,None]*t[:,None,:,None,None]
    f = p.features
    u = (F.avg_pool3d(d[:,:,None],(1,4,4))/f.phase.scale).asinh().expand(-1,-1,20,-1,-1)
    enriched = replace(f.phase,shared=torch.cat((f.phase.shared,u),1))
    return replace(p,anchor=corrected,features=replace(f,phase=enriched))


def optimize(path,p,y,weights,draw,arm,seed,spec):
    if (path/"receipt.json").is_file():
        assert trusted(path,"train.csv")["definition"]==spec
        return
    path.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    net = TransportHead(p.features.phase.shared.shape[1],arm=="transport_initial").cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.001)
    trace = []
    for j,ids in enumerate(draw,1):
        ix = torch.as_tensor(ids,device=y.device)
        prediction,d,z,s = net(p,ix,"signed_parallel")
        truth = y[ix]
        risk = (prediction-truth).square().mean((1,3,4))
        loss = (risk.mean(1)/weights[ix]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(),.8)
        init = net.initialize.weight.grad.norm()
        if j==1:
            assert torch.equal(prediction,p.anchor[ix]) and net.decode[-1].weight.grad.norm()>0
        if j==2:
            assert init>0 and net.transition.weight.grad.norm()>0
        opt.step()
        fields = blocks(p.raw_difference[ix])
        unit = fields/fields.square().mean(AXES,keepdim=True).clamp_min(1e-20).sqrt()
        inner = (blocks(d)*unit).mean(AXES).abs().max()
        mu = d.mean(2).abs().max()
        assert inner<3e-6 and mu<3e-6
        e = truth-p.anchor[ix]
        log = (loss,risk.mean(),risk[:,0].mean(),risk[:,:5].mean(),risk[:,-5:].mean(),d.square().mean(),s.square().mean(),
               (2*e*d).mean(),z.var(),grad,init,inner,mu)
        trace.append([j,*torch.stack(log).detach().cpu().tolist()])
        if j in STAGES:
            torch.save(net.state_dict(),path/f"step{j}.pt")
    cols = ("step","objective","mse","first","early5","late5","action_energy","slow_energy","alignment",
            "state_variance","gradient","initial_grad","block_inner_max","window_mean_max")
    t = pd.DataFrame(trace,columns=cols)
    assert np.isfinite(t.to_numpy()).all()
    t.to_csv(path/"train.csv",index=False)
    save(path,definition=spec,seed=seed,arm=arm,parameters=sum(v.numel() for v in net.parameters()),steps=len(draw),
         new_native_denoises=0,new_confirmation_opened=0)


def run(seed,arms):
    for file in ("fields.pt","source_moments.csv.gz","scalar_profile.csv","physical_leads.csv.gz"):
        trusted(INITIAL,file)
    saved = torch.load(INITIAL/"fields.pt",map_location="cpu",weights_only=True)
    (r,b,p),held,alpha,weights,identity = assemble()
    assert r.input_sha256.tolist()==saved["source_input_sha256"]
    moments = pd.read_csv(INITIAL/"source_moments.csv.gz",low_memory=False)
    roster = moments[moments.lead.eq(1)].set_index("input_sha256").fold.loc[r.input_sha256].to_numpy()
    curves = np.empty((len(r),20),dtype=np.float32)
    for j in range(3):
        curves[roster==j] = profile(moments[moments.fold.ne(j)]).to_numpy()
    base = SCHEDULE/str(seed)
    trusted(base,"draws.csv.gz")
    draw = pd.read_csv(base/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    anchor = json.loads((base/"definition.json").read_text())["anchor"]
    train = transport(r,b,p,saved["source_estimate"],alpha,anchor,curves)
    target = b["y"].cuda()
    scales = target.new_tensor(r.domain.map(weights).to_numpy())
    fitted_curve = pd.read_csv(INITIAL/"scalar_profile.csv").coefficient.to_numpy()
    checked = pd.read_csv(INITIAL/"physical_leads.csv.gz",low_memory=False).query('arm=="early_axis_scalar"')
    lookup = checked.groupby("input_sha256").mse.mean()
    active = []
    for (rows,bank,ends),(names,early) in zip(held,saved["held"]):
        assert rows.input_sha256.tolist()==names
        a = transport(rows,bank,ends,early,alpha,anchor,fitted_curve)
        v = (a.anchor.cpu()-bank["y"]).square().mean((1,2,3,4)).numpy()
        np.testing.assert_allclose(v,lookup.loc[names],rtol=3e-5,atol=3e-8)
        active.append((rows,bank,a))
    root = OUT/str(seed)
    root.mkdir(parents=True,exist_ok=True)
    spec = root/"definition.json"
    write(spec,dict(code=digest(Path(__file__)),protocol=digest(HERE/"TRANSPORT_PROTOCOL.md"),data=identity,
                    issued_first=digest(INITIAL/"receipt.json"),draws=digest(base/"draws.csv.gz"),scales=weights,
                    seed=seed,shape_fit_excludes_own_target_fold=True))
    receipts = {}
    for arm in arms:
        fit = root/arm
        optimize(fit,train,target,scales,draw,arm,seed,digest(spec))
        receipts[arm] = digest(fit/"receipt.json")
        out,utility,edge = [],[],[]
        for ck in STAGES:
            trusted(fit,f"step{ck}.pt")
            net = TransportHead(train.features.phase.shared.shape[1],arm=="transport_initial").cuda().eval()
            net.load_state_dict(torch.load(fit/f"step{ck}.pt",weights_only=True,map_location="cpu"))
            for row,field,p in active:
                z,d,s = issue(net,p,"signed_parallel")
                v = p.anchor.cpu()
                output_rows(out,row,arm,ck,seed,z,field["y"],v)
                utility.append(components(row,field["y"],v,d,s,arm,ck,seed))
                edge.extend(edges(row,v,z,field["y"],arm,ck,seed))
        pd.DataFrame(out).to_csv(root/f"{arm}_physical.csv.gz",index=False,compression=GZIP)
        pd.concat(utility,ignore_index=True).to_csv(root/f"{arm}_components.csv.gz",index=False,compression=GZIP)
        pd.concat(edge,ignore_index=True).to_csv(root/f"{arm}_edges.csv.gz",index=False,compression=GZIP)
        print(seed,arm,len(draw),flush=True)
    save(root,definition=digest(spec),fits=receipts,updates=len(arms)*len(draw),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=SEEDS,default=42)
    a = cli.parse_args()
    setup()
    run(a.seed,ARMS)
