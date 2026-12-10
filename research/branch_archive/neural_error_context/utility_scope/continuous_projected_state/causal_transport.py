"""Learn the continuation state after a separately issued first correction."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from audit_coverage import write
from block_data import assemble
from context_data import SIGNED
from continuous_head import ContinuousHead
from fit_block_state import SEEDS
from fit_continuous import HERE,STAGES,edges
from fit_dynamic import setup
from fit_phase import GZIP,output_rows,save,trusted
from fit_shear_transfer import OUT as SCHEDULE
from fit_transport_state import transport
from kinematics_data import digest
from prepare_initial_field import OUT as INITIAL,profile

OUT = HERE/"causal_transport"
ARMS = ("causal_direct","causal_recurrent")
AXES = (1,2,3,4)


class CausalHead(ContinuousHead):
    def forward(self,p,idx,arm):
        f = p.features
        q = f.phase
        e = q.support[SIGNED][idx]
        z = self.query(torch.cat((q.shared[idx],q.phase[SIGNED][idx],f.difference[idx]),1))
        held = self.context(z,e)
        late_query = z[:,:,1:]+held[:,:,1:]
        scale = q.scale[idx]
        velocity = F.avg_pool3d(f.x[idx,:,-1:],(1,4,4))[:,:,0]/scale[:,:,0]
        early = q.shared[idx,-2:,0]
        initial = self.initialize(torch.cat((velocity.asinh(),early),1)).tanh()
        past,states = [initial],[]
        for current in late_query.unbind(2):
            previous = past[-1] if arm=="causal_recurrent" else self.read_prefix(current,past)
            joint = torch.cat((current,previous),1)
            fraction = self.gate(joint).sigmoid()
            state = (1-fraction)*previous+fraction*self.transition(joint).tanh()
            states.append(state)
            past.append(state if arm=="causal_recurrent" else current)
        zstate = torch.stack(states,2)
        spatial = torch.cat((z[:,:,1:],held[:,:,1:],zstate),1)
        d = self.decode_velocity(spatial,scale,tuple(p.anchor.shape[-2:]))
        qdiff = p.raw_difference[idx,:,1:]
        qdiff = qdiff-qdiff.mean(2,keepdim=True)
        u = qdiff/qdiff.square().mean(AXES,keepdim=True).clamp_min(1e-20).sqrt()
        d = d-d.mean(2,keepdim=True)
        d = d-(d*u).mean(AXES,keepdim=True)*u
        delta = torch.cat((torch.zeros_like(d[:,:,:1]),d),dim=2)
        return p.anchor[idx]+delta,delta,zstate


def fit(folder,p,y,scales,draw,arm,seed,definition):
    if (folder/"receipt.json").is_file():
        assert trusted(folder,"train.csv")["definition"]==definition
        return
    folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    model = CausalHead(p.features.phase.shared.shape[1]).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.001)
    trace = []
    start = perf_counter()
    for step,rows in enumerate(draw,1):
        k = torch.as_tensor(rows,device=y.device)
        prediction,d,s = model(p,k,arm)
        error = prediction-y[k]
        lead = error.square().mean((1,3,4))
        loss = (lead.mean(1)/scales[k]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        init = model.initialize.weight.grad.norm()
        if step==1:
            assert torch.equal(prediction,p.anchor[k]) and model.decode[-1].weight.grad.norm()>0
        if step==2:
            assert init>0 and model.transition.weight.grad.norm()>0
        opt.step()
        assert torch.equal(prediction[:,:,0],p.anchor[k,:,0])
        assert d.mean(2).abs().max()<3e-6
        data = (loss,lead.mean(),lead[:,0].mean(),lead[:,:5].mean(),lead[:,-5:].mean(),d.square().mean(),
                (2*(y[k]-p.anchor[k])*d).mean(),s.var(unbiased=False),norm,init)
        trace.append([step,perf_counter()-start,*torch.stack(data).detach().cpu().tolist()])
        if step in STAGES:
            torch.save(model.state_dict(),folder/f"step{step}.pt")
    names = ("step","seconds","objective","mse","first","early5","late5","action_energy","twice_alignment",
             "state_variance","gradient","initial_grad")
    result = pd.DataFrame(trace,columns=names)
    assert np.isfinite(result.to_numpy()).all()
    result.to_csv(folder/"train.csv",index=False)
    save(folder,definition=definition,seed=seed,arm=arm,parameters=sum(v.numel() for v in model.parameters()),steps=len(draw),
         learned_first_point_issued=True,new_native_denoises=0,new_confirmation_opened=0)


def banks():
    names = ("fields.pt","source_moments.csv.gz","scalar_profile.csv","physical_leads.csv.gz")
    for name in names:
        trusted(INITIAL,name)
    prior = torch.load(INITIAL/"fields.pt",map_location="cpu",weights_only=True)
    (rows,fields,ends),held,alpha,w,identity = assemble()
    assert rows.input_sha256.tolist()==prior["source_input_sha256"]
    moments = pd.read_csv(INITIAL/"source_moments.csv.gz",low_memory=False)
    fold = moments[moments.lead.eq(1)].set_index("input_sha256").fold.loc[rows.input_sha256].to_numpy()
    curve = np.empty((len(rows),20),dtype=np.float32)
    for j in range(3):
        curve[fold==j] = profile(moments[moments.fold.ne(j)]).to_numpy()
    original = SCHEDULE/"42"
    anchor = json.loads((original/"definition.json").read_text())["anchor"]
    p = transport(rows,fields,ends,prior["source_estimate"],alpha,anchor,curve)
    w = fields["y"].new_tensor(rows.domain.map(w).to_numpy()).cuda()
    y = fields["y"].cuda()
    full_curve = pd.read_csv(INITIAL/"scalar_profile.csv").coefficient.to_numpy()
    books = []
    for (r,b,v),(idx,early) in zip(held,prior["held"]):
        assert r.input_sha256.tolist()==idx
        books.append((r,b,transport(r,b,v,early,alpha,anchor,full_curve)))
    return p,w,y,books,identity


def run(seed,p,w,y,books,identity):
    root = OUT/str(seed)
    root.mkdir(parents=True,exist_ok=True)
    schedule = SCHEDULE/str(seed)
    trusted(schedule,"draws.csv.gz")
    draw = pd.read_csv(schedule/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    spec = root/"definition.json"
    write(spec,dict(code=digest(Path(__file__)),protocol=digest(HERE/"CAUSAL_TRANSPORT_PROTOCOL.md"),data=identity,
                    seed=seed,draw=digest(schedule/"draws.csv.gz"),first_field=digest(INITIAL/"receipt.json"),
                    learned_continuation_steps=19,first_prediction_is_separately_learned=True))
    receipts = {}
    for arm in ARMS:
        folder = root/arm
        fit(folder,p,y,w,draw,arm,seed,digest(spec))
        receipts[arm] = digest(folder/"receipt.json")
        rows,edge = [],[]
        for ck in STAGES:
            trusted(folder,f"step{ck}.pt")
            net = CausalHead(p.features.phase.shared.shape[1]).cuda().eval()
            net.load_state_dict(torch.load(folder/f"step{ck}.pt",map_location="cpu",weights_only=True))
            with torch.inference_mode():
                for r,b,q in books:
                    i = torch.arange(len(q.anchor),device=q.anchor.device)
                    z = torch.cat([net(q,j,arm)[0] for j in i.split(12)]).cpu()
                    base = q.anchor.cpu()
                    assert torch.equal(z[:,:,0],base[:,:,0])
                    output_rows(rows,r,arm,ck,seed,z,b["y"],base)
                    edge.extend(edges(r,base,z,b["y"],arm,ck,seed))
        pd.DataFrame(rows).to_csv(root/f"{arm}_physical.csv.gz",index=False,compression=GZIP)
        pd.concat(edge,ignore_index=True).to_csv(root/f"{arm}_edges.csv.gz",index=False,compression=GZIP)
        print(seed,arm,len(draw),flush=True)
    save(root,definition=digest(spec),fits=receipts,updates=len(ARMS)*len(draw),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=list(SEEDS))
    args = cli.parse_args()
    setup()
    source = banks()
    for seed in args.seeds:
        run(seed,*source)
