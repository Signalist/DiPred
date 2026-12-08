"""Train matched odd and even neural responses to a legal observed hindcast."""

from context_data import MOTION, ROOT, SEEDS, SIGNED, load_groups

import argparse
from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from audit_coverage import OUT as COVERAGE, write
from fit_crossfit import final_pair
from fit_phase import GZIP, output_rows, save, trusted
from history_basis import native_defaults
from kinematics_data import device, digest
from phase_corrector import PhaseHead
from phase_regime_data import match, order, pool
from strict_motion import motion_only

ARMS = ("odd_aligned","odd_displaced","even_aligned")
EVEN = "even_aligned"
STAGES = (240,480)
REFERENCES = ("native","simple_refit","strong_direct","prior_final","strict_history","empirical","fforma6")


@torch.no_grad()
def parity_pack(rows,fields,anchor):
    pack = motion_only(fields,rows,anchor)
    actual = pool(fields["error"].cuda())
    moved = actual.roll((2,3),dims=(-2,-1))
    observed = pack.support[MOTION].sinh()*pack.scale
    moved = torch.where(moved.norm(dim=1,keepdim=True)>1e-10,moved,observed)
    displaced = (match(moved,actual,(1,))/pack.scale).asinh()
    for name,value in (("aligned",pack.support[SIGNED]),("displaced",displaced)):
        for sign,factor in (("positive",1),("negative",-1)):
            key = f"{name}_{sign}"
            pack.phase[key] = pack.phase[SIGNED]
            pack.support[key] = value*factor
    return pack


class ParityCorrector(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.base = PhaseHead(width)
        self.response = PhaseHead(width)

    def forward(self,pack,idx,arm,flipped=False):
        _,base,base_state,_ = self.base(pack,idx,MOTION)
        context = "displaced" if arm=="odd_displaced" else "aligned"
        plus,minus = (self.response(pack,idx,f"{context}_{s}") for s in ("positive","negative"))
        p,m = (minus,plus) if flipped else (plus,minus)
        combine = 1 if arm==EVEN else -1
        response = (p[1]+combine*m[1])*.5
        state = (p[2]+combine*m[2])*.5
        reference = pack.anchor[idx]+base
        return reference+response,reference,base,response,base_state,state


@torch.inference_mode()
def infer(net,pack,arm):
    indices = torch.arange(len(pack.anchor),device=pack.anchor.device)
    proposals = [net(pack,index,arm)[:2] for index in indices.split(8)]
    return tuple(torch.cat(parts).cpu() for parts in zip(*proposals))


@torch.no_grad()
def verify(net,pack,idx,arm):
    values = net(pack,idx,arm)
    opposite = net(pack,idx,arm,flipped=True)
    torch.testing.assert_close(opposite[3],values[3]*(1 if arm==EVEN else -1),atol=0,rtol=0)
    torch.testing.assert_close(opposite[1],values[1],atol=0,rtol=0)
    # Supplying no signed context to the already-trained odd response cancels it exactly.
    if arm!="odd_displaced" and arm!=EVEN:
        support = {**pack.support,"aligned_positive":torch.zeros_like(pack.support["aligned_positive"]),
                   "aligned_negative":torch.zeros_like(pack.support["aligned_negative"])}
        neutral = net(replace(pack,support=support),idx,arm)
        assert torch.count_nonzero(neutral[3])==0 and torch.equal(neutral[0],values[1])
    return float(values[3].square().mean())


def fit(folder,pack,truth,scales,draw,arm,identity,stages,seed):
    if (folder/"receipt.json").is_file():
        assert trusted(folder,"train.csv")["definition"]==identity
        return
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    net = ParityCorrector(pack.shared.shape[1]).cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.001)
    logs,checks = [],{}
    start = perf_counter()
    for step,selection in enumerate(draw,1):
        i = torch.as_tensor(selection,device=truth.device)
        p,b,c,d,base_state,state = net(pack,i,arm)
        loss_frame = (p-truth[i]).square().mean((1,3,4))
        loss = (loss_frame.mean(1)/scales[i]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(),.8)
        tail = [x.dynamic_head.weight.grad.norm() for x in (net.base,net.response)]
        inner = [x.values.weight.grad.norm() for x in (net.base,net.response)]
        if step==1:
            assert torch.equal(p,pack.anchor[i]) and torch.count_nonzero(d)==0 and min(tail)>0
        if step==2:
            assert min(inner)>0
        opt.step()
        if step==2 or step in stages:
            checks[str(step)] = verify(net,pack,i,arm)
            assert checks[str(step)]>0
        dot = (2*(truth[i]-b)*d).mean()
        v = (loss,loss_frame.mean(),loss_frame[:,0].mean(),loss_frame[:,:5].mean(),
             loss_frame[:,-5:].mean(),c.square().mean(),d.square().mean(),dot,
             base_state.var(unbiased=False),state.var(unbiased=False),grad,*tail,*inner)
        logs.append([step,perf_counter()-start,*torch.stack(v).detach().cpu().tolist()])
        if step in stages:
            torch.save(net.state_dict(),folder/f"step{step}.pt")
    keys = ("step","seconds","objective","mse","first","first5","last5","base_energy","response_energy",
            "twice_alignment","base_state_variance","response_state_variance","gradient","base_head_grad",
            "response_head_grad","base_inner_grad","response_inner_grad")
    trace = pd.DataFrame(logs,columns=keys)
    assert np.isfinite(trace.to_numpy()).all()
    trace.to_csv(folder/"train.csv",index=False)
    save(folder,definition=identity,arm=arm,seed=seed,parameters=sum(p.numel() for p in net.parameters()),
         updates=len(draw),window_presentations=draw.size,distinct_windows=len(np.unique(draw)),
         parity_energy_checks=checks,new_native_denoises=0)


def replay_model(folder,pack,arm,stage):
    path = folder/f"step{stage}.pt"
    trusted(folder,path.name)
    net = ParityCorrector(pack.shared.shape[1]).cuda().eval()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return infer(net,pack,arm)


def run(smoke,seed):
    out = ROOT/(f"parity_smoke_{seed}" if smoke else f"parity_{seed}")
    out.mkdir(exist_ok=True)
    (src,data),held,fixed,identities = load_groups(with_shear=not smoke)
    anchor = fixed["anchor"]
    pack = parity_pack(src,data,anchor)
    truth = data["y"].cuda()
    scales = truth.new_tensor([fixed["fixed_risk"][k] for k in src.domain])
    draw = order(src,8 if smoke else STAGES[-1],seed)
    stages = () if smoke else STAGES
    spec = out/"definition.json"
    specs = ("PARITY.md","fit_parity.py","context_data.py","fit_crossfit.py")
    write(spec,dict(code={f:digest(ROOT/f) for f in specs},data=identities,seed=seed,
                    fixed=digest(COVERAGE/"receipt.json"),anchor=anchor,smoke=smoke,arms=ARMS,
                    prior_pairs=trusted(ROOT/"crossfit","held.csv.gz")["definition"]))
    pd.DataFrame(draw).stack().reset_index(name="source_index").to_csv(out/"draws.csv.gz",index=False,compression=GZIP)
    receipts = {}
    for arm in ARMS:
        folder = out/arm
        fit(folder,pack,truth,scales,draw,arm,digest(spec),stages,seed)
        receipts[arm] = digest(folder/"receipt.json")
        print(f"{arm}: {len(draw)} updates",flush=True)
    if stages:
        results = []
        for rows,fields in held:
            q = parity_pack(rows,fields,anchor)
            base,y = fields[anchor],fields["y"]
            for k in (*REFERENCES,"frozen_point"):
                output_rows(results,rows,k,0,seed,base if k=="frozen_point" else fields[k],y,base)
            s,m = final_pair(q,seed)
            for k,pred in (("prior_aligned",s),("prior_motion",m)):
                output_rows(results,rows,k,0,seed,pred,y,base)
            for arm in ARMS:
                for stage in stages:
                    p,b = replay_model(out/arm,q,arm,stage)
                    output_rows(results,rows,arm,stage,seed,p,y,base)
                    if arm=="odd_aligned":
                        output_rows(results,rows,"odd_response_removed",stage,seed,b,y,base)
        pd.DataFrame(results).to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(out,definition=digest(spec),fits=receipts,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    opt = p.parse_args()
    device()
    native_defaults()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run(opt.smoke,opt.seed)
