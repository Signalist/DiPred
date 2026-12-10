"""Train and validate a legal neural match between query flow and observed forecast errors."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from episode_data import Support
from fit_modal import schedule, weights
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import load_pool
from modal_model import center, coordinates, spaces
from physical_metrics import rows as physical_rows
from projected_phase import gather_order, normalize, report, select, short_issues, slices
from readout_data import FIT, VALID
from space_time import restore


HERE = Path(__file__).resolve().parent
OUT = HERE/"neural"
ARMS = ("learned", "mistimed", "fixed_key", "history_only")
WIDTH = 20
VECTORS = 7
RECEIPT_KEYS = ("vectors","errors","key","scale")


def forecast_inputs(x,h,c,b,support,history_only=False):
    """Construct all inputs in a lawful basis with only scalar dot and norm features."""
    if history_only:
        last = x[:, :, -1:]
        t = torch.arange(1,21,device=x.device,dtype=x.dtype)[None,None,:,None,None]
        persist = last.expand_as(h)
        trend = (last-x[:, :, -5:-4])/4
        b,c = persist, last+t*trend
        basis = spaces(x,h,h)["history"]
    else:
        basis = spaces(x,h,b)["native"]
    frame = x[:, :, -1:].double()
    projected = [coordinates(z.double()-frame,basis.double()).flatten(1,2) for z in (x,h,c,b)]
    observed,h,c,b = projected
    shift = lambda u: u-torch.cat((torch.zeros_like(u[...,:1,:]),u[...,:-1,:]),dim=-2)
    vel = observed[...,8:,:]-observed[...,7:-1,:]
    pos = observed[...,8:,:]-observed[...,[7,11,15],:].repeat_interleave(4,dim=-2)
    drift = -observed[...,15:16,:].expand_as(h)
    vectors = torch.stack((h, shift(h), c-h, b-h, shift(c), shift(b), drift),dim=-2)
    errors = coordinates(support.double(),basis.double()).flatten(1,2)
    key = torch.stack((vel,pos),dim=-2)
    scale = vel.square().mean((-2,-1)).sqrt().clamp_min(2e-6)
    return dict(vectors=vectors,errors=errors,key=key,scale=scale),basis


class LookupCorrector(nn.Module):
    def __init__(self,width=WIDTH):
        super().__init__()
        self.state = nn.GRU(VECTORS*2+2,width,batch_first=True)
        self.matcher = nn.Sequential(nn.Linear(width+VECTORS*2+7,width),nn.SiLU(),nn.Linear(width,1))
        self.direct = nn.Sequential(nn.Linear(width+3,width),nn.SiLU(),nn.Linear(width,VECTORS+1))
        self.direct[-1].weight.data.zero_()
        self.direct[-1].bias.data.zero_()

    def forward(self,data,fixed=False):
        v,e,k,u = (data[n] for n in RECEIPT_KEYS)
        q = normalize(v)
        keys = normalize(k)
        compare = torch.einsum("nptvi,npsji->nptsvj",q,keys)
        nominal = (1.4*compare[...,1,0]+.7*compare[...,0,1]).float()
        time = torch.linspace(.05,1,20,device=v.device,dtype=v.dtype).view(1,1,20,1)
        t = time.expand(*v.shape[:3],1)
        n = (v.norm(dim=-1)/u[:,:,None,None]).log1p().clamp(max=6)
        alignment = (q*q[...,1:2,:]).sum(-1)
        condition = torch.cat((n,alignment,t,u.log().clamp(-14,4)[:,:,None,None].expand_as(t)),dim=-1)
        with torch.backends.cudnn.flags(allow_tf32=False):
            hidden,_ = self.state(condition.flatten(0,1).float())
        hidden = hidden.unflatten(0,v.shape[:2])
        support_lead = torch.arange(12,device=v.device,dtype=v.dtype)
        stop = (support_lead//4+1)/3
        offset = (support_lead%4+1)/4
        metadata = torch.stack((stop,offset),dim=-1)[None,None].expand(*e.shape[:-1],2)
        key_norm = (k.norm(dim=-1)/u[:,:,None,None]).log1p().clamp(max=6)
        error_size = (e.norm(dim=-1)/u[:,:,None]).log1p().clamp(max=6)
        e_key = (normalize(e).unsqueeze(-2)*keys).sum(-1)
        context = torch.cat((key_norm,error_size[...,None],e_key,metadata),dim=-1)
        keys = context[:,:,None].expand(*compare.shape[:4],7)
        z = hidden[:,:,:,None].expand(*compare.shape[:4],hidden.shape[-1])
        logits = self.matcher(torch.cat((z,compare.flatten(-2),keys),dim=-1).float()).squeeze(-1)
        if fixed:
            logits = logits.mean(-2,keepdim=True)
        p = (logits+nominal).softmax(dim=-1)
        analog = p.double() @ e
        analog_energy = (analog.norm(dim=-1)/u[:,:,None]).log1p().clamp(max=6)
        extrap = torch.stack((analog_energy,(p.square()).sum(-1), (p*nominal).sum(-1)),dim=-1)
        gain = .75*self.direct(torch.cat((hidden,extrap),dim=-1).float()).tanh()
        adjustment = (gain[...,:-1,None]*v).sum(-2)+gain[...,-1,None]*analog
        return adjustment,hidden,p


def physical_output(net,data,basis,fixed=False):
    pred,state,attn = net(data,fixed=fixed)
    v = pred.reshape(len(pred),4,4,20,4)
    d = center(restore(v.double()@basis.double()))
    return d,state,attn


@torch.inference_mode()
def format_data(pool,index,helper):
    data = {"native":{}, "history":{}, "common":{}}
    order = []
    for s in slices(len(index),batch=24):
        x,h,c,b = (pool[k][s] for k in ("x","h","combo","native"))
        support = short_issues(x,helper)
        order.append(gather_order(x))
        for role in ("native","history"):
            d,basis = forecast_inputs(x,h,c,b,support,history_only=role=="history")
            for key,value in {**d,"basis":basis}.items():
                data[role].setdefault(key,[]).append(value)
    for role,values in data.items():
        data[role] = {k:torch.cat(v) for k,v in values.items()}
    data["order"] = torch.cat(order)
    data["common"] = {k:pool[k] for k in ("h","y")}
    return data


def batch(data,idx,arm):
    kind = "history" if arm=="history_only" else "native"
    fields = {k:v[idx] for k,v in data[kind].items()}
    basis = fields.pop("basis")
    if arm == "mistimed":
        values = fields["errors"]
        order = data["order"][idx,None,:,None].expand_as(values)
        fields["errors"] = values.gather(-2,order)
    return fields,basis,data["common"]["h"][idx],data["common"]["y"][idx]


def together(old,new,ids,next_ids,arm):
    a,ba,ca,ya = batch(old,ids,arm)
    b,bb,cb,yb = batch(new,next_ids,arm)
    return {k:torch.cat((a[k],b[k])) for k in a},torch.cat((ba,bb)),torch.cat((ca,cb)),torch.cat((ya,yb))


def train(arm,old,new,draws,scales,seed,path):
    torch.manual_seed(seed)
    net = LookupCorrector().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0005)
    trace=[]
    for step,(ids,next_ids) in enumerate(draws):
        data,basis,h,y = together(old,new,ids,next_ids,arm)
        divisor = torch.cat((scales[0][ids],scales[1][next_ids]))
        d,state,attention = physical_output(net,data,basis,fixed=arm=="fixed_key")
        physical = (h+d-y).square().mean((1,3,4))
        loss = (physical.mean(1)/divisor).mean()
        if step == 0:
            assert torch.equal(h+d,h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step()
        with torch.no_grad():
            trace.append(dict(update=step+1,loss=float(loss),mse=float(physical.mean()),
                              first=float(physical[:,0].mean()),early5=float(physical[:,:5].mean()),
                              late5=float(physical[:,15:].mean()),state_variance=float(state.var(dim=-2).mean()),
                              gradient=float(grad),query_gradient=float(net.state.weight_hh_l0.grad.norm()),
                              key_gradient=float(net.matcher[-1].weight.grad.norm()),
                              concentration=float(attention.square().sum(-1).mean()),
                              increment=float(d.square().mean()),mean_drift=float(d.mean(2).abs().max())))
        if (step+1)%150 == 0:
            print(arm,step+1,"physical training mse",round(trace[-1]["mse"],7),flush=True)
    frame = pd.DataFrame(trace)
    assert np.isfinite(frame.to_numpy()).all()
    assert frame.increment.iloc[0]==0 and frame.increment.iloc[1]>0
    assert frame.query_gradient.iloc[1:6].max()>0 and frame.key_gradient.iloc[1:6].max()>0
    assert frame.mean_drift.max()<1e-6
    frame.to_csv(path/f"{arm}_training.csv",index=False)
    weight = path/f"{arm}.pt"
    torch.save(net.state_dict(),weight)
    info = dict(arm=arm,weights=digest(weight),updates=len(draws),seed=seed,parameters=sum(v.numel() for v in net.parameters()))
    (path/f"{arm}.json").write_text(json.dumps(info,indent=2)+"\n")
    return net.eval(),info


@torch.inference_mode()
def audit_invariance(net,pool,data,helper):
    s = slice(0,3)
    fields,basis,h,_ = batch(data,s,"learned")
    original,_,_ = physical_output(net,fields,basis)
    rng = torch.Generator(device=h.device).manual_seed(11136)
    r,_ = torch.linalg.qr(torch.randn((*basis.shape[:-1],4),device=h.device,dtype=torch.float64,generator=rng))
    rot = r.flatten(1,2)
    vectors,errors,key,scale = (fields[k] for k in RECEIPT_KEYS)
    f = dict(vectors=torch.einsum("nptvk,npjk->nptvj",vectors,rot),
             errors=torch.einsum("npsk,npjk->npsj",errors,rot),
             key=torch.einsum("npsvk,npjk->npsvj",key,rot),scale=scale)
    other,_,_ = physical_output(net,f,r@basis.double())
    drift = (original-other).abs().max().item()
    assert drift<3e-6, drift
    x = pool["x"][s]
    e = short_issues(x,helper)
    base,b0 = forecast_inputs(x,h,pool["combo"][s],pool["native"][s],e,history_only=True)
    bypass,b1 = forecast_inputs(x,h,torch.zeros_like(h),torch.zeros_like(h),e,history_only=True)
    assert all(torch.equal(base[k],bypass[k]) for k in RECEIPT_KEYS) and torch.equal(b0,b1)
    return drift


@torch.inference_mode()
def evaluate(index,data,nets):
    scores,diagnostics = [],[]
    for s in slices(len(index),batch=16):
        h,y = (data["common"][k][s] for k in ("h","y"))
        tags = [dict(row,anchor="strong_history") for row in index.iloc[s].to_dict("records")]
        scores.extend(physical_rows(tags,"fixed",h,y,h))
        for arm in ARMS:
            f,b,_,_ = batch(data,s,arm)
            d,_,p = physical_output(nets[arm][0],f,b,fixed=arm=="fixed_key")
            scores.extend(physical_rows(tags,arm,h+d,y,h))
            power = d.square().flatten(1).mean(1)
            dot = (d*center(y-h)).flatten(1).mean(1)
            v = (p.square().sum(-1)).flatten(1).mean(1)
            diagnostics.extend(dict(row,arm=arm,energy=a,dot=b,concentration=c)
                               for row,(a,b,c) in zip(tags,torch.stack((power,dot,v),dim=-1).tolist()))
    raw = pd.DataFrame(scores)
    assert len(raw)==len(index)*5*20
    return raw,pd.DataFrame(diagnostics)


def main(output,seed,steps):
    device()
    native_defaults()
    helper = Support()
    old,i,source = load_pool(FIT)
    new,j,activity = select("fit")
    assert (len(i),len(j))==(2199,90)
    fit_files = set(zip(i.domain,i.file)) | set(zip(j.domain,j.file))
    unit = weights(old,i)
    scales = [torch.tensor([unit[k] for k in index.domain],device="cuda",dtype=torch.float32) for index in (i,j)]
    old,new = format_data(old,i,helper),format_data(new,j,helper)
    draws = schedule(i,j,steps,seed)
    draw_hash = hashlib.sha256(b"".join([a.tobytes()+b.tobytes() for a,b in draws])).hexdigest()
    root = output/str(seed)
    root.mkdir(parents=True,exist_ok=True)
    nets = {arm:train(arm,old,new,draws,scales,seed,root) for arm in ARMS}
    del old,new
    log = dict(code=digest(Path(__file__)),fit_windows=[len(i),len(j)],source_train=source,
               activity_issue=activity["cache_sha"],models={k:z[1] for k,z in nets.items()},
               fit_loss_scales=unit,draws=draw_hash,new_denoises=0,confirmation_opened=0,panels={})
    labels = dict(native="Native DiPred",simple_refit="SimpleRes refit",fixed="Frozen strong history",
                  prior_final="Strong point",learned="Learned residual lookup",mistimed="Mistimed lookup",
                  fixed_key="Fixed key",history_only="No-native refit")
    for panel in ("activity","canonical"):
        if panel == "activity":
            d,index,r = select("development")
            identity = r["cache_sha"]
        else:
            d,index,identity = load_pool(VALID)
            index["stratum"] = "canonical"
        assert fit_files.isdisjoint(zip(index.domain,index.file))
        data = format_data(d,index,helper)
        num = audit_invariance(nets["learned"][0],d,data,helper)
        raw,diag = evaluate(index,data,nets)
        path = root/panel
        path.mkdir(exist_ok=True)
        raw.to_csv(path/"physical_leads.csv.gz",index=False)
        diag.to_csv(path/"alignment.csv.gz",index=False)
        report(raw,path,panel,"strong_history",arms=ARMS,labels=labels)
        log["panels"][panel] = dict(windows=len(index),identity=identity,records=len(raw),
                                    rotation_max_abs_drift=num,no_native_intervention=True)
        print("Scored",panel,len(index),"complete forecasts",flush=True)
    (root/"receipt.json").write_text(json.dumps(log,indent=2)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=600)
    a = p.parse_args()
    main(a.output,a.seed,a.steps)
