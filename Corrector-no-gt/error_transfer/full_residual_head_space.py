"""Test which parts of the final native denoiser patch predict later signed errors."""
from collections import defaultdict
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import Episodes, ROOT, groups
from .full_residual_matched_age import predict_without_source_donors
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure

COMMON = 121  # prefix amplitude, native and strong fields, current head's 40 visible coordinates
NULL = slice(COMMON, COMMON+392)
NEIGHBORS = slice(NULL.stop, NULL.stop+160)
INPUTS = NEIGHBORS.stop
ARMS = ("local", "neighbor40", "hidden40", "hidden392", "neighbor80", "neighbor40_hidden40")


def head_geometry(head):
    weight = head.weight.detach().double().flatten(1)
    assert weight.shape == (40,432) and head.padding == (1,1)
    u,s,basis = torch.linalg.svd(weight.cpu(),full_matrices=True)
    assert float(s[-1]) > 1e-8
    basis = basis.to(weight.device)
    invisible = float((weight@basis[40:].T).abs().max())
    assert invisible < 1e-12
    return basis,(u*s).to(weight.device),invisible


def inputs(prefix,raw,issued,hidden,out,basis,visible_map,bias):
    n,_,_,h,w = prefix.shape
    patches = F.unfold(hidden.double(),3,padding=1)
    coordinates = basis @ patches
    visible = coordinates[:,:40]
    echo = visible_map@visible + bias.view(1,40,1)
    delta = float((echo-out.flatten(2)).abs().max())
    assert delta < 1e-4,delta
    image = visible.reshape(n,40,h,w)
    pad = F.pad(image,(1,1,1,1),mode="replicate")
    neighbors = torch.cat((pad[:,:,:-2,1:-1],pad[:,:,2:,1:-1],
                           pad[:,:,1:-1,:-2],pad[:,:,1:-1,2:]),1).flatten(2)
    mu = prefix.mean(2,keepdim=True)
    scale = (prefix-mu).square().mean((1,2,3,4)).clamp_min(.005**2).sqrt().view(n,1,1)
    local = torch.cat((torch.ones_like(visible[:,:1])*scale,(raw-mu).reshape(n,40,-1),
                       (issued-mu).reshape(n,40,-1),visible*scale),1)
    return torch.cat((local,coordinates[:,40:]*scale,neighbors*scale),1),delta


def solve(xx,xy,penalty):
    diagonal = xx.diagonal().clip(max(xx.diagonal().mean()*1e-6,1e-17))
    return np.linalg.solve(xx+np.diag(penalty*diagonal+1e-17),xy)


def extend(transform,block,cov,rank):
    # Learn which additional local directions vary after accounting for existing inputs.
    left = cov[:INPUTS,:INPUTS]@transform
    beta = solve(transform.T@left,left[block].T,.001)
    residual = -(transform@beta)
    residual[block] += np.eye(block.stop-block.start)
    residual_cov = residual.T@cov[:INPUTS,:INPUTS]@residual
    _,axes = np.linalg.eigh((residual_cov+residual_cov.T)*.5)
    return np.concatenate((transform,residual@axes[:,-rank:]),1)


def readouts(cov):
    common = np.eye(INPUTS,COMMON)
    near = extend(common,NEIGHBORS,cov,80)
    hidden = extend(common,NULL,cov,392)
    # The new unit vectors appear in ascending order of source residual variance.
    near40 = np.concatenate((common,near[:,-40:]),1)
    maps = dict(local=common,neighbor40=near40,hidden40=np.concatenate((common,hidden[:,-40:]),1),
                hidden392=hidden,neighbor80=near,neighbor40_hidden40=extend(near40,NULL,cov,40))
    fitted = {}
    training_gain = {}
    for arm,z in maps.items():
        w = z@solve(z.T@cov[:INPUTS,:INPUTS]@z,z.T@cov[:INPUTS,INPUTS:],.03)
        fitted[arm] = w
        cost = w*(2*cov[:INPUTS,INPUTS:]-cov[:INPUTS,:INPUTS]@w)
        training_gain[arm] = cost.sum()/40
    return fitted,training_gain


def stage(t):
    return min(t//20,3)


@torch.inference_mode()
def replay(model,draw,geometry,ds,cases,visit,role):
    basis,visible_map,_ = geometry
    maximum = 0.
    head = draw.native.net.net.out
    for batch in groups(cases,4 if role=="fit" else 2):
        assert len({r["file"] for r in batch})==1
        seq = ds.load(batch,200)
        x = seq[:,:,:20].contiguous()
        previous = x
        labels,fields = [],[]
        def denoiser(_,args):
            labels.append(int(args[1][0]))
        def decoder(_,args,out):
            if labels[-1]==0:
                fields.append((args[0],out))
        def issued(t,history,p):
            nonlocal previous,maximum
            assert torch.equal(history,previous) and len(fields)==1
            previous = p
            hidden,out = fields.pop()
            z,err = inputs(x,draw.field,p,hidden,out,basis,visible_map,head.bias)
            maximum = max(maximum,err)
            e = seq[:,:,20+t:40+t]-p
            wave = e-e.mean(2,keepdim=True)
            visit(t,batch,z,wave,e,p)
        hooks = [draw.native.net.net.register_forward_pre_hook(denoiser),head.register_forward_hook(decoder)]
        try:
            if role=="fit":
                predict_without_source_donors(model,x,10,batch,issued)
            else:
                model(x,200,observe=issued)
        finally:
            for hook in hooks:
                hook.remove()
        assert labels==[99,66,33,0]*10
    return maximum


def gather(model,draw,geometry,ds,cases):
    sums,counts,base = {},defaultdict(int),defaultdict(float)
    def accumulate(t,batch,z,wave,e,p):
        key = batch[0]["re"],stage(t)
        stack = torch.cat((z,wave.flatten(1,2).flatten(2)),1)
        # All source files have four origins per seed and the same number of windows per stage.
        stack = stack.transpose(0,1).reshape(INPUTS+40,-1)
        moment = (stack@stack.T/stack.size(1)).cpu().numpy()
        if key not in sums:
            sums[key] = moment
        else:
            sums[key] += moment
        base[key] += float(e.square().mean())
        counts[key] += 1
    error = replay(model,draw,geometry,ds,cases,accumulate,"fit")
    return {k:v/counts[k] for k,v in sums.items()},{k:v/counts[k] for k,v in base.items()},error


def fit_folds(sums,base,seed):
    regimes = sorted({k[0] for k in sums})
    assert len(regimes)==10
    weights,train_rows = {},[]
    for fold in range(6):
        held = regimes[fold::5] if fold<5 else []
        fit = [re for re in regimes if re not in held]
        for age in range(4):
            moment = np.mean([sums[r,age] for r in fit],axis=0)
            w,gains = readouts(moment)
            for arm,gain in gains.items():
                train_rows.append(dict(seed=seed,fold=fold,stage=age,arm=arm,
                                       physical_gain=gain,gain_pct=100*gain/np.mean([base[r,age] for r in fit])))
            weights[fold,age] = torch.tensor(np.stack([w[k].T for k in ARMS]),device="cuda")
    return weights,{re:i%5 for i,re in enumerate(regimes)},train_rows


def evaluate(model,draw,geometry,ds,cases,role,seed,weights,folds):
    rows = []
    def check(t,batch,z,wave,e,p):
        n = len(batch)
        fold = folds[batch[0]["re"]] if role=="fit" else 5
        w = weights[fold,stage(t)]
        pred = (w.flatten(0,1)@z).reshape(n,len(ARMS),2,20,32,64)
        # Project numerical roundoff outside the fitted temporal contrast away.
        pred = pred-pred.mean(3,keepdim=True)
        y = wave.double()[:,None]
        strong = (p-p.mean(2,keepdim=True)).double()[:,None]
        dims = (3,4,5)
        amp = (pred*strong).sum(dims,keepdim=True)/strong.square().sum(dims,keepdim=True).clamp_min(1e-22)
        direction = pred-amp*strong
        dims = (2,3,4,5)
        dot = (pred*y).mean(dims)
        power = pred.square().mean(dims)
        gain = 2*dot-power
        orthogonal = (2*y*direction-direction.square()).mean(dims)
        reverse = (2*y*pred.flip(3)-pred.square()).mean(dims)
        other = pred.roll(1,0)
        swapped = (2*y*other-other.square()).mean(dims)
        mse = e.square().mean((1,2,3,4))
        truth_power = wave.square().mean((1,2,3,4))
        values = torch.stack((dot,power,gain,orthogonal,reverse,swapped),-1).cpu().numpy()
        for i,row in enumerate(batch):
            for j,arm in enumerate(ARMS):
                dot_i,power_i,gain_i,direct,rev,swap = values[i,j]
                rows.append(dict(role=role,seed=seed,fold=fold,t=t,file=row["file"],condition=row["re"],
                                 origin=row["start"],other_origin=batch[(i-1)%n]["start"],arm=arm,
                                 mse=float(mse[i]),wave_power=float(truth_power[i]),dot=dot_i,power=power_i,
                                 gain=gain_i,orthogonal_gain=direct,reverse_gain=rev,swapped_gain=swap))
    error = replay(model,draw,geometry,ds,cases,check,role)
    return rows,error


def summary(d):
    rows = []
    by = ["role","seed","arm"]
    cols = ["mse","wave_power","dot","power","gain","orthogonal_gain","reverse_gain","swapped_gain"]
    for lo,hi in ((1,20),(21,40),(41,60),(61,100),(161,200),(21,200)):
        a = d[(d.t>=lo-1)&(d.t<hi)]
        re = a.groupby(by+["condition","file"])[cols].mean().groupby(by+["condition"]).mean()
        macro = re.groupby(by).mean().assign(condition="equal_Re").set_index("condition",append=True)
        rows.append(pd.concat((re,macro)).reset_index().assign(lo=lo,hi=hi))
    s = pd.concat(rows,ignore_index=True)
    for k in ("gain","orthogonal_gain","reverse_gain","swapped_gain"):
        s[k+"_pct"] = 100*s[k]/s.mse
    s["cosine"] = s["dot"]/np.sqrt(s.power*s.wave_power).clip(lower=1e-22)
    return s


if __name__=="__main__":
    configure("cuda")
    model = Forecast()
    draw = IssuedDraw(model.gain.path.native.native)
    model.gain.path.native = draw
    geometry = head_geometry(draw.native.net.net.out)
    ds = Episodes("dipred","fit")
    dev = Episodes("dipred","dev")
    diagnostics = []
    for seed in (42,7):
        cases = ds.cases(200,"fit",seed)
        sums,base,err_fit = gather(model,draw,geometry,ds,cases)
        print("source moments",seed,len(cases),err_fit,flush=True)
        weights,folds,fit = fit_folds(sums,base,seed)
        del sums
        d,err1 = evaluate(model,draw,geometry,ds,cases,"fit",seed,weights,folds)
        vals,err2 = evaluate(model,draw,geometry,dev,dev.cases(200,"dev"),"dev",seed,weights,folds)
        path = ROOT/"results"
        pd.DataFrame(fit).to_csv(path/f"full_residual_head_space_training_{seed}.csv",index=False)
        table = pd.DataFrame(d+vals)
        table.to_csv(path/f"full_residual_head_space_records_{seed}.csv.gz",index=False)
        s = summary(table)
        s.to_csv(path/f"full_residual_head_space_summary_{seed}.csv",index=False)
        # Store only source-fitted effective linear maps; basis is determined by the frozen head.
        np.savez_compressed(ROOT/"weights"/f"full_residual_head_space_{seed}.npz",
                            basis=geometry[0].cpu().numpy(),
                            **{f"fold{k}_stage{a}":w.float().cpu().numpy() for (k,a),w in weights.items()})
        diagnostics.append(dict(seed=seed,source_cases=len(cases),dev_cases=len(dev.cases(200,"dev")),
                                native_rank=40,nullity=392,max_null_weight=geometry[2],
                                max_output_reconstruction_error=max(err_fit,err1,err2),native_labels=[99,66,33,0]))
        (path/"full_residual_head_space_audit.json").write_text(json.dumps(diagnostics,indent=2)+"\n")
        print(s.query('condition=="equal_Re" and lo==21').pivot_table(index=["role","hi"],columns="arm",
              values="gain_pct").round(4).to_string(),flush=True)
