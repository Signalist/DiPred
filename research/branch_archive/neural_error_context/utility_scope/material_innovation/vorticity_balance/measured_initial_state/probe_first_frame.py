"""Pair first-frame direction bounds and legal ridge estimates by original trajectory."""

from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from acquire import CACHE
from acquire_poitiers import sha_file,write
from fit_measured_scope import with_columns
from fit_signed_state import inputs,readouts
from initial_inputs import KEYS,ROOT,SEED,fields,fold,observed,sources
from issue_nested_motion import OUT as NESTED
from local_context_operator import SCALE,pool
from physical_scores import fit_scores
from regime_data import HISTORY
from run_innovations import read_json
from score_external import GZIP

OUT = ROOT/"probe"
MODES = ("ridge_signed","ridge_mispaired","ridge_motion","ridge_blank")
LAMBDA = .03


def mismatched(e,seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shifts = torch.randint(1,3,(len(e),),generator=generator).to(e.device)
    order = (torch.arange(e.shape[2],device=e.device)[None,:] + 4*shifts[:,None])%e.shape[2]
    index = order[:,None,:,None,None].expand_as(e)
    return torch.gather(e,2,index)


def legal_fields(p,x,base,seed):
    a,e,_,q = p["features"]
    h,b = (p["refs"][k] for k in (HISTORY,"native"))
    end = x[:,:,-1:]
    last = (end-x[:,:,-2:-1])/SCALE
    rate = torch.as_tensor(p["rows"].rate.to_numpy(),device=x.device)
    d = base[:,:,:1]
    directions = (end-d,b[:,:,:1]-h[:,:,:1],SCALE*last,base[:,:,1:2]-d)
    actual = pool(torch.cat((x[:,:,-6:]-end,base[:,:,:4]-end,h[:,:,:4]-d),dim=2))/SCALE
    reference = torch.cat((q[:,:,:4].flatten(1,2),actual.asinh().flatten(1,2),
                           (pool(end)/SCALE).asinh().flatten(1,2)),dim=1)
    support = {"ridge_signed":e,"ridge_mispaired":mismatched(e,seed),"ridge_motion":p["motion"],
               "ridge_blank":torch.zeros_like(e)}
    groups = {name:torch.cat((reference,z.flatten(1,2)),dim=1) for name,z in support.items()}
    return groups,directions,rate


def linear_rows(raw,mean,scale):
    p = raw.permute(0,2,3,1).flatten(0,2).double()
    z = (p-mean)/scale
    return torch.cat((z,torch.ones_like(z[:,:1])),dim=-1)


def fit_ridge(features,target):
    layout = features.permute(0,2,3,1).reshape(-1,features.shape[1]).double()
    mean = layout.mean(dim=0)
    scale = layout.std(dim=0,unbiased=False).clamp_min(.05)
    X = linear_rows(features,mean,scale)
    y = target.permute(0,2,3,1).flatten(0,2).double()/SCALE
    penalty = torch.eye(X.shape[-1],device=X.device,dtype=X.dtype)*LAMBDA*len(X)
    penalty[-1,-1] = 0
    beta = torch.linalg.solve(X.T@X+penalty,X.T@y)
    return mean,scale,beta


def predict_ridge(mean,scale,beta,target):
    n,_,h,w = target.shape
    value = (linear_rows(target,mean,scale)@beta).reshape(n,h,w,2).permute(0,3,1,2)
    return value.to(target).repeat_interleave(4,dim=2).repeat_interleave(4,dim=3)*SCALE


def fit_axes(target,axes,rate):
    values = torch.stack(axes,dim=1)
    factors = []
    for k in (1,2):
        use = rate.eq(k)
        z = values[use].transpose(0,1).flatten(1).double()
        y = target[use].flatten().double()
        eye = torch.eye(len(axes),device=z.device,dtype=z.dtype)
        covariance = z@z.T/z.shape[-1]
        scale = covariance.diagonal().mean()
        factors.append(torch.linalg.solve(covariance+.02*scale*eye,z@y/z.shape[-1]).float())
    return torch.stack(factors)


def bounded_choices(axes):
    d1,d2,d3,d4 = axes
    return {"boundary":(d1,), "history_pair":(d3,d4), "native":(d2,),
            "boundary_history":(d1,d3,d4), "native_and_history":(d1,d2,d3,d4)}


@torch.no_grad()
def attainable(e,axes):
    target = F.unfold(e,kernel_size=8,stride=8).transpose(1,2).double()
    V = torch.stack([F.unfold(z,kernel_size=8,stride=8).transpose(1,2) for z in axes],dim=-1).double()
    direction = V/V.square().sum(dim=-2,keepdim=True).sqrt().clamp_min(1e-10)
    work = torch.linalg.pinv(direction,rtol=1e-8)@target.unsqueeze(-1)
    projected = (direction@work).squeeze(-1)
    return F.fold(projected.transpose(1,2).float(),output_size=(32,64),kernel_size=8,stride=8)


def utility(e,d,batch,arm,fold,scope,phase):
    dims=(1,2,3)
    err=e.square().mean(dims)
    align=(2*e*d).mean(dims)
    energy=d.square().mean(dims)
    net=err-(e-d).square().mean(dims)
    torch.testing.assert_close(net,align-energy,atol=8e-10,rtol=3e-5)
    return [dict(scope=scope,fold=fold,file=r["file"],group=r["group"],rate=r["rate"],boundary=r["boundary"],
                 arm=arm,stage=phase,base_mse=a,twice_alignment=b,increment_energy=c,improvement=d)
            for r,(a,b,c,d) in zip(batch,torch.stack((err,align,energy,net),dim=1).detach().cpu().tolist())]


@torch.no_grad()
def run():
    panels,groups,middle,identity = sources()
    archive = fields((*panels.values(),middle))
    stamp = read_json(NESTED/"receipt.json")
    file = CACHE/stamp["cache"]
    assert sha_file(file)==stamp["cache_sha256"] and not stamp["future_targets_in_cache"]
    bank = torch.load(file,map_location="cpu",weights_only=True)
    OUT.mkdir(exist_ok=True)
    definition=OUT/"definition.json"
    spec=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"FIRST_PROBE_PROTOCOL.md"),
              data=identity,nested=sha_file(NESTED/"receipt.json"),lambda_fixed=LAMBDA)
    if not definition.exists():
        write(definition,spec)
    assert read_json(definition)==spec
    rows,alignment,geometry,fit_coeffs = [],[],[],[]
    for f,g in enumerate(groups):
        _,_,source,test,legal,idx,scope=fold(panels,g,middle,f)
        mark=bank["folds"][f]
        assert mark["train_rows"]==source["rows"][KEYS].to_dict("records")
        assert mark["outer_rows"]==legal["rows"][KEYS].to_dict("records") and mark["scope"]==scope
        base,point=mark["train"].cuda(),mark["outer"].cuda()
        source_x,legal_x=observed(source,archive),observed(legal,archive)
        Ftrain,dirs,Rtrain=legal_fields(source,source_x,base,48200+f)
        Ftest,axes,Rtest=legal_fields(legal,legal_x,point,27890+f)
        train_error=(source["y"]-base)[:,:,0]
        test_error=(legal["y"]-point)[:,:,0]
        low_train=pool(train_error.unsqueeze(2)).squeeze(2)
        low_test=pool(test_error.unsqueeze(2)).squeeze(2)
        low_test=low_test.repeat_interleave(4,dim=2).repeat_interleave(4,dim=3)
        Y=inputs(test,idx)
        score_fields={"fixed_motion":torch.zeros_like(test_error)}
        fitted_map = {}
        for key in MODES:
            W = fit_ridge(Ftrain[key],low_train)
            direction = predict_ridge(*W,Ftest[key])
            fitted_map[key]=direction
            score_fields[key]=direction
            alignment.extend(utility(test_error,direction,Y.rows,key,f,scope,"outer"))
            on_source=predict_ridge(*W,Ftrain[key])
            alignment.extend(utility(train_error,on_source,source["rows"].to_dict("records"),key,f,scope,"fit"))
        budget=fitted_map["ridge_motion"].square().mean((1,2,3),keepdim=True).sqrt()
        for key,direction in fitted_map.items():
            ratio=budget/direction.square().mean((1,2,3),keepdim=True).sqrt().clamp_min(1e-9)
            score_fields[key+"_matched_energy"]=direction*ratio
        source_axes,test_axes = (bounded_choices(tuple(z.squeeze(2) for z in v)) for v in (dirs,axes))
        for key,span in (("source_axes","native_and_history"),("source_axes_no_explicit_native","boundary_history"),
                         ("source_boundary","boundary")):
            scaled = fit_axes(train_error,source_axes[span],Rtrain)
            fit_coeffs.extend(dict(fold=f,scope=scope,rate=k,arm=key,coefficients=w)
                              for k,w in enumerate(scaled.tolist(),1))
            field = torch.stack(test_axes[span],dim=1)
            score_fields[key]=(scaled[Rtest-1,:,None,None,None]*field).sum(dim=1)
        for name,space in test_axes.items():
            estimate = attainable(test_error,space)
            geometry.extend(utility(test_error,estimate,Y.rows,name,f,scope,"true_first_only"))
        geometry.extend(utility(test_error,low_test,Y.rows,"coarse_exact",f,scope,"true_first_only"))
        for key,delta in score_fields.items():
            forecast=point.clone()
            forecast[:,:,0]+=delta
            rows.extend(dict(x,scope=scope) for x in readouts(Y,forecast,key,0 if key=="fixed_motion" else 480,
                                                             SEED,"measured",f))
        print(f,scope,"first-frame physical probe verified",flush=True)
    final=with_columns(pd.DataFrame(rows))
    keys = ["scope","file","boundary","rate","arm","checkpoint"]
    assert not final.duplicated(keys+["lead"]).any() and final.groupby(keys).lead.nunique().eq(20).all()
    comparisons=[(k,"fixed_motion") for k in (*MODES,"source_axes","source_axes_no_explicit_native","source_boundary")]
    comparisons.extend(("source_axes",k) for k in ("source_axes_no_explicit_native","source_boundary"))
    comparisons += [("ridge_signed",k) for k in (*MODES[1:],"source_axes")]
    comparisons += [("ridge_signed_matched_energy",k+"_matched_energy") for k in MODES[1:]]
    summary=fit_scores(final,comparisons,(480,))
    products={"physical_leads.csv.gz":final,"paired.csv":summary,"signed_utility.csv":pd.DataFrame(alignment),
              "true_span.csv":pd.DataFrame(geometry),"fit_axes.csv":pd.DataFrame(fit_coeffs)}
    for k,v in products.items():
        v.to_csv(OUT/k,index=False,compression=GZIP if k.endswith(".gz") else None)
    write(OUT/"receipt.json",dict(definition=sha_file(definition),new_native_denoises=0,new_confirmation_opened=0,
          fitted_first_frame_models=len(MODES)*len(groups),products={k:sha_file(OUT/k) for k in products}))
    print(summary.query("view=='full'&rate==0&metric=='first'")[
        ["scope","arm","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
