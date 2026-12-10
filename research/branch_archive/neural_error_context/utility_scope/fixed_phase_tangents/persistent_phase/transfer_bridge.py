"""Measure when signed displacement transfers across auxiliary versus issued forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from calibration_data import held_archive, held_fold, source
from differential_data import Support
from fit_dynamic import setup
from fit_mixed_piv import base_meta
from fit_phase import GZIP, save, trusted
from phase_basis import limit, reconstruct, rms
from phase_state import support_response, tangents
from piv_bridge import SPLITS, common, loaded_bridge
from refinement_net import build
from ridge_field_refinement import forecast
from run_phase import SEEDS, locked
from stage_refinement_fields import filestamp, trusted_bank
from train_phase_state import packet, source_data

from run_persistent import HERE

OUT=HERE/"transfer"
TREATMENTS={"signed":"signed_state","shifted":"shifted_state"}
GRID=(0.,.125,.25,.5,.75,1.)


def fields(x,p,helper,units):
    prefix=x[:,:,:16].contiguous()
    with torch.inference_mode():
        short,_=helper.forecasts(prefix)
    derivative=tangents(short-prefix.mean(2,keepdim=True))/units
    short_ref=short/units
    discrepancy=x[:,:,16:20]/units-short_ref
    old,forward={},{}
    for key,arm in TREATMENTS.items():
        s=4*p["observed"][arm][:,:,:8]
        pair=s[:,:2].mean(1)
        future=s.mean(1)
        old[key]=(derivative*pair[:,:,None,None,None,None]).sum(1)
        forward[key]=(p["jac"]@future[:,None,:,None]).squeeze(-1)
    return discrepancy,old,forward


def dot(x,y):
    return (x*y).mean((1,3,4))


def best_grid(scores,rows):
    z=pd.DataFrame({str(a):x.mean(1).cpu().numpy() for a,x in scores.items()})
    z=z.assign(file=rows.file.to_numpy()).groupby("file").mean().mean()
    winner=max(GRID,key=lambda k:float(z[str(k)]))
    return float(winner)


def coefficients(rows,p,error,short,future):
    solution={}
    detail=[]
    for mode,v in short.items():
        y=dot(error,v)
        energy=dot(v,v)
        s={a:2*a*y-a*a*energy for a in GRID}
        d={}
        for a in GRID:
            d_a=limit(future[mode]*a,p["cap"])*p["scale"]
            y_a=p["response"]*p["scale"]
            d[a]=(2*d_a*y_a-d_a.square()).sum(-1)
        solution["short/"+mode]=best_grid(s,rows)
        solution["future/"+mode]=best_grid(d,rows)
        for task,move in (("short",s),("future",d)):
            for a,b in move.items():
                detail.append(rows[["file","group","rate","origin"]].assign(
                    task=task,variant=mode,multiplier=a,net=b.mean(1).cpu().numpy()))
    return solution,pd.concat(detail,ignore_index=True)


def rows_for(rows,seed,scope,task,variant,err,base_delta,cal_delta,weight):
    e0=dot(err*weight,err)/weight.mean((1,3,4))
    a=dot(err*weight,base_delta)/weight.mean((1,3,4))
    s=dot(base_delta*weight,base_delta)/weight.mean((1,3,4))
    et=dot((err-cal_delta)*weight,err-cal_delta)/weight.mean((1,3,4))
    factor=a/s.clamp_min(1e-20)
    alpha=factor.clamp(0,1)
    signed=factor.clamp(-1,1)
    r=rows.loc[rows.index.repeat(err.shape[2])].reset_index(drop=True)
    values=dict(reference=e0,alignment=a,energy=s,uncalibrated=e0-2*a+s,
                calibrated=et,positive_bound=e0-2*a*alpha+s*alpha.square(),
                signed_bound=e0-2*a*signed+s*signed.square())
    return r.assign(seed=seed,task=task,variant=variant,scope=scope,lead=np.tile(np.arange(1,err.shape[2]+1),len(rows)),
                    **{k:v.flatten().cpu().numpy() for k,v in values.items()})


def read_transfer(p,short,forward,factors):
    future={}
    for arm,z in forward.items():
        unscaled=limit(z,p["cap"])
        selected=limit(z*factors["future/"+arm],p["cap"])
        future[arm]=(reconstruct(p["q"],unscaled*p["scale"],p["base"]),
                     reconstruct(p["q"],selected*p["scale"],p["base"]))
    earlier={arm:(v,v*factors["short/"+arm]) for arm,v in short.items()}
    return earlier,future


@torch.inference_mode()
def issue():
    from dataset_v5 import LOCAL

    setup()
    torch.set_num_threads(4)
    helper=Support()
    train,_,_=source()
    archive=held_archive()
    old,old_note=trusted_bank("poitiers_inputs")
    orig,orig_note=trusted_bank("poitiers_predictions")
    assert old["rows"]==orig["rows"] and not orig_note["read_future"]
    rate=np.full(len(old["rows"]),2)
    raw=common(pd.DataFrame(dict(rate=rate)),old["raw"])
    units=old_note["scale"]
    old_moves,short_scores={},[]
    ward=OUT/"poitiers"
    ward.mkdir(exist_ok=True,parents=True)
    # The cut-8/12 shift used to predict cut-16 observations must ignore frames >=16.
    x0=train["raw"]["x"][:2].cuda()
    x1=x0.clone()
    x1[:,:,16:]+=0.037
    a,b=(support_response(v,helper) for v in (x0,x1))
    for k in TREATMENTS.values():
        torch.testing.assert_close(a[k][:,:2],b[k][:,:2],rtol=0,atol=0)
    for seed in SEEDS:
        for j in range(4):
            loc=OUT/str(seed)/str(j)
            loc.mkdir(exist_ok=True,parents=True)
            w,fac,scalar,identity=locked(seed,j)
            rows,_,p=source_data(seed,j,train,fac,scalar,helper)
            reg=pd.DataFrame(train["rows"]).reset_index().rename(columns={"index":"raw_pos"})
            rows_,ix=rows.merge(reg[["file","group","rate","origin","raw_pos"]],
                                on=["file","group","rate","origin"],validate="one_to_one").pipe(
                                    lambda z:(z.drop(columns="raw_pos"),z.raw_pos.to_numpy()))
            assert rows_.file.tolist()==rows.file.tolist()
            x=train["raw"]["x"][ix].cuda()
            e,s,z=fields(x,p,helper,1.)
            factors,detail=coefficients(rows,p,e,s,z)
            detail.to_csv(loc/"source_scalar_grid.csv.gz",index=False,compression=GZIP)
            panel,held,h,truth,refs=held_fold(j,seed,archive)
            metadata,*_=loaded_bridge(j)
            ids=np.flatnonzero(metadata.panel.eq(panel)&metadata.group.isin(SPLITS[j]))
            assert base_meta(metadata.iloc[ids]).input_sha256.tolist()==held.input_sha256.tolist()
            x=archive[2]["x"][ids].cuda()
            q=packet(h,x,refs["native"].cuda(),forecast(h,w)-h.mean,fac,scalar,helper)
            es,ss,ff=fields(x,q,helper,1.)
            m=held[["file","group","rate","origin","input_sha256"]]
            earlier,future=read_transfer(q,ss,ff,factors)
            y=truth.cuda()-q["base"]
            res=[rows_for(m,seed,panel,task,arm,err,d,a,torch.ones_like(err[:,:1])) for task,pack,err in
                 (("short",earlier,es),("future",future,y)) for arm,(d,a) in pack.items()]
            pd.concat(res,ignore_index=True).to_csv(loc/"paired_leads.csv.gz",index=False,compression=GZIP)
            save(loc,scope=panel,seed=seed,fold=j,scalars=factors,source_groups=sorted(rows.group.unique().astype(int).tolist()),
                 held_groups=sorted(held.group.unique().astype(int).tolist()),center=identity,
                 legal_earlier_prediction_parity=True,new_native_denoises=0,new_confirmation_opened=0)
            if j==3:
                k=str(seed)
                h=build(raw["x"],raw["signed"],rate,raw["native"],old["specialist"][k]*units,
                        old["additive"][k]*units)
                x=raw["x"].cuda()
                d=orig["fields"][f"{seed}/matched_ridge"].cuda()*units-h.mean
                p_=packet(h,x,raw["native"].cuda(),d,fac,scalar,helper,units=units)
                es,ss,ff=fields(x,p_,helper,units)
                earlier,future=read_transfer(p_,ss,ff,factors)
                m=pd.DataFrame(old["rows"])[["file","group","origin"]].assign(rate=2)
                for a,(v,g) in earlier.items():
                    short_scores.append(rows_for(m,seed,"poitiers","short",a,es,v,g,torch.ones_like(es[:,:1])))
                old_moves[k]=dict(base=p_["base"].cpu(),fields={a:[v.cpu(),g.cpu()] for a,(v,g) in future.items()})
            print(seed,j,panel,factors,flush=True)
    path=LOCAL/"fixed_blend_residual"/"fixed_phase_transfer_poitiers.pt"
    tmp=path.with_suffix(".part")
    torch.save(old_moves,tmp)
    tmp.replace(path)
    pd.concat(short_scores,ignore_index=True).to_csv(ward/"short.csv.gz",index=False,compression=GZIP)
    save(ward,not_opened=True,cache=path.name,cache_sha=filestamp(path),code=filestamp(__file__),
         new_native_denoises=0,new_confirmation_opened=0)


def score_old():
    from dataset_v5 import LOCAL
    from poitiers_refinement import old_data

    torch.set_num_threads(4)
    p=OUT/"poitiers"
    lock=trusted(p,"short.csv.gz")
    path=LOCAL/"fixed_blend_residual"/lock["cache"]
    assert lock["not_opened"] and filestamp(path)==lock["cache_sha"]
    f=torch.load(path,map_location="cpu",weights_only=True)
    old,truth_hash,y=old_data(True)
    m=pd.DataFrame(old["rows"])[["file","group","origin"]].assign(rate=2)
    rows=[]
    for s,values in f.items():
        err=y["y"]-values["base"]
        weight=y["mask"][:,None].to(err)
        for arm,(v,g) in values["fields"].items():
            rows.append(rows_for(m,int(s),"poitiers","future",arm,err,v,g,weight))
    frames=[pd.read_csv(p/"short.csv.gz"),*rows]
    d=p/"scored"
    d.mkdir(exist_ok=True)
    pd.concat(frames,ignore_index=True).to_csv(d/"paired_leads.csv.gz",index=False,compression=GZIP)
    save(d,lock_sha=filestamp(p/"receipt.json"),truth=truth_hash,scoring_code=filestamp(__file__),
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("stage",choices=("issue","poitiers"))
    (issue if args.parse_args().stage=="issue" else score_old)()
