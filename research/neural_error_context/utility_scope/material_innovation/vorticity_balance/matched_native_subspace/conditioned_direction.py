"""Test signed conditional coefficients using genuinely group-held source residuals."""
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file
from crossfit_native_coefficients import divided,xpart
from data_band import MatchedWindows
from diagnose_matched_subspace import attribution,directions,keys,targets
from episode_model import UNIT,coarse,matched_mismatch
from fit_episode import strategy
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import ROOT as PRIOR,load
from fit_response_reliability import assemble
from hidden_cache import HiddenArchive,tensor_keys
from medium_matching import matched_ids
from observation_space import geometry,inputs,reconstruct,sites,source_covariance
from prepare_prefix_direction import CUTS
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
FEATURES=("motion","signed","absolute","shifted")
BRANCH=("native_inside","native_outside","history_outside")


def sample(v,k):
    z=F.avg_pool3d(v,(k,2,2)).permute(0,3,4,2,1)
    return z.flatten(1,2).double()


def feature_pack(z,common):
    exposed=sample(z.current,4)
    observed=z.error.movedim(-1,3).flatten(2,3)
    assert observed.shape[2]==6
    c=coarse(common)
    change=torch.cat([c[:,:,k:k+2]-c[:,:,k-1:k] for k in CUTS],dim=2)/UNIT
    labels={"motion":change,"signed":observed,"absolute":observed.abs(),"shifted":matched_mismatch(observed)}
    d={}
    for k,v in labels.items():
        loc=sample(v.asinh(),1).flatten(-2)
        d[k]=torch.cat((exposed,loc[:,:,None].expand(-1,-1,5,-1)),dim=-1)
    return d


def basis(p,ix,c,moment):
    a,b,d=(geometry(c,moment,k)[0] for k in ("local","shifted","source"))
    return directions(p,ix,a,b,d)


def flatten(v):
    n,s,t,k=v.shape
    assert t==20
    return v.reshape(n,s,5,4*k)


def table(raw,d,y,w):
    """Fit coefficients by the weighted physical risk of applying the direction."""
    mass=d.square().mean(-1)*w[:,None,None]
    align=(d*y).mean(-1)*w[:,None,None]
    total=mass.sum().clamp_min(1e-14)
    size=(mass.unsqueeze(-1)*raw).sum((0,1,2))/total
    spread=((raw-size).square()*mass.unsqueeze(-1)).sum((0,1,2)).div(total).sqrt().clamp_min(.03)
    x=(raw-size)/spread
    x=torch.cat((x,x.new_ones((*x.shape[:-1],1))),dim=-1).flatten(0,-2)
    m=mass.flatten()
    b=align.flatten()
    ridge=x.new_full((x.shape[-1],),.07)
    ridge[-1]=0.
    coef=torch.linalg.solve((x.mT@(x*m[:,None]))/total+torch.diag(ridge),(x.mT@b)/total)
    return size,spread,coef


def predict(phi,weights):
    center,spread,value=weights
    x=(phi-center)/spread
    return (x@value[:-1]+value[-1]).clamp(-1.,1.)


@torch.inference_mode()
def run():
    torch.backends.cuda.matmul.allow_tf32=False
    bank,archive=MatchedWindows(),HiddenArchive()
    ref=PRIOR/"fits"/"measured_42"
    cross=ROOT/"crossfit"
    proof=read_json(cross/"receipt.json")
    out=ROOT/"conditional"
    out.mkdir(exist_ok=True)
    rows,stats,raw=[],[],[]
    for fold in range(len(FOLDS)):
        a,_,held,match,_,cut,*_=bank.fold(fold)
        ix=matched_ids(match,len(a.data["rows"]))["measured"]
        meta=keys(a,ix)
        point,proxy=strategy("measured",fold,42,cut)
        sample_case=assemble(a,ix,archive,point,proxy)
        fit=load(ref/str(fold)/"pair_mse",960)
        nested=torch.empty_like(sample_case.anchor)
        for j,leave in enumerate(divided(meta)):
            use=list(meta.index[meta.group.isin(leave)])
            old=cross/str(fold)/str(j)
            assert sha_file(old/"receipt.json")==proof["fits"][f"{fold}/{j}"]
            x=xpart(sample_case,use)
            nested[use]=targets(load(old,960),x,"pair_mse",x.anchor)
        train_common=inputs(a,ix)[2]
        w=sample_case.anchor.new_tensor(1/meta.file.map(meta.file.value_counts()).to_numpy())
        moment=source_covariance([(train_common,w)])
        train_v=basis(a,ix,train_common,moment)
        feat=feature_pack(sample_case,train_common)
        target=flatten(sites(coarse(a.data["y"][ix]-nested)).double())
        models={}
        for rate in (1,2):
            mask=meta.rate.eq(rate).to_numpy()
            for mode in BRANCH:
                direction=flatten(train_v[mode][mask])
                for legal,x in feat.items():
                    models[(mode,legal,rate)]=table(x[mask],direction,target[mask],w.double()[mask])
        seen=set(tensor_keys(a.data["x"][ix]))
        for p in held:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            z=assemble(p,slice(None),archive,point,proxy)
            center=targets(fit,z,"pair_mse",z.anchor)
            records(rows,p,fold,"direct_960",0,42,center.cpu())
            common=inputs(p,slice(None))[2]
            new=basis(p,slice(None),common,moment)
            feat=feature_pack(z,common)
            meta=keys(p)
            for mode in BRANCH:
                for legal,x in feat.items():
                    gain=x.new_empty(x.shape[:-1])
                    for r in (1,2):
                        use=meta.rate.eq(r).to_numpy()
                        gain[use]=predict(x[use],models[(mode,legal,r)])
                    d=(flatten(new[mode])*gain[...,None]).reshape_as(new[mode])
                    label=f"{mode}_{legal}"
                    attribution(p,meta,fold,42,label,center,p.data["y"],reconstruct(d,center),rows,stats)
                    magnitude=gain.square().mean((1,2)).sqrt().tolist()
                    raw.extend(dict(**m,scope=p.scope,fold=fold,arm=label,rms_scale=f)
                               for m,f in zip(meta.to_dict("records"),magnitude))
        print("Legal signed conditioning and strict source-held residual target",fold,flush=True)
    data=with_columns(pd.DataFrame(rows))
    key=["scope","file","boundary","rate","checkpoint","seed","arm"]
    assert not data.duplicated(key+["lead"]).any() and data.groupby(key).lead.nunique().eq(20).all()
    data.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(stats).to_csv(out/"window_actions.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(raw).to_csv(out/"rms_scales.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),nested=sha_file(cross/"receipt.json"),
                 anchor=sha_file(ref/"receipt.json"),data=bank.provenance,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    configure()
    run()
