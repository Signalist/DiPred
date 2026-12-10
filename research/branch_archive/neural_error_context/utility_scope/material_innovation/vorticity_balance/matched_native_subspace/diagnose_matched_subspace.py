"""Attribution of actual corrections and matched-energy Native direction probes."""
import argparse
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from episode_model import coarse
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import ROOT as PRIOR, load, predict
from fit_response_reliability import assemble
from fit_episode import strategy
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from medium_matching import matched_ids
from observation_space import (components,equal_directions,geometry,inputs,motion,power,
                               reconstruct,sites,source_covariance)
from paired_windows import common_values,paired_indices
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT=Path(__file__).resolve().parent


def keys(panel,ids=slice(None)):
    return panel.data["rows"].iloc[ids][["file","group","boundary","rate"]].reset_index(drop=True)


def targets(model,bundle,mode,t):
    d,_=predict(model,(bundle,bundle),mode)
    return t+d.to(t)


def directions(p,idx,q,wrong,training):
    h=p.data["refs"][HISTORY][idx]
    raw=motion(p.data["refs"]["native"][idx]-h)
    prior=motion(h)
    a,b,_=components(raw,q)
    _,c,_=components(prior,q)
    _,d,_=components(raw,wrong)
    _,f,_=components(raw,training)
    return equal_directions(dict(native_inside=a,native_outside=b,history_outside=c,
                                 shifted_outside=d,source_outside=f,native_low=raw))


def gathered(p,ids,archive,base,proxy,model):
    z=assemble(p,ids,archive,base,proxy)
    point=targets(model,z,"pair_mse",z.anchor)
    return z,point


def attribution(panel,meta,fold,seed,label,base,target,action,rows,stats):
    forecast=base+action
    records(rows,panel,fold,label,0,seed,forecast.cpu())
    e=(target-base).double()
    d=action.double()
    fx=(e-d).square()
    energy=d.square()
    aligned=2*e*d
    axis=(1,2,3,4)
    v=torch.stack((e.square().mean(axis),fx.mean(axis),aligned.mean(axis),energy.mean(axis),
                   2*(motion(e)*motion(d)).mean(axis),motion(d).square().mean(axis)),dim=1)
    torch.testing.assert_close(v[:,1],v[:,0]-v[:,2]+v[:,3],atol=1e-12,rtol=1e-8)
    stats.extend(dict(**r,scope=panel.scope,seed=seed,fold=fold,arm=label,base=z[0],mse=z[1],
                      alignment=z[2],energy=z[3],dynamic_alignment=z[4],dynamic_energy=z[5])
                 for r,z in zip(meta.to_dict("records"),v.tolist()))


def learn_scalar(parts):
    a,b={},{}
    for meta,e,directions_ in parts:
        n=meta.file.map(meta.file.value_counts()).to_numpy()
        weights=e.new_tensor(1./n)[:,None,None,None]
        for r in (1,2):
            keep=meta.rate.to_numpy()==r
            for k,d in directions_.items():
                key=(k,r)
                a[key]=a.get(key,0)+(d[keep]*e[keep]*weights[keep]).sum()
                b[key]=b.get(key,0)+(d[keep].square()*weights[keep]).sum()
    return {k:float((v/b[k].clamp_min(1e-12)).clamp(-1.,1.)) for k,v in a.items()}


def oracle(d,e):
    n,s,t,k=d.shape
    v=d.reshape(n,s,t//4,4,k)
    observed=e.reshape_as(v)
    a=(v*observed).sum(dim=(-2,-1))/v.square().sum(dim=(-2,-1)).clamp_min(1e-12)
    return (v*a.clamp(-1.,1.)[...,None,None]).reshape_as(d),a


def pair_audit(p,meta,C,y,q,A,fold,seed,rows):
    fast,slow=paired_indices(p.data["rows"])
    true_fast,true_slow=common_values(y,p.data["rows"],exact=True)
    a,b=common_values(C,p.data["rows"])
    t=(motion(true_fast-a),motion(true_slow-b))
    torch.testing.assert_close(q[fast]@q[fast].mT,q[slow]@q[slow].mT,atol=3e-7,rtol=1e-6)
    for label,action in A.items():
        a,b=common_values(action,p.data["rows"])
        a,b=motion(a),motion(b)
        d=(a,b)
        for i,ref in enumerate((fast,slow)):
            x=d[i].double()
            cross=d[1-i].double()
            e=t[i].double()
            dims=(1,2,3,4)
            pow_x=x.square().mean(dims)
            pow_y=cross.square().mean(dims)
            cross=cross*(pow_x/pow_y.clamp_min(1e-25)).sqrt()[:,None,None,None,None]
            ap=(x*e).mean(dims)*2
            bp=(cross*e).mean(dims)*2
            norm=e.square().mean(dims)
            agree=(x*cross).mean(dims)/pow_x.clamp_min(1e-20)
            pc=torch.stack((norm,pow_x,ap,bp,agree),dim=1)
            rows.extend(dict(**m,scope=p.scope,seed=seed,fold=fold,arm=label,base=v[0],energy=v[1],
                             own_alignment=v[2],swapped_alignment=v[3],cosine=v[4])
                        for m,v in zip(meta.iloc[ref].to_dict("records"),pc.tolist()))


@torch.inference_mode()
def run(role,seed):
    torch.backends.cuda.matmul.allow_tf32=False
    bank=MatchedWindows()
    refs=HiddenArchive()
    root=PRIOR/"fits"/f"{role}_{seed}"
    receipts=read_json(root/"receipt.json")
    out=ROOT/"diagnostics"/f"{role}_{seed}"
    out.mkdir(exist_ok=True,parents=True)
    rows,stats,scalars,paired,signs=[],[],[],[],[]
    for fold in range(len(FOLDS)):
        a,b,held,matched,_,cut,*_=bank.fold(fold)
        n=len(a.data["rows"])
        labels=matched_ids(matched,n)
        slots=[(a,labels["measured"])]
        if role=="mixed":
            slots.append((b,[j-n for j in labels["numerical"]]))
        base,proxy=strategy(role,fold,seed,cut)
        modes={}
        for arm in ("pair_mse","pair_history_query","pair_aligned"):
            path=root/str(fold)/arm
            assert sha_file(path/"receipt.json")==receipts["fits"][f"{fold}/{arm}"]
            modes[arm]=load(path,960)
        observed=[]
        for p,ix in slots:
            meta=keys(p,ix)
            c=inputs(p,ix)[2]
            weights=c.new_tensor(1/meta.file.map(meta.file.value_counts()).to_numpy())
            observed.append((c,weights))
        prior=source_covariance(observed)
        train=[]
        for index,(p,ix) in enumerate(slots):
            _,c=gathered(p,ix,refs,base,proxy,modes["pair_mse"])
            x=observed[index][0]
            meta=keys(p,ix)
            q,w,s=(geometry(x,prior,mode)[0] for mode in ("local","shifted","source"))
            d=directions(p,ix,q,w,s)
            error=sites(coarse(p.data["y"][ix]-c)).double()
            train.append((meta,error,d))
        alpha=learn_scalar(train)
        scalars.extend(dict(fold=fold,seed=seed,arm=k,rate=r,alpha=v) for (k,r),v in alpha.items())
        source={k for p,ix in slots for k in tensor_keys(p.data["x"][ix])}
        for p in held:
            ix=slice(None)
            meta=keys(p)
            assert source.isdisjoint(tensor_keys(p.data["x"]))
            x=inputs(p,ix)[2]
            basepoint,C=gathered(p,ix,refs,base,proxy,modes["pair_mse"])
            truth=p.data["y"]
            q,w,s=(geometry(x,prior,mode)[0] for mode in ("local","shifted","source"))
            records(rows,p,fold,"direct_960",0,seed,C.cpu())
            h=targets(modes["pair_history_query"],basepoint,"pair_history_query",basepoint.anchor)
            native=targets(modes["pair_aligned"],basepoint,"pair_aligned",basepoint.anchor)
            switched=targets(modes["pair_aligned"],basepoint,"pair_history_query",basepoint.anchor)
            records(rows,p,fold,"history_query_960",0,seed,h.cpu())
            d=native-h
            records(rows,p,fold,"aligned_960",0,seed,native.cpu())
            learned=components(d,q)
            torch.testing.assert_close(sum(learned),d,rtol=2e-5,atol=1e-8)
            for name,v in zip(("learned_history_space","learned_novel_space","learned_fine"),learned):
                attribution(p,meta,fold,seed,name,h,truth,v,rows,stats)
                attribution(p,meta,fold,seed,name+"_dynamic",h,truth,motion(v),rows,stats)
            attribution(p,meta,fold,seed,"learned_all",h,truth,d,rows,stats)
            attribution(p,meta,fold,seed,"fixed_weight_native_switch",switched,truth,native-switched,rows,stats)
            e=sites(coarse(truth-C)).double()
            banked=directions(p,ix,q,w,s)
            own={}
            for key,d in banked.items():
                a=alpha[(key,1)]*(meta.rate.eq(1).to_numpy())+alpha[(key,2)]*(meta.rate.eq(2).to_numpy())
                g=reconstruct(d*d.new_tensor(a)[:,None,None,None],C)
                attribution(p,meta,fold,seed,"signed_"+key,C,truth,g,rows,stats)
                u,coeff=oracle(d,e)
                v=reconstruct(u,C)
                attribution(p,meta,fold,seed,"offline_"+key,C,truth,v,rows,stats)
                own[key]=g
                fractions=(coeff<0).double().mean((1,2)).tolist()
                signs.extend(dict(**m,scope=p.scope,fold=fold,seed=seed,arm=key,negative_fraction=f)
                             for m,f in zip(meta.to_dict("records"),fractions))
            pair_audit(p,meta,C,truth,q,own,fold,seed,paired)
        print("Same physical targets, orthogonal learned-action and rank-matched Native tests",role,seed,fold,flush=True)
    raw=with_columns(pd.DataFrame(rows))
    key=["scope","file","boundary","rate","arm","checkpoint","seed"]
    assert not raw.duplicated(key+["lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(stats).to_csv(out/"window_actions.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(paired).to_csv(out/"common_clock.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(signs).to_csv(out/"oracle_sign.csv",index=False)
    pd.DataFrame(scalars).to_csv(out/"source_coefficients.csv",index=False)
    save_receipt(out,"receipt.json",code={k:sha_file(ROOT/k) for k in ("diagnose_matched_subspace.py","observation_space.py","PROTOCOL.md")},
                 baseline=sha_file(root/"receipt.json"),source=bank.provenance,
                 archive=sha_file(RECORD/"receipt.json"),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=("measured","mixed"),default="measured")
    cli.add_argument("--seed",choices=(42,7,109),type=int,default=42)
    a=cli.parse_args()
    configure()
    run(a.role,a.seed)
