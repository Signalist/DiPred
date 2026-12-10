"""Compare alignment and correction energy on already-used real windows."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from build_issue import aux_full, short_forecasts
from episode_data import Support
from fit_cylinder_state import verify_clock
from history_basis import native_defaults
from kinematics_data import digest
from motion_controls import SEEDS
from run_innovations import KEYS, read_json, write
from score_prefix import tensor_hash
from sequence_model import low, synthesize
from train_lead_transition import HERE, PREVIOUS_STACK, PREVIOUS_WIDE, Issued, LeadPanel
from train_prefix import COMPRESS, configure
from transfer_relative import CACHE, DEST, LOCK, PREVIOUS, PRIOR_CACHE, get

OUT=HERE/"decomposition"


def bands(u):
    ll=synthesize(low(u))
    mean=u.mean(2,keepdim=True).expand_as(u)
    return dict(whole=u,low=ll,detail=u-ll,mean=mean,dynamic=u-mean)


def terms(index,reference,dest,truth,arm,seed):
    axes=(1,3,4)
    err=bands((truth-reference).double())
    delta=bands((dest-reference).double())
    result=[]
    base=index[list(KEYS)]
    for name in err:
        e,d=err[name],delta[name]
        mse=e.square().mean(axes)
        energy=d.square().mean(axes)
        inner=(e*d).mean(axes)
        angle=inner/(mse*energy).clamp_min(1e-28).sqrt()
        scale=inner/energy.clamp_min(1e-13)
        signed=2*inner-energy
        ideal=(mse-2*scale.clamp(0,2)*inner+scale.clamp(0,2).square()*energy)
        checks=(e-d).square().mean(axes)
        assert torch.allclose(checks,mse-signed,atol=1e-12,rtol=1e-9)
        code=torch.stack((mse,checks,energy,inner,signed,angle,scale,ideal),dim=-1).cpu().numpy()
        for j in range(code.shape[1]):
            a=code[:,j]
            result.append(base.assign(seed=seed,arm=arm,band=name,lead=j+1,reference_mse=a[:,0],
                        candidate_mse=a[:,1],energy=a[:,2],inner=a[:,3],utility=a[:,4],
                        cosine=a[:,5],oracle_scale=a[:,6],oracle_mse=a[:,7]))
    return pd.concat(result,ignore_index=True)


def clock(source):
    f=source[source.band.eq("whole")]
    v=f.groupby(["rate","file","lead"])[["energy","inner"]].mean().groupby(level=["rate","lead"]).mean()
    return (v.inner/v.energy.clip(lower=1e-13)).clip(0,2)


def apply_rate(v,idx,ref,wide):
    d=ref.new_tensor([v.loc[r].to_numpy() for r in idx.rate])[:,None,:,None,None]
    return ref+d*(wide-ref)


def existing_panel(name,seed,bundle):
    p=LeadPanel(name,seed)
    p.prepare(bundle,proxy=False)
    p.target()
    return p.idx,p.reference,p.stack,p.base,p.truth


def extension(seeds):
    issue=read_json(DEST/"issued.json")
    assert digest(LOCK)==issue["freeze"]
    p=get(CACHE/(issue["freeze"][:20]+"-issued.pt"),issue["sha256"])
    x=p["x"].cuda()
    idx=pd.DataFrame(p["meta"])
    rates=x.new_tensor(idx.rate.to_numpy())
    helper=Support()
    native_defaults()
    support=torch.cat([short_forecasts(z.contiguous(),helper) for z in x.split(8)]).cuda()
    aux=torch.cat([aux_full(z.contiguous(),helper) for z in x.split(8)]).cuda()
    out={}
    for seed in seeds:
        draw=p["prediction"][str(seed)]
        a,h,b=(draw[k].cuda() for k in ("strong_native","strict_history","native"))
        z=Issued(seed,stack=True)
        frames=[z.readout(x[i:i+8],a[i:i+8],h[i:i+8],b[i:i+8],aux[i:i+8],
                          rates[i:i+8],support[i:i+8],False) for i in range(0,len(x),8)]
        out[seed]=[torch.cat([u[k] for u in frames]) for k in ("reference","stack","base")]
    forecasts={str(seed):{k:tensor_hash(k,v) for k,v in zip(("reference","stack","wide"),z)}
               for seed,z in out.items()}
    r=read_json(PREVIOUS/"target.json")
    t=get(PRIOR_CACHE/r["target_path"],r["target_sha256"])
    for k in ("file","rate","origin","boundary","member"):
        assert idx[k].tolist()==[v[k] for v in t["rows"]]
    y=t["y"].cuda()
    verify_clock(idx,dict(x=x,y=y))
    return idx,out,y,forecasts


@torch.no_grad()
def main(seeds,which):
    configure()
    OUT.mkdir(exist_ok=True)
    dataset={}
    issued={}
    if which:
        i,d,y,issued=extension(seeds)
        dataset["forcing_extension"]={s:(i,*d[s],y) for s in seeds}
    all_rows=[]
    scale_lock={}
    for seed in seeds:
        bundle=Issued(seed,stack=True)
        idx,s,t,w,y=existing_panel("fit",seed,bundle)
        scale=clock(terms(idx,t,w,y,"wide_from_stack",seed))
        scale_lock[str(seed)]={str(r):scale.loc[r].tolist() for r in (1,2)}
        for name in ("source_held","registered_replay",*dataset):
            idx,s,t,w,y=dataset[name][seed] if name in dataset else existing_panel(name,seed,bundle)
            controls=(("wide_from_stack",t,w),("wide_from_anchor",s,w),("stack_from_anchor",s,t),
                      ("fit_clock_from_stack",t,apply_rate(scale,idx,t,w)))
            all_rows+=[terms(idx,a,b,y,arm,seed).assign(panel=name) for arm,a,b in controls]
    full=pd.concat(all_rows,ignore_index=True)
    table=OUT/"directions.csv.gz"
    full.to_csv(table,index=False,compression=COMPRESS)
    stats=("reference_mse","candidate_mse","energy","inner","utility","cosine","oracle_scale","oracle_mse")
    f=full.assign(segment=pd.cut(full.lead,[0,1,5,15,20],labels=["first","2-5","6-15","16-20"]))
    aggregate=[]
    for mode,sub in (("all",f.assign(segment="all")),("by_segment",f)):
        for r,part in [("all",sub),*((str(r),p) for r,p in sub.groupby("rate"))]:
            groups=["panel","arm","band","segment"]
            means=part.groupby([*groups,"file"],observed=True)[list(stats)].mean().groupby(level=groups,observed=True).mean().reset_index()
            means["gain"]=100*(1-means.candidate_mse/means.reference_mse)
            means["oracle_gain"]=100*(1-means.oracle_mse/means.reference_mse)
            aggregate.append(means.assign(rate=r,scope=mode))
    out=OUT/"summary.csv"
    values=pd.concat(aggregate,ignore_index=True)
    values.to_csv(out,index=False)
    write(OUT/"receipt.json",dict(code=digest(Path(__file__)),raw=digest(table),summary=digest(out),seeds=seeds,
          models={str(s):{k:digest(p/str(s)/"freeze.json") for k,p in (("wide",PREVIOUS_WIDE),
                                   ("stack",PREVIOUS_STACK))} for s in seeds},
          extension_forecast_sha256=issued,source_fit_clock=scale_lock,independent_confirmation_opened=0,
          new_native_denoises=0))
    t=values[values.rate.eq("all")&values.band.eq("whole")&values.segment.eq("first")]
    print(t[["panel","arm","gain","energy","inner","cosine","oracle_gain"]].round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=list(SEEDS))
    p.add_argument("--extension",action="store_true")
    a=p.parse_args()
    main(a.seeds,a.extension)
