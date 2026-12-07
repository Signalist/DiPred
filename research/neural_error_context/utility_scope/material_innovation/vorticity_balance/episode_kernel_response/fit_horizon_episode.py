"""Compare observed horizons at fixed labels, sample order, and forecast model width."""
import argparse
from dataclasses import replace

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from data_band import MatchedWindows
from episode_model import stack
from fit_episode import assemble,fit,infer,load,observed_validation,strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_support_clocks import OUT as CLOCKS,ROOT,encode,load as prefix_net
from hidden_cache import HiddenArchive
from medium_matching import matched_ids,ordered_draws
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"horizon_fit"
ARMS={"rolling_ridge":("rolling","ridge_signed"),"rolling_moment":("rolling","direct_moment"),
      "long_ridge":("fixed_early","ridge_signed"),"long_moment":("fixed_early","direct_moment"),
      "long_energy_matched":("matched","ridge_signed")}
STEPS=(240,480)


@torch.no_grad()
def features(p,ids,history,anchor,aux,paired):
    baseline=assemble(p,ids,history,anchor,aux,None)
    x=p.data["x"][ids]
    rates=x.new_tensor(p.data["rows"].rate.to_numpy())[ids]
    a,b=[encode(net,x,rates,mode) for mode,net in paired.items()]
    # Preserve the long-episode direction and match the pointwise error norm to rolling.
    target=a[1].norm(dim=1,keepdim=True)
    have=b[1].norm(dim=1,keepdim=True)
    fallback=torch.stack((-a[1][:,1],a[1][:,0]),dim=1)
    adjusted=torch.where(have>1e-10,b[1]*(target/have.clamp_min(1e-10)),fallback)
    torch.testing.assert_close(adjusted.norm(dim=1),target[:,0],rtol=2e-6,atol=3e-7)
    return dict(rolling=replace(baseline,history_features=a[0],outcomes=a[1]),
                fixed_early=replace(baseline,history_features=b[0],outcomes=b[1]),
                matched=replace(baseline,history_features=b[0],outcomes=adjusted))


def run(role):
    torch.backends.cuda.matmul.allow_tf32=False
    source,archive=MatchedWindows(),HiddenArchive()
    out=OUT/f"{role}_42"
    out.mkdir(exist_ok=True,parents=True)
    note=out/"definition.json"
    spec=dict(code=sha_file(__file__),fit_source=source.provenance,
              support_regimes=sha_file(CLOCKS/"receipt.json"),
              steps=list(STEPS),seed=42,role=role,arms={k:list(v) for k,v in ARMS.items()},
              targets_same_timestamps=True,trimmed_context="fixed early shares all six labels with rolling support")
    if not note.exists():
        write(note,spec)
    assert read_json(note)==spec
    raw,utility,short,proof=[],[],[],{}
    for f,_ in enumerate(FOLDS):
        a,b,targets,matching,_,cutoff,*_=source.fold(f)
        n=len(a.data["rows"])
        chosen=matched_ids(matching,n)
        m=chosen["measured"]
        k=[i-n for i in chosen["numerical"]]
        fit_p=((a,m),(b,k)) if role=="mixed" else ((a,m),)
        direct,default=strategy(role,f,42,cutoff)
        directory=CLOCKS/str(f)
        assert sha_file(directory/"receipt.json")==read_json(CLOCKS/"receipt.json")["folds"][str(f)]
        candidates=read_json(directory/"receipt.json")["arms"]
        prefix={}
        # The first basis is rolling and the second is a fixed early cutoff.
        for mode in ("rolling","fixed_early"):
            path=directory/mode
            assert sha_file(path/"receipt.json")==candidates[mode]
            prefix[mode]=prefix_net(path)
        source_values=[features(p,r,archive,direct,default,prefix) for p,r in fit_p]
        inputs={k:(stack(*(d[k] for d in source_values)) if len(source_values)==2 else source_values[0][k])
                for k in source_values[0]}
        y=torch.cat([p.data["y"][i] for p,i in fit_p])
        lookup={v:i for i,v in enumerate(chosen[role])}
        drawn=[[lookup[j] for j in row] for row in ordered_draws(matching,n,480,42+f)[role]]
        held=[(target,features(target,slice(None),archive,direct,default,prefix)) for target in targets]
        for p,pack in held:
            records(raw,p,f,"horizon_anchor",0,42,pack["rolling"].anchor.cpu())
        for arm,(regime,variant) in ARMS.items():
            loc=out/f"{f}/{arm}"
            loc.mkdir(exist_ok=True,parents=True)
            eval_batch=[(p,z[regime]) for p,z in held]
            fit(loc,inputs[regime],y,drawn,eval_batch,variant,42,sha_file(note),False)
            proof[f"{f}/{arm}"]=sha_file(loc/"receipt.json")
            for step in STEPS:
                model=load(loc,step)
                for p,all_values in held:
                    u=all_values[regime]
                    d=infer(model,u,variant).cpu()
                    z=u.anchor.cpu()+d
                    records(raw,p,f,arm,step,42,z)
                    signed_rows(utility,p,arm,"schedule",f,42,step,z,d)
                    if step==480 and regime!="matched":
                        metadata=p.data["rows"][["file","group","rate","boundary"]].to_dict("records")
                        # score last two observed outcomes, independently of which forecast lead produced them
                        assessed=observed_validation(model,u,metadata,p.scope,f,42,arm)
                        for row in assessed:
                            ending=row["lead"]
                            row.update(common_obs_index=8+ending,actual_cutoff=8 if regime=="rolling" else 4,
                                       physical_proxy_seconds=.04*(ending+(0 if regime=="rolling" else 4)))
                        short.extend(assessed)
            print("same past labels different forecast horizons",role,f,arm,flush=True)
    z=with_columns(pd.DataFrame(raw))
    keys=["scope","file","boundary","rate","seed","arm","checkpoint"]
    assert not z.duplicated(keys+["lead"]).any() and z.groupby(keys).lead.nunique().eq(20).all()
    z.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(short).to_csv(out/"observed_leaveout.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(note),fits=proof,updates=len(proof)*480,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role",choices=("mixed","measured"),default="mixed")
    args=p.parse_args()
    configure()
    run(args.role)
