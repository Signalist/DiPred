"""Compare source-in-fit and source-held scale estimation at a fixed outer anchor."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from data_band import MatchedWindows
from diagnose_matched_subspace import attribution,directions,gathered,keys,learn_scalar,targets
from episode_model import coarse
from fit_episode import FITS,strategy
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import ROOT as PRIOR,fit,load,predict
from fit_response_reliability import assemble
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from medium_matching import matched_ids
from observation_space import geometry,inputs,motion,reconstruct,sites,source_covariance
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT=Path(__file__).resolve().parent


def divided(meta):
    groups=meta.groupby("group").file.nunique().sort_values(ascending=False,kind="mergesort")
    left,right=[],[]
    counts=[0,0]
    for g,amount in groups.items():
        k=int(counts[0]>counts[1])
        (left,right)[k].append(g)
        counts[k]+=amount
    assert min(len(left),len(right))>=2
    return left,right


def schedule(meta,seed):
    pairs=meta.assign(row=range(len(meta))).pivot(index=["file","boundary"],columns="rate",values="row").dropna()
    assert list(pairs.columns)==[1,2]
    choices={k:v.to_numpy(dtype=int) for k,v in pairs.groupby(level="file",sort=True)}
    files=sorted(choices)
    assert len(files)>=4
    rng=np.random.default_rng(seed)
    return [np.concatenate([choices[k][rng.integers(len(choices[k]))] for k in
                            rng.choice(files,size=4,replace=False)]).tolist() for _ in range(960)]


def rms_records(meta,y,fit,unseen,fold):
    data=(y-fit,y-unseen)
    v=torch.stack([term.square().mean(dim=(1,2,3,4)) for term in (*data,*(motion(q) for q in data))],dim=1)
    return [dict(**m,fold=fold,infit=k[0],crossfit=k[1],dynamic_infit=k[2],dynamic_crossfit=k[3])
            for m,k in zip(meta.to_dict("records"),v.tolist())]


def run():
    torch.backends.cuda.matmul.allow_tf32=False
    bank,archive=MatchedWindows(),HiddenArchive()
    old=PRIOR/"fits"/"measured_42"
    order=FITS/"measured_prefix_42_480"
    diagnostic=ROOT/"diagnostics"/"measured_42"
    existing=pd.read_csv(diagnostic/"source_coefficients.csv")
    out=ROOT/"crossfit"
    out.mkdir(exist_ok=True,parents=True)
    plan=out/"definition.json"
    proof=dict(code={k:sha_file(ROOT/k) for k in ("crossfit_native_coefficients.py","CROSSFIT.md",
                                                "observation_space.py","diagnose_matched_subspace.py")},
               prior=sha_file(old/"receipt.json"),anchor=sha_file(order/"receipt.json"),
               raw_coefficients=sha_file(diagnostic/"receipt.json"),data=bank.provenance,
               archive=sha_file(RECORD/"receipt.json"))
    if not plan.is_file():
        write(plan,proof)
    assert read_json(plan)==proof
    rows,stats,reg,metrics,scalars=[],[],[],[],[]
    fitted={}
    for fold in range(len(FOLDS)):
        a,_,held,match,_,cut,*_=bank.fold(fold)
        ix=matched_ids(match,len(a.data["rows"]))["measured"]
        meta=keys(a,ix)
        base,proxy=strategy("measured",fold,42,cut)
        fixed=load(old/str(fold)/"pair_mse",960)
        x=assemble(a,ix,archive,base,proxy)
        y=a.data["y"][ix]
        full=targets(fixed,x,"pair_mse",x.anchor)
        predictions=torch.empty_like(full)
        for k,groups in enumerate(divided(meta)):
            reserved=meta.group.isin(groups).to_numpy()
            test=list(np.flatnonzero(reserved))
            inner=list(np.flatnonzero(~reserved))
            assert set(meta.iloc[inner].file).isdisjoint(meta.iloc[test].file)
            assert min(len(test),len(inner))>0
            sub=xpart(x,inner)
            tap=xpart(x,test)
            rng=117+fold*17+k
            draws=schedule(meta.iloc[inner].reset_index(drop=True),rng)
            h=out/str(fold)/str(k)
            fit(h,(sub,sub),y[inner],meta.iloc[inner].reset_index(drop=True),draws,[],rng,
                "pair_mse",sha_file(plan),False)
            fitted[f"{fold}/{k}"]=sha_file(h/"receipt.json")
            q=load(h,960)
            predictions[test]=targets(q,tap,"pair_mse",tap.anchor)
            reg.extend(dict(fold=fold,inner=k,group=g,windows=int(meta.group.eq(g).sum())) for g in groups)
        assert predictions.isfinite().all()
        stats.extend(rms_records(meta,y,full,predictions,fold))
        c=inputs(a,ix)[2]
        w=c.new_tensor(1/meta.file.map(meta.file.value_counts()).to_numpy())
        prior=source_covariance([(c,w)])
        q,s,t=(geometry(c,prior,g)[0] for g in ("local","shifted","source"))
        d=directions(a,ix,q,s,t)
        scale1=learn_scalar([(meta,sites(coarse(y-full)).double(),d)])
        scale2=learn_scalar([(meta,sites(coarse(y-predictions)).double(),d)])
        expected=existing[existing.fold.eq(fold)].set_index(["arm","rate"]).alpha.to_dict()
        for key,value in scale1.items():
            assert abs(value-expected[key])<2e-7
        scales=dict(infit=scale1,crossfit=scale2)
        for role,coeff in scales.items():
            scalars.extend(dict(fold=fold,role=role,arm=arm,rate=rate,alpha=value)
                           for (arm,rate),value in coeff.items())
        known=set(tensor_keys(a.data["x"][ix]))
        for p in held:
            assert known.isdisjoint(tensor_keys(p.data["x"]))
            meta=keys(p)
            _,issued=gathered(p,slice(None),archive,base,proxy,fixed)
            records(rows,p,fold,"direct_960",0,42,issued.cpu())
            c=inputs(p,slice(None))[2]
            q,s,t=(geometry(c,prior,g)[0] for g in ("local","shifted","source"))
            field=directions(p,slice(None),q,s,t)
            for role,which in scales.items():
                for arm,direction in field.items():
                    vector=direction.new_tensor([which[(arm,r)] for r in meta.rate])
                    delta=reconstruct(direction*vector[:,None,None,None],issued)
                    attribution(p,meta,fold,42,role+"_"+arm,issued,p.data["y"],delta,rows,metrics)
        print("Nested point residuals and fixed-coefficient transfer",fold,flush=True)
    raw=with_columns(pd.DataFrame(rows))
    key=["scope","file","boundary","rate","arm","checkpoint","seed"]
    assert not raw.duplicated(key+["lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(metrics).to_csv(out/"window_actions.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(stats).to_csv(out/"calibration_risks.csv",index=False)
    pd.DataFrame(reg).to_csv(out/"source_blocks.csv",index=False)
    pd.DataFrame(scalars).to_csv(out/"calibration_scales.csv",index=False)
    save_receipt(out,"receipt.json",definition=sha_file(plan),fits=fitted,updates=len(fitted)*960,
                 new_native_denoises=0,new_confirmation_opened=0)


def xpart(x,ids):
    return type(x)(*(getattr(x,k)[ids] for k in x.__dataclass_fields__))


if __name__=="__main__":
    configure()
    run()
