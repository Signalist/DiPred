"""Verify cached proposals and score the complete physically realized forecasts."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from calibrator import ARMS, Reliability, context_values, strip_context
from fit_probe import retained, targets
from fit_proposal import CENTER, SCOPES, SEEDS, final_proposal, location
from kinematics_data import device, digest, physical
from readout_data import VALID, batches, frozen_state
from score_differential import trace
from score_directions import IDS, PRIOR
from support_data import HERE, token_cache

REFS = ("native","simple_refit","strong_direct","linear","strong_H","strong_state_history",
        "ordinary_ridge","ordinary_logit","fforma6","empirical","adapt_matrix","adapt_amortized")
MAIN = ("aligned_support","misplaced_support","unsigned_support","activity_only")
METRICS = ("mse","mean_field","dynamic","lag1","lag4","first","early5","late5")
DISPLAY = dict(native="Native",frozen_center="Frozen strong state",original_proposal="Uncalibrated direction",
               global_oof="Constant OOF scale",aligned_support="Aligned support",
               misplaced_support="Misplaced support",activity_only="Activity only")


def calibrators(scope,seed,arms,design="blocked",terminal=False):
    root=location("fit",scope,seed,design)
    result={}
    receipts={}
    for name in arms:
        f=root/(f"{name}_terminal.pt" if terminal else f"{name}.pt")
        doc=json.loads(f.with_suffix(".json").read_text())
        assert digest(f)==doc["weights"]
        d=torch.load(f,map_location="cpu")
        network=Reliability(d["width"]).cuda().eval().requires_grad_(False)
        network.load_state_dict(d["weights"])
        result[name]=network
        receipts[name]=doc
    return result,receipts


def pair_summaries(data,folder,scope):
    raw=[]
    groups=[("all_development",data)]+list(data.groupby("domain"))
    if scope!="all":
        groups+=[("held_band",data[targets(data,scope)])]
    for title,part in groups:
        for name in MAIN:
            for ref in tuple(D for D in MAIN if D!=name) + (
                    "frozen_center","original_proposal","global_oof",
                    "native","simple_refit","strong_direct","strong_H","ordinary_logit","empirical","adapt_matrix"):
                if name not in part.arm.unique() or ref not in part.arm.unique():
                    continue
                for m in METRICS:
                    a=paired(part,m,"arm",name,ref)
                    if a:
                        raw.append(dict(cohort=title,arm=name,reference=ref,metric=m,**a))
    pd.DataFrame(raw).to_csv(folder/"paired.csv",index=False)


def summaries(evaluation,folder,scope,pictures):
    key=["role","domain","file","rate","seed","arm"]
    group=evaluation.groupby(key)
    fields=("mse","dynamic","mean_field","lag1","lag4","fluctuation","fluct_corr","energy","dot")
    names=[k for k in fields if k in evaluation]
    files=group[list(names)].mean()
    for name,active in (("first",evaluation.lead.eq(1)),("early5",evaluation.lead.le(5)),("late5",evaluation.lead.ge(16))):
        files[name]=evaluation[active].groupby(key).mse.mean()
    params=evaluation[["role","domain","file","group"]].copy()
    params["group"]=pd.to_numeric(params["group"],errors="raise")
    params=params.drop_duplicates()
    files=files.reset_index().merge(params,on=["role","domain","file"],validate="many_to_one")
    files.to_csv(folder/"files.csv.gz",index=False)
    pair_summaries(files,folder,scope)
    curves=evaluation.groupby(key+["lead"]).mse.mean().groupby(
        level=["role","domain","rate","seed","arm","lead"]).mean().reset_index()
    curves.to_csv(folder/"curves.csv",index=False)
    if pictures:
        pick=("source","numerical_cylinder") if scope=="all" else ("numerical_cylinder",)
        for (domain,rate),data in curves[curves.domain.isin(pick)].groupby(["domain","rate"]):
            use=data[data.arm.isin(DISPLAY)]
            matrix=use.pivot(index="lead",columns="arm",values="mse")
            assert list(matrix.index)==list(range(1,21))
            render(matrix,{k:label for k,label in DISPLAY.items() if k in matrix},folder/f"{scope}_{domain}_rate{rate}")


@torch.inference_mode()
def score(scope,seed,arms,pictures,design="blocked",terminal=False):
    device()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    models,receipts=calibrators(scope,seed,arms,design,terminal)
    proposal_dir=location("proposal",scope,seed,design)
    provenance=json.loads((proposal_dir/"identity.json").read_text())
    coeff_file=proposal_dir/"projection_coefficients.npz"
    assert digest(coeff_file)==provenance["coefficients_sha"]
    cached=torch.from_numpy(np.load(coeff_file)["validation"]).cuda()
    stage1=None
    oof_scale=torch.tensor(next(iter(receipts.values()))["global_scale"],device="cuda")
    pos=0
    traces=[]
    amplitudes=[]
    frozen = frozen_state()
    for role in VALID:
        supporting=token_cache(role)
        offset=0
        for meta,y,scale,p in batches(role,frozen):
            h,u,axes,information=p[CENTER]
            history=physical(h)
            truth=physical(y)
            directions=torch.stack((u,axes["aligned"]),-1)
            n=len(meta)
            assert supporting["meta"][offset:offset+n]==meta
            if stage1 is None:
                stage1,path=final_proposal(proposal_dir,scope,seed,information.shape[-1])
                assert provenance["final_sha"]==digest(path)
            amp=stage1(information,scale[:,0,...,0])
            torch.testing.assert_close(amp,cached[pos:pos+n],rtol=3e-4,atol=2e-7)
            pos+=n
            feature=strip_context(information)
            current_scale=scale[:,0,...,0]
            tokens={k:v[offset:offset+n].cuda() for k,v in supporting.items() if k in ("key","paired","misplaced")}
            offset+=n
            forecast={
                "frozen_center": torch.zeros_like(amp),
                "original_proposal":amp,
                "global_oof":(amp*oof_scale).clamp(-current_scale[...,None],current_scale[...,None]),
            }
            for arm,net in models.items():
                value=context_values(tokens,arm)
                updated,gain,att=net(feature,amp,current_scale,tokens["key"],value)
                forecast[arm]=updated
                for r,a,g,q in zip(meta, updated.abs().mean((1,2)).tolist(),
                                   gain.mean((1,2)).tolist(),att.mean((1,2)).tolist()):
                    amplitudes.append(dict(r,seed=seed,arm=arm,coef_native=a[0],coef_derivative=a[1],
                                           scale_native=g[0],scale_derivative=g[1],
                                           attention=tuple(q)))
            z=torch.zeros_like(history)
            for name,valid in forecast.items():
                correction=(valid[:,None,:,:,None,:]*directions).sum(-1)
                output=history+physical(correction)
                traces.extend(trace([dict(r,seed=seed) for r in meta],name,output,truth,history,z,physical(correction)))
        assert offset==len(supporting["meta"])
    assert pos==len(cached)
    phys=pd.DataFrame(traces)
    assert not phys.duplicated(IDS+["seed","arm","lead"]).any()
    root=location("fit",scope,seed,design)
    if terminal:
        root=root/"terminal"
        root.mkdir(exist_ok=True)
    phys.to_csv(root/"physical_leads.csv.gz",index=False)
    pd.DataFrame(amplitudes).to_csv(root/"gate_values.csv.gz",index=False)
    ref=pd.read_csv(PRIOR,low_memory=False)
    ref=ref[ref.arm.isin(REFS)&ref.seed.eq(42)].assign(seed=seed)
    summaries(pd.concat((phys,ref),ignore_index=True),root,scope,pictures)
    summary=dict(scope=scope,seed=seed,design=design,terminal=terminal,new_native_calls=0,prior=digest(PRIOR),
                 scorer=digest(HERE/"score_calibrator.py"),oof=digest(proposal_dir/"identity.json"),
                 models={name:r["weights"] for name,r in receipts.items()},scored_windows=pos,
                 first_stage_agreement=True)
    (root/"scores.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(scope,seed,pos,len(phys),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scopes",nargs="+",choices=SCOPES,default=SCOPES)
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=(42,))
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--skip-plots",action="store_true")
    p.add_argument("--design",choices=("blocked","interleaved"),default="blocked")
    p.add_argument("--terminal",action="store_true")
    a=p.parse_args()
    for scope in a.scopes:
        for seed in a.seeds:
            score(scope,seed,a.arms,not a.skip_plots,a.design,a.terminal)
