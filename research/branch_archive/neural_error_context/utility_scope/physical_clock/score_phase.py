"""Score trained local phase directions on physical forecasts and common target times."""
import argparse
import importlib.util
import json

import pandas as pd
import torch

from phase_data import ARMS,arm_spec,load_phase,reports
from phase_inputs import CONTEXT_CONTROLS,readout_input
from analyze_alignment import paired,render
from fit_probe import targets
from kinematics_data import device,digest,physical
from readout_data import VALID,frozen_state
from score_clock import read_baseline,summaries
from score_differential import trace
from score_calibrator import REFS
from score_directions import IDS,PRIOR
from shared_directions import HERE,SCOPES
from train_clock import KnotReadout
_spec=importlib.util.spec_from_file_location("registered_phase_training",HERE/"train_phase.py")
_impl=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
output=_impl.output
SCORED=ARMS+CONTEXT_CONTROLS


def read_heads(folder,arms):
    models={}
    identity={}
    for arm in arms:
        p=folder/f"{arm}.pt"
        record=json.loads(p.with_suffix(".json").read_text())
        assert record["weights"]==digest(p)
        w=torch.load(p,map_location="cpu")
        m=KnotReadout(w["width"]).cuda().eval().requires_grad_(False)
        m.load_state_dict(w["state"])
        models[arm]=m
        identity[arm]=record["weights"]
    return models,identity


def matched_scores(frame,scope,folder):
    x=frame[frame.role.eq("sim_validation")&(
        (frame.rate.eq(1)&frame.lead.mod(2).eq(0))|(frame.rate.eq(2)&frame.lead.le(10)))]
    by=("role","domain","file","rate","arm","group")
    z=x.groupby(list(by)).mse.mean().reset_index()
    rows=[("all",z),*list(z.groupby("domain"))]
    if scope!="all":
        rows += [("held",z[targets(z,scope)])]
    p=[]
    for title,t in rows:
        for arm in SCORED:
            for ref in ("frozen_center","original_proposal","adapt_matrix")+tuple(a for a in SCORED if a!=arm):
                if {arm,ref}<=set(t.arm):
                    m=paired(t,"mse","arm",arm,ref)
                    p.append(dict(cohort=title,arm=arm,reference=ref,**m))
    pd.DataFrame(p).to_csv(folder/"phase_shared_pairs.csv",index=False)


def pictures(folder,scope):
    c=pd.read_csv(folder/"curves.csv")
    c=c[c.domain.isin(("numerical_cylinder","source"))]
    labels=dict(native="Native",frozen_center="Frozen strong state",original_proposal="Constant temporal",
         temporal_match="Temporal knots",center_full="Centred spatial phase",center_displaced="Displaced phase",
         center_history="History-driven phase",center_no_support="No observed error signs")
    for (domain,rate),r in c.groupby(["domain","rate"]):
        data=r[r.arm.isin(labels)].pivot(index="lead",columns="arm",values="mse")
        assert list(data.index)==list(range(1,21))
        render(data,{a:b for a,b in labels.items() if a in data},folder/f"{domain}_rate{rate}")


@torch.inference_mode()
def score(scopes,seeds,arms,plot,output_tag):
    device()
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False
    roots={(s,k):HERE/f"phase_{s}_{k}" for s in scopes for k in seeds}
    all_heads={k:read_heads(p,arms) for k,p in roots.items()}
    output_rows={k:[] for k in roots}
    model=frozen_state()
    for role in VALID:
        cache=load_phase(role,model)
        offset=0
        keys=("full","history","scale")+tuple(f"{b}_{k}" for b in ("temporal","center","displaced") for k in ("gram","target"))
        for rows,h,y,scale,(shapes,active,feature,pure,clock) in reports(role,model):
            n=len(rows)
            test={k:cache[k][offset:offset+n].cuda() for k in keys}
            test["phase"]=cache["phase"].cuda()
            offset+=n
            base,truth=physical(h),physical(y)
            frozen=(y-h).square().mean((1,2,3,4))
            original=torch.zeros_like(base)
            time=clock[None].expand(n,-1,-1,-1,-1)
            for key,(models,_) in all_heads.items():
                _,seed=key
                hdr=[dict(r,seed=seed) for r in rows]
                for arm,net in models.items():
                    route,covars=arm_spec("center_full" if arm in CONTEXT_CONTROLS else arm)
                    f=feature if covars=="full" else pure
                    a=net(readout_input(f,arm),scale,time)
                    u,v=shapes[route]
                    correction=a[...,0,None]*u+a[...,1,None]*v
                    expected,_=output(net,test,range(n),arm)
                    actual=(y-h-correction).square().mean((1,2,3,4))-frozen
                    torch.testing.assert_close(actual,expected,rtol=1e-3,atol=1e-8)
                    d=physical(correction)
                    output_rows[key].extend(trace(hdr,arm,base+d,truth,base,original,d))
                output_rows[key].extend(trace(hdr,"frozen_center",base,truth,base,original,original))
        assert offset==len(cache["meta"])
    old=pd.read_csv(PRIOR,low_memory=False)
    old=old[old.arm.isin(REFS)&old.seed.eq(42)]
    for (scope,seed),rows in output_rows.items():
        raw=pd.DataFrame(rows)
        assert not raw.duplicated(IDS+["seed","arm","lead"]).any()
        folder=roots[scope,seed]
        if output_tag:
            folder=folder/output_tag
            folder.mkdir(exist_ok=True)
        raw.to_csv(folder/"physical_leads.csv.gz",index=False)
        data=pd.concat((raw,old.assign(seed=seed),read_baseline(scope,seed)),ignore_index=True)
        summaries(data,folder,scope,arms,False)
        matched_scores(data,scope,folder)
        if plot:
            pictures(folder,scope)
        (folder/"scores.json").write_text(json.dumps(dict(scorer=digest(HERE/"score_phase.py"),
             weights=all_heads[scope,seed][1],prior=digest(PRIOR),native_calls=0,moment_identity=True,
             physical_rows=len(raw)),indent=2)+"\n")
        print(scope,seed,len(raw),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scopes",nargs="+",choices=SCOPES,default=SCOPES)
    p.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=(42,))
    p.add_argument("--arms",nargs="+",choices=SCORED,default=ARMS)
    p.add_argument("--skip-plots",action="store_true")
    p.add_argument("--output-tag",choices=("support_pairing",))
    a=p.parse_args()
    score(a.scopes,a.seeds,a.arms,not a.skip_plots,a.output_tag)
