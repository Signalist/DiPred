"""Refit lawful Native query components without constraining correction directions."""
import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from data_band import MatchedWindows
from fit_episode import FITS, strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import ROOT as EARLIER,fit,load,predict
from fit_response_reliability import assemble
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from medium_matching import matched_ids
from observation_space import geometry,grid,inputs,power,project,sites,source_covariance
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
MODES=("outside","inside_matched","shifted_outside","full_matched","mean_only","history_only")
DYNAMIC=MODES[:4]
STEPS=(240,480,960)


def variants(issuance,prev,alt):
    # Stored input is asinh((forecast - fixed center)/UNIT), so recover the
    # normalized physical components before splitting them.
    native,history=issuance.explicit.sinh().split(2,dim=1)
    delta=sites(native-history).double()
    dc=delta.mean(dim=2,keepdim=True)
    z=delta-dc
    past=project(z,prev)
    outside=z-past
    wrong=z-project(z,alt)
    fields=dict(outside=outside,inside_matched=past,shifted_outside=wrong,full_matched=z)
    target=power(outside).sqrt()
    energy={k:power(v).sqrt() for k,v in fields.items()}
    valid=torch.stack([u>1e-8 for u in energy.values()]).all(dim=0)
    target=target*valid
    values={k:v*(target/energy[k].clamp_min(1e-9))[...,None,None] for k,v in fields.items()}
    for v in values.values():
        torch.testing.assert_close(power(v),target.square(),atol=1e-11,rtol=2e-8)
        assert v.mean(dim=2).abs().max()<1e-8
    for mode in DYNAMIC:
        a=grid(dc+values[mode]).to(history)
        explicit=torch.cat(((history+a).asinh(),history.asinh()),dim=1)
        yield mode,replace(issuance,explicit=explicit)
    fate=grid(dc.expand_as(delta)).to(history)
    for mode,value in (("mean_only",history+fate),("history_only",history)):
        yield mode,replace(issuance,explicit=torch.cat((value.asinh(),history.asinh()),dim=1))


def source_panel(p,indices,archive,anchor,proxy,moment):
    z=assemble(p,indices,archive,anchor,proxy)
    c=inputs(p,indices)[2]
    a=geometry(c,moment)[0]
    b=geometry(c,moment,"shifted")[0]
    result=dict(variants(z,a,b))
    return result


def run(role,seed,smoke):
    bank,archive=MatchedWindows(),HiddenArchive()
    out=ROOT/"input"/f"{role}_{seed}"
    prior=FITS/f"{role}_prefix_{seed}_480"
    identity=dict(code={k:sha_file(ROOT/k) for k in ("fit_subspace_input.py","INPUT_CONTROLS.md","observation_space.py")},
                  source=bank.provenance,archive=sha_file(RECORD/"receipt.json"),
                  point_trainer=sha_file(EARLIER/"fit_pair_state.py"),
                  full_input_training=sha_file(EARLIER/"fits"/f"{role}_{seed}"/"receipt.json"),
                  layout=sha_file(prior/"receipt.json"),seed=seed,role=role,arms=list(MODES))
    note=out/"definition.json"
    if not smoke:
        out.mkdir(exist_ok=True,parents=True)
        if not note.is_file():
            write(note,identity)
        assert read_json(note)==identity
    rows,scores,fits=[],[],{}
    for f in range(len(FOLDS)):
        a,b,targets,match,_,cut,*_=bank.fold(f)
        n=len(a.data["rows"])
        pair=matched_ids(match,n)
        groups=[(a,pair["measured"])]
        if role=="mixed":
            groups.append((b,[j-n for j in pair["numerical"]]))
        anchor,proxy=strategy(role,f,seed,cut)
        plans=[]
        for p,ix in groups:
            c=inputs(p,ix)[2]
            m=p.data["rows"].iloc[ix].file
            plans.append((c,c.new_tensor(1/m.map(m.value_counts()).to_numpy())))
        moment=source_covariance(plans)
        mp=ROOT/"history_spaces"/role/"source"
        if not smoke:
            mp.mkdir(exist_ok=True,parents=True)
            loc=mp/f"fold{f}.pt"
            if loc.is_file():
                old=torch.load(loc,map_location="cpu",weights_only=True)
                torch.testing.assert_close(old,moment.cpu(),atol=1e-10,rtol=1e-8)
            else:
                torch.save(moment.cpu(),loc)
        raw=[source_panel(p,ix,archive,anchor,proxy,moment) for p,ix in groups]
        y=torch.cat([p.data["y"][ix] for p,ix in groups])
        meta=pd.concat([p.data["rows"].iloc[ix] for p,ix in groups],ignore_index=True)
        order=read_json(prior/str(f)/"direct_moment"/"order.json")
        assert len(order)==480
        order=order+order
        if smoke:
            for arm in MODES:
                v=raw[0][arm]
                if len(raw)>1:
                    v=type(v).merge(v,raw[1][arm])
                fit(out,(v,v),y,meta,order[:10],[],seed,"pair_mse",None,True)
            print("Matched input norms, zero update at initialization, and live full-field training.",flush=True)
            return
        held=[]
        seen={k for p,ix in groups for k in tensor_keys(p.data["x"][ix])}
        for panel in targets:
            assert seen.isdisjoint(tensor_keys(panel.data["x"]))
            z=source_panel(panel,slice(None),archive,anchor,proxy,moment)
            records(rows,panel,f,"input_anchor",0,seed,z["outside"].anchor.cpu())
            held.append((panel,z))
        for arm in MODES:
            x=raw[0][arm]
            if len(raw)>1:
                x=type(x).merge(x,raw[1][arm])
            pick=[(p,(z[arm],z[arm])) for p,z in held]
            dest=out/str(f)/arm
            fit(dest,(x,x),y,meta,order,pick,seed,"pair_mse",sha_file(note),False)
            fits[f"{f}/{arm}"]=sha_file(dest/"receipt.json")
            for step in STEPS:
                net=load(dest,step)
                for p,(d,copy) in pick:
                    dx,_=predict(net,(d,copy),"pair_mse")
                    value=d.anchor.cpu()+dx
                    records(rows,p,f,arm,step,seed,value)
                    signed_rows(scores,p,arm,role,f,seed,step,value,dx)
            print("Matched dynamic Native input components",role,seed,f,arm,flush=True)
    raw=with_columns(pd.DataFrame(rows))
    key=["scope","file","boundary","rate","arm","checkpoint","seed"]
    assert not raw.duplicated(key+["lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(scores).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(note),fits=fits,updates=len(fits)*960,
                 history_spaces={p.name:sha_file(p) for p in sorted(mp.glob("*.pt"))},
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=("measured","mixed"),default="measured")
    cli.add_argument("--seed",choices=(42,7,109),type=int,default=42)
    cli.add_argument("--smoke",action="store_true")
    a=cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run(a.role,a.seed,a.smoke)
