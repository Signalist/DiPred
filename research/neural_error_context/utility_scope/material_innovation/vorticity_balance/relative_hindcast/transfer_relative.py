"""Issue frozen relative-hindcast heads on the registered forcing extension."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import render
from build_issue import HERE,short_forecasts
from episode_data import Support
from fit_cylinder_state import verify_clock
from fit_material import set_device
from hindcast_model import ResidualHead,query,support
from history_basis import native_defaults
from kinematics_data import digest
from motion_controls import SEEDS
from physical_metrics import rows
from run_hindcast import OUT
from run_innovations import KEYS,read_json,write
from sampling_context.score_context import METRICS,boot,gain
from score_innovations import shared_clock
from train_span import OUT as SPAN, ARMS as SPAN_ARMS,SpanHead
from transfer_innovations import PREVIOUS,PRIOR_CACHE,get

FACTORIAL=HERE.parent/"reference_exposure_factorial/transfer"
INPUT=Path(os.environ.get("DIPRED_FACTORIAL_TRANSFER_CACHE","/tmp/dipred-factorial-transfer"))
CACHE=Path(os.environ.get("DIPRED_RELATIVE_TRANSFER_CACHE","/tmp/dipred-relative-transfer"))
DEST=HERE/"transfer"
LOCK=DEST/"freeze.json"
FREE=("signed","observed","direct","convex")


def freeze():
    selections={}
    DEST.mkdir(exist_ok=True)
    for seed in SEEDS:
        s=str(seed)
        old=read_json(OUT/s/"lock.json")
        digests={}
        for name,tree,modes in (("free",OUT,FREE),("span",SPAN,SPAN_ARMS)):
            digests[name]={}
            stem=tree/s
            assert read_json(stem/"receipt.json")["freeze"]==digest(stem/"lock.json")
            for arm in modes:
                location=stem/arm/"step600.pt"
                identity=read_json(stem/arm/"receipt.json")["products"][location.name]
                assert digest(location)==identity
                digests[name][arm]=dict(path=str(location.relative_to(HERE)),sha256=identity)
        selections[s]=dict(coefficients=old["coefficients"],arms=digests)
    record=dict(source_issue=digest(FACTORIAL/"issued.json"),source_freeze=digest(FACTORIAL/"freeze.json"),
                original_target_receipt=digest(PREVIOUS/"target.json"),weights=selections,
                protocol=digest(HERE/"TRANSFER_PROTOCOL.md"),code=digest(Path(__file__)),
                independent_confirmation_opened=0,new_native_denoises=0)
    if LOCK.exists():
        assert read_json(LOCK)==json.loads(json.dumps(record))
    else:
        write(LOCK,record)
    print("Frozen all three seed-matched comparison bundles",flush=True)
    return record


def restore(spec, cls):
    path=HERE/spec["path"]
    assert digest(path)==spec["sha256"]
    head=cls().cuda().eval()
    head.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return head


@torch.inference_mode()
def reissue(m,q,k,a,h,method):
    points=[]
    for j in range(0,len(a),8):
        forecast,_=m(q[j:j+8],k[j:j+8],a[j:j+8],h[j:j+8],method)
        points.append(forecast.cpu())
    return torch.cat(points)


def issue(record):
    old=read_json(FACTORIAL/"issued.json")
    route=digest(FACTORIAL/"freeze.json")[:20]+"-issued.pt"
    target=CACHE/(digest(LOCK)[:20]+"-issued.pt")
    if target.exists() and (DEST/"issued.json").exists():
        assert digest(target)==read_json(DEST/"issued.json")["sha256"]
        return target
    native_issue=get(INPUT/route,old["cache_sha256"])
    t=pd.DataFrame(native_issue["meta"])
    x=native_issue["x"].cuda()
    rates=x.new_tensor(t.rate.to_numpy())
    native_defaults()
    short=Support()
    prior=torch.cat([short_forecasts(p.contiguous(),short) for p in x.split(12)]).cuda()
    tokens,_=support(x,prior,rates)
    prediction={}
    for seed,choice in record["weights"].items():
        bank=native_issue["predictions"][seed]
        refs=bank["references"]
        a=bank["predictions"]["full_target_full_features"]["history"].cuda()
        h=bank["predictions"]["strict_history"]["history"].cuda()
        q=query(x,a,h,refs["native"].cuda(),rates)
        c=a.new_tensor([choice["coefficients"][str(int(i))] for i in rates.cpu().numpy()])[:,None,:,None,None]
        blend=a+c*(h-a)
        issued=dict(refs,strong_native=a.cpu(),strict_history=h.cpu(),fit_blend=blend.cpu(),
                    equal_blend=(.5*a+.5*h).cpu())
        for arm,spec in choice["arms"]["free"].items():
            key="signed" if arm=="convex" else "observed" if arm=="direct" else arm
            issued["free_"+arm]=reissue(restore(spec,ResidualHead),q,tokens[key],a,h,arm)
        for arm,spec in choice["arms"]["span"].items():
            key="observed" if arm=="direct" else arm
            issued["span_"+arm]=reissue(restore(spec,SpanHead),q,tokens[key],blend,h-a,arm)
        prediction[seed]=issued
        print("Seed",seed,"issued",len(x),"observed-only forecast sets",flush=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    temporary=target.with_suffix(".part")
    torch.save(dict(x=native_issue["x"],meta=native_issue["meta"],prediction=prediction),temporary)
    temporary.replace(target)
    write(DEST/"issued.json",dict(freeze=digest(LOCK),sha256=digest(target),windows=len(t),
          new_native_denoises=0,independent_confirmation_opened=0))
    return target


def comparison(frame):
    ans=[]
    scales=(("whole",frame),("common_clock",shared_clock(frame)))
    for scope,rows_ in scales:
        choices=[("all",rows_),*((str(k),v) for k,v in rows_.groupby("rate"))]
        for rate,wide in choices:
            for seed in (0,*SEEDS):
                panel=wide if seed==0 else wide.loc[wide.seed.eq(seed)]
                for m in METRICS if scope=="whole" else ("mse",):
                    t=panel.groupby(["group","file","arm"])[m].mean().unstack("arm")
                    for a in ("span_observed","span_signed","span_direct","free_signed","free_observed","fit_blend","free_convex"):
                        for b in ("strong_native","strict_history","fit_blend","free_convex","span_observed","span_direct","span_mispaired","span_absolute"):
                            if a==b:
                                continue
                            pair=t[[a,b]].dropna()
                            result=boot(pair,gain)
                            if result:
                                ans.append(dict(scope=scope,rate=rate,seed=seed,metric=m,arm=a,reference=b,
                                                improved_files=int(pair[a].lt(pair[b]).sum()),**result))
    return pd.DataFrame(ans)


def score(path):
    receipt=read_json(DEST/"issued.json")
    assert receipt["freeze"]==digest(LOCK)
    f=get(path,receipt["sha256"])
    record=read_json(PREVIOUS/"target.json")
    actual=get(PRIOR_CACHE/record["target_path"],record["target_sha256"])
    y=actual["y"]
    index=pd.DataFrame(f["meta"])
    verify_clock(index,dict(x=f["x"],y=y))
    for name in ("file","rate","origin","boundary","member"):
        assert index[name].tolist()==[r[name] for r in actual["rows"]]
    data=[]
    meta=index[list(KEYS)].to_dict("records")
    for seed,draw in f["prediction"].items():
        a,h=draw["strong_native"],draw["strict_history"]
        step=h-a
        coefficients=((y-a)*step).mean((1,3,4),keepdim=True)/step.square().mean((1,3,4),keepdim=True).clamp_min(1e-12)
        diagnostics=dict(draw,oracle_blend=a+coefficients.clamp(0,1)*step)
        for arm,p in diagnostics.items():
            data.extend(dict(row,seed=int(seed)) for row in rows(meta,arm,p,y,a))
    table = pd.DataFrame(data)
    raw=DEST/"physical_leads.csv.gz"
    table.to_csv(raw,index=False,compression={"method":"gzip","mtime":0})
    assert table.groupby([*KEYS,"arm","seed"]).lead.nunique().eq(20).all()
    z=table.assign(first=table.mse.where(table.lead.eq(1)),early5=table.mse.where(table.lead.le(5)),
                   late5=table.mse.where(table.lead.ge(16)))
    comparison(z).to_csv(DEST/"paired.csv",index=False)
    by_file=z.groupby(["rate","file","arm","lead"]).mse.mean()
    cur=by_file.groupby(level=["rate","arm","lead"]).mean().reset_index()
    cur.to_csv(DEST/"curves.csv",index=False)
    labels=dict(native="Native",simple_refit="SimpleRes",strong_native="Strong frozen Native",
                strict_history="Strong strict history",fit_blend="Frozen fit blend",free_convex="Learned convex",
                free_signed="Free signed",span_observed="Orthogonal raw context",span_signed="Orthogonal signed",
                span_direct="Orthogonal direct",span_mispaired="Orthogonal mismatched")
    for rate,p in cur.groupby("rate"):
        u=p.pivot(index="lead",columns="arm",values="mse")
        render(u,labels,DEST/f"rate{rate}")
    outputs=(raw.name,"paired.csv","curves.csv",*(q.name for q in sorted(DEST.glob("*.png"))))
    write(DEST/"receipt.json",dict(code=digest(Path(__file__)),frozen=digest(LOCK),issued=digest(DEST/"issued.json"),
          target=digest(PREVIOUS/"target.json"),products={k:digest(DEST/k) for k in outputs},
          physical_leads=len(table),files=int(index.file.nunique()),windows=len(index),
          new_native_denoises=0,independent_confirmation_opened=0))
    print("Scored",len(table),"real lead records on the fixed forcing extension",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze-only",action="store_true")
    config=p.parse_args()
    set_device()
    torch.set_num_threads(4)
    bound=freeze()
    if not config.freeze_only:
        score(issue(bound))
