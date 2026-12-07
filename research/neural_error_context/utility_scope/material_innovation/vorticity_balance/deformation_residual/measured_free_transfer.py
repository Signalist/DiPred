"""Replay frozen free corrections on already opened controlled-cylinder observations."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image
import torch

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from audit_deformation import anomaly
from deformation_data import ROOT
from fit_calibrated_free import OUT as REPLICATE,SEEDS
from fit_coverage import STEPS,records
from issue_calibrated_free import Issue
from run_innovations import read_json
from score_coverage import compare
from score_external import GZIP,METRICS
from train_prefix import configure

ARCHIVE=ROOT.parent/"independent_cylinder"
CACHE=Path("/tmp/dipred-independent-cylinder-v1")
OUT=ROOT/"measured_transfer"
PACK=Path("/tmp/dipred-source-coverage-state-v1/measured_free_transfer.pt")
CONTROL=("motion_point","native","simple_refit","strong_direct","ordinary_logit","ordinary_ridge","empirical","strong_state_history",
         "released_full_band","history_point","strict_free","history_free","magnitude")


def paths():
    r=read_json(ARCHIVE/"modality_issue.json")
    s=read_json(ARCHIVE/"modality_target.json")
    registration=ARCHIVE/"modality_registration.json"
    assert r["register"]==sha_file(registration)
    prefix=r["register"][:20]
    x= CACHE/f"modality-{prefix}-issued.pt"
    y= CACHE/f"modality-{prefix}-target.pt"
    assert sha_file(x)==r["tensor"]
    return x,y,r,s


def issue():
    OUT.mkdir(exist_ok=True)
    x_path,_,clock,_=paths()
    source=torch.load(x_path,map_location="cpu",weights_only=False)
    filtered=source["shared"]
    rows=source["rows"]
    assert len(rows)==clock["windows"]==64 and len({r["file"] for r in rows})==clock["files"]==16
    freeze=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"MEASURED_TRANSFER.md"),observed=clock["tensor"],
                fit=sha_file(REPLICATE/"receipt.json"),new_forcing_release=sha_file(ROOT/"free_online.json"),seeds=list(SEEDS))
    receipt=OUT/"issue.json"
    if receipt.exists() and PACK.exists():
        t=read_json(receipt)
        assert freeze==t["definition"] and sha_file(PACK)==t["tensor"]
        return
    guide=Issue("free_field",42)
    heads={}
    for arm in ("free_field","history_free","strict_free","magnitude"):
        for seed in SEEDS:
            if arm!="magnitude":
                from fit_calibrated_deformation import Head,OUT as FIRST
                folder=FIRST/arm if seed==42 and arm=="free_field" else REPLICATE/str(seed)/arm
                ident=FIRST if seed==42 and arm=="free_field" else REPLICATE
                k=str(folder.relative_to(ident))
            else:
                folder=REPLICATE/str(seed)/arm
                ident=REPLICATE
                k=str(folder.relative_to(ident))
            note=read_json(folder/"receipt.json")
            assert read_json(ident/"receipt.json")["fits"][k]==sha_file(folder/"receipt.json")
            weight=folder/f"step{STEPS[-1]}.pt"
            assert sha_file(weight)==note["products"][weight.name]
            m=Head().cuda().eval().requires_grad_(False)
            m.load_state_dict(torch.load(weight,map_location="cuda",weights_only=True))
            heads[(arm,seed)]=m
    original_spatial_predict=guide.motion.spatial.predict
    anchor={}
    def capture(*a,**kw):
        outcome=original_spatial_predict(*a,**kw)
        anchor["middle"]=outcome
        return outcome
    guide.motion.spatial.predict=capture
    lenses={f"{a}/{s}":[] for a,s in heads}
    refs={a:[] for a in ("motion_point","history_point","native")}
    group=[]
    diffs=[]
    for rate in (1,2):
        ids=[i for i,r in enumerate(rows) if r["rate"]==rate]
        for j in range(0,len(ids),4):
            pick=ids[j:j+4]
            x=source["x"][pick].cuda().contiguous()
            with torch.enable_grad():
                p=guide.motion(x,rate).detach()
            b=guide.b
            mid=anchor["middle"].detach()
            observed_b=filtered["native"][pick].cuda()
            difference=(b-observed_b).square().mean((1,2,3,4)).sqrt()
            assert difference.lt(2e-4).all()
            diffs.extend(difference.tolist())
            assert guide.motion.steps==[99,66,33,0]
            with torch.no_grad():
                h=guide.h(x,x,x,benchmarks=False)[0]["center"]
                time=torch.full((len(x),),rate,device="cuda",dtype=torch.long)
                for (mode,s),m in heads.items():
                    center=h if mode=="strict_free" else p
                    query=h if mode in ("history_free","strict_free") else b
                    d,offset=m(x,center,query,h,time,"free_field")
                    if mode=="magnitude":
                        d=anomaly((p-mid)*offset.mean(1,keepdim=True).tanh())
                    lenses[f"{mode}/{s}"].append((center+d).cpu())
            refs["motion_point"].append(p.cpu())
            refs["history_point"].append(h.cpu())
            refs["native"].append(b.cpu())
            group.extend(pick)
        print("issued",rate,len(ids),"observed windows",flush=True)
    order=np.argsort(group)
    forecast={k:torch.cat(v)[order] for k,v in lenses.items()}
    references={k:torch.cat(v)[order] for k,v in refs.items()}
    references.update({k:filtered[k] for k in ("simple_refit","strong_direct","ordinary_logit","ordinary_ridge","empirical","strong_state_history")})
    for s in SEEDS:
        forecast[f"released_full_band/{s}"]=source["pred"][str(s)]["full"]
    tmp=PACK.with_suffix(".part")
    torch.save(dict(pred=forecast,refs=references,rows=rows),tmp)
    tmp.replace(PACK)
    write(receipt,dict(definition=freeze,tensor=sha_file(PACK),files=16,windows=64,new_native_denoises=4*len(group),
                       max_native_rms_m_s=max(diffs),target_reads=0))


def score():
    _,label,_,lock=paths()
    issue=read_json(OUT/"issue.json")
    assert issue["tensor"]==sha_file(PACK) and lock["tensor"]==sha_file(label)
    data=torch.load(PACK,map_location="cpu",weights_only=False)
    y=torch.load(label,map_location="cpu",weights_only=True)["y"]
    rows=[dict(r,case=str(r["group"]),actual_dt_s=r["dt"],source_equivalent_dt_s=r["dt"]) for r in data["rows"]]
    table=pd.DataFrame(rows)
    for (_,edge),q in table.groupby(["file","boundary"]):
        i,j=q.sort_values("rate").index
        assert torch.equal(y[i,:,1::2],y[j,:,:10])
    metadata=SimpleNamespace(rows=rows,target=y,mask=torch.ones_like(y[:,0],dtype=torch.bool))
    rows=[]
    for k,p in data["pred"].items():
        arm,s=k.split("/")
        rows.extend(records(metadata,p,"measured",arm,640,int(s)))
    for k,p in data["refs"].items():
        rows.extend(records(metadata,p,"reference",k,640,0))
    q=pd.DataFrame(rows).rename(columns={"arm":"label"})
    q=q.assign(first=q.mse.where(q.lead.eq(1)),early5=q.mse.where(q.lead.le(5)),late5=q.mse.where(q.lead.ge(16)))
    q.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    key=["domain","file","rate","boundary","origin","member","label","lead"]
    assert not q.duplicated([*key,"seed"]).any()
    avg=q.groupby(key,as_index=False)[list(METRICS)].mean()
    comparisons=[]
    for view,t,metrics in (("full",avg,METRICS),("common",avg[((avg.rate.eq(1)&avg.lead.mod(2).eq(0))|(avg.rate.eq(2)&avg.lead.le(10)))],("mse",))):
        for m in metrics:
            z=t.assign(clock=t.rate)
            for ref in CONTROL:
                comparisons.extend(dict(view=view,metric=m,arm="free_field",reference=ref,**r)
                    for r in compare(z,m,"free_field",ref) if r["domain"]!="macro")
    s=pd.DataFrame(comparisons)
    s.to_csv(OUT/"paired.csv",index=False)
    labels={"native":"Native DiPred","simple_refit":"SimpleRes","ordinary_ridge":"Ordinary ridge",
            "motion_point":"Calibrated motion","free_field":"Frozen numerical free correction","strict_free":"Strict history correction"}
    for rate,g in avg[avg.label.isin(labels)].groupby("rate"):
        chart=g.groupby(["file","label","lead"]).mse.mean().groupby(level=[1,2]).mean().unstack("label")
        assert chart.index.tolist()==list(range(1,21))
        render(chart,labels,OUT/f"rate{rate}")
    assert len(list(OUT.glob("*.png")))==4 and all(Image.open(p).size==(1500,600) for p in OUT.glob("*.png"))
    write(OUT/"receipt.json",dict(code=sha_file(__file__),issue=sha_file(OUT/"issue.json"),targets=lock["tensor"],
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.is_file() and p.name!="receipt.json"}))
    print(s.query("metric=='mse' & rate==0")[["view","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("issue","score"))
    a=p.parse_args()
    configure()
    (issue if a.stage=="issue" else score)()
