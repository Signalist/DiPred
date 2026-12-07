"""Compare frozen motion with matched and strong published forecasts."""
import numpy as np
import pandas as pd
import torch
from types import SimpleNamespace

from acquire_poitiers import sha_file,write
from freeze_states import CALIBRATED,RAW,RECEIPT,ROOT,read
from observed_attention import rows as measure
from run_innovations import read_json
from run_transfer import BASE,HISTORY,HERE as ANCHOR_DIR,cache_paths,validate_issue
from sampling_context.score_context import boot,gain
from score_external import GZIP,METRICS
from spectral_phase_data import load as panels

OUT=ROOT/"score"
MODES=(CALIBRATED,RAW,"motion_parallel","motion_history_query","motion_zero_native",BASE,HISTORY)

def valid(p,raw):
    assert [p0["file"] for p0 in p.rows]==[r["file"] for r in raw["rows"]]
    assert all(tuple(a[k] for k in ("origin","rate","boundary"))==tuple(b[k] for k in ("origin","rate","boundary"))
               for a,b in zip(p.rows,raw["rows"]))
    assert torch.equal(raw["bank"]["x"],p.x.cpu()) and torch.equal(raw["bank"]["native"],p.native.cpu())


def evaluate():
    fields,source=panels()
    log=[]
    for domain,p in fields.items():
        a=read(domain)
        valid(p,a)
        y=p.target.cpu()
        meta=SimpleNamespace(rows=p.rows,target=y,mask=torch.ones_like(y[:,0],dtype=torch.bool))
        common={k:v for k,v in p.refs.items()}
        common.update({key:a["bank"][key] for key in (BASE,HISTORY)})
        for seed,m in a["forecasts"].items():
            prediction=dict(common,**m)
            for i,o in enumerate(measure(meta,prediction,int(seed),600)):
                j=(i//20)%len(y)
                log.append(dict(o,modality=domain,boundary=p.rows[j]["boundary"]))
    return log,source


def previous():
    issued,labels=cache_paths()
    v=validate_issue(issued)
    proof=read_json(ANCHOR_DIR/"target.json")
    assert proof["target_sha256"]==sha_file(labels) and proof["issued_sha256"]==v["issued_sha256"]
    old=torch.load(issued,map_location="cpu",weights_only=False)
    y=torch.load(labels,map_location="cpu",weights_only=False)["y"]
    baseline=pd.read_csv(ANCHOR_DIR/"physical_leads.csv.gz")
    aims=(CALIBRATED,RAW,"motion_parallel","motion_history_query","motion_zero_native")
    rows=[]
    for key,d in old["prediction"].items():
        arm,_,s=key.partition("__")
        if arm not in aims:
            continue
        m=(d-y).double().square().mean((1,3,4)).numpy()
        assert len(m)==52
        for rec,row in zip(old["rows"],m):
            rows.extend(dict({k:rec[k] for k in ("file","rate","boundary","group","origin")},arm=arm,seed=int(s),lead=i,mse=x)
                        for i,x in enumerate(row,1))
    t=pd.DataFrame(rows)
    keys=["file","rate","boundary","arm","seed","lead"]
    z=t.merge(baseline[keys+["mse"]],on=keys,suffixes=("_live","_archived"),validate="one_to_one")
    assert len(z)==len(t)
    delta=(z.mse_live-z.mse_archived).abs().max()
    assert delta<1e-8,delta
    p=t.groupby(["group","file","arm"]).mse.mean().unstack()
    f=pd.DataFrame([dict(reference=ref,**boot(p[[CALIBRATED,ref]],gain)) for ref in aims if ref!=CALIBRATED])
    f.to_csv(OUT/"archived_replay.csv",index=False)
    return dict(native_replays=0,originals=t.file.nunique(),maximum_lead_difference=float(delta),source=v["issued_sha256"],
                target=proof["target_sha256"],source_rows=len(t))


def summary(t):
    ans=[]
    common=t[(t.rate.eq(1)&t.lead.mod(2).eq(0))|(t.rate.eq(2)&t.lead.le(10))].copy()
    common["physical_lead"]=np.where(common.rate.eq(1),common.lead//2,common.lead)
    assert common.groupby(["modality","file","boundary","arm","seed","physical_lead"]).rate.nunique().eq(2).all()
    common.to_csv(OUT/"common_leads.csv.gz",index=False,compression=GZIP)
    for scope,q,metrics in (("whole",t,METRICS),("common_clock",common,("mse",))):
        for (domain,rate),v in pd.concat((q,q.assign(rate=0))).groupby(["modality","rate"]):
            for seed,subset in ((0,v),*((v.groupby("seed")) if scope=="whole" else [])):
                for metric in metrics:
                    p=subset.groupby(["group","file","arm"])[metric].mean().unstack()
                    assert len(p)==16
                    for candidate in (CALIBRATED,RAW):
                        refs=("motion_parallel",BASE,"motion_history_query","motion_zero_native",
                              "native","simple_refit","ordinary_ridge","strong_direct","frozen_base","full","fit_blend","strict_full","empirical","fforma6")
                        for ref in refs:
                            ans.append(dict(domain=domain,rate=rate,scope=scope,seed=seed,metric=metric,arm=candidate,
                                            reference=ref,**boot(p[[candidate,ref]],gain)))
    scores=pd.DataFrame(ans)
    scores.to_csv(OUT/"paired.csv",index=False)
    print(scores.query("metric=='mse' & seed==0 & arm==@CALIBRATED & reference in ['motion_parallel','frozen_base','full','motion_history_query']")[
          ["domain","scope","rate","reference","effect_pct","file_lo","file_hi","candidate_mse","reference_mse"]].to_string(index=False),flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    record=previous()
    log,source=evaluate()
    q=pd.DataFrame(log)
    identity=["modality","file","rate","origin","seed","arm"]
    assert not q.duplicated([*identity,"lead"]).any() and q.groupby(identity).lead.nunique().eq(20).all()
    q=q.assign(first=q.mse.where(q.lead.eq(1)),early5=q.mse.where(q.lead.le(5)),late5=q.mse.where(q.lead.ge(16)))
    q.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    summary(q)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),observational_fields=sha_file(RECEIPT),
          rows=len(q),targets=source,previous_reproduction=record,new_native_denoises=0,
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))

if __name__=="__main__":
    main()
