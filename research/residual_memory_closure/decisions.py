"""Apply the registered deployment gates and publish the experiment/resource index."""
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .common import OUT,ROOT,HERE,PRIOR,SRC,SEEDS,events,append,read,sha,write
from .lock import verify,REF,GUARD


def main():
    lock=verify();paired=pd.read_csv(OUT/"tables/paired.csv");primary=[];decisions=[]
    for task,method in lock["selected"].items():
        ctl=lock["controls"][task]
        history="previous-"+{"short":"F-FIR","unobserved":"J-G","lttta":"V-NULL"}[task]
        g=paired[(paired.task==task)&(paired.method==method)&paired.metric.isin(["mse","dynamic"])]
        for ref in [REF[task],ctl,"raw","simple",history,"age-learned"]:
            primary.append(g[g.reference==ref])
        rows=g[g.reference==REF[task]].set_index(["role","metric"])
        foil=rows.loc["test"];cyl=rows.loc["cylinder"]
        fail=[]
        if not lock["calibration"][task][method]["eligible"]:fail.append("source full MSE guard")
        if foil.loc["dynamic","lo"]<=0:fail.append("foil dynamic lower bound")
        if foil.loc["mse","gain"] < -GUARD[task]:fail.append("foil full MSE guard")
        if min(cyl.loc["mse","gain"],cyl.loc["dynamic","gain"]) < -5:fail.append("cylinder 5% guard")
        decisions.append(dict(task=task,method=method,scope="registered deployment",decision="KEEP_RESEARCH" if fail else "KEEP_DEPLOY",
                              evidence=", ".join(fail) if fail else "all pre-registered gates passed",
                              deployed=REF[task] if fail else method))
    primary=pd.concat(primary).drop_duplicates()
    primary.to_csv(OUT/"primary.csv",index=False)
    pd.DataFrame(decisions).to_csv(OUT/"deployment.csv",index=False)
    from .mechanisms import build
    build()
    # Every fit is retained for reproducibility, independently of promotion.
    for path in sorted((OUT/"models").glob("*.pt")):
        family,s,width=path.stem.rsplit("-",2)
        admitted={i for labels in lock["allowed"].values() for i in labels}
        decision="KEEP_RESEARCH" if path.stem in admitted or family.endswith(("-DAMP","-OPEN","-NOREVEAL","-FIXED","-TEACHER")) else "DROP"
        decisions.append(dict(task=family.split("-")[0],method=path.stem,scope="individual fit",decision=decision,
                        evidence="matched mechanism or locked comparison" if decision=="KEEP_RESEARCH" else "not selected for historical confirmation"))
    decisions.extend([dict(task="manufactured",method="K-wave",scope="implementation",decision="KEEP_RESEARCH",evidence="measured held-phase three-window test"),
                      dict(task="oracle",method="lead-5 component refresh",scope="source-only privileged diagnostic",decision="KEEP_RESEARCH",evidence="20-frame autonomous continuation after intervention")])
    history=events()
    for row in history:
        if row.get("decision") in ("FAILED","INVALID"):
            decisions.append(dict(task="execution",method=row["id"],scope="attempt",decision=row["decision"],evidence=row.get("reason",row.get("error",""))))
    for row in decisions:
        if row["scope"]=="registered deployment" and not any(i.get("id")=="DEC-"+row["task"] for i in history):
            append(dict(event="decision",id="DEC-"+row["task"],parent="lock",**row))
    pd.DataFrame(decisions).to_csv(OUT/"decisions.csv",index=False)
    history=events();rows=[]
    for start in [i for i in history if i["event"]=="start"]:
        end=next((i for i in history if i["id"]==start["id"] and i["event"]=="end"),{})
        validation=next((i for i in history if i["id"]==start["id"] and i["event"]=="validation"),{})
        rows.append(dict(id=start["id"],parent=start["parent"],category=start["category"],code_sha=start["sha"],source=start["source"],
                         registration=start["sha"]+":research/residual_memory_closure/program.md",gpu=start["gpu"],torch=start["torch"],command=start["command"],config=json.dumps(start["config"],sort_keys=True),
                         started=start["utc"],ended=end.get("utc"),seconds=end.get("seconds",0),calls=end.get("calls",0),
                         artifact=validation.get("artifact",end.get("result","")),weight_or_result_sha=end.get("sha256",""),
                         status=validation.get("decision",end.get("decision","completed" if end else "incomplete"))))
    exp=pd.DataFrame(rows);exp.to_csv(OUT/"experiments.csv",index=False)
    weight_rows=[]
    start_by_id={r["id"]:r for r in history if r["event"]=="start"}
    for path in sorted(list((OUT/"models").glob("*.pt"))+list((OUT/"phase").glob("*.pt"))):
        ck=torch.load(path,map_location="cpu");cfg=ck["config"];digest=sha(path)
        matching=[r for r in history if r["event"]=="end" and
                  (r.get("sha256")==digest or r.get("checkpoint")==digest or
                   isinstance(r.get("sha256"),list) and digest in r["sha256"])]
        prior=start_by_id[matching[-1]["id"]] if matching else {}
        weight_rows.append(dict(file=str(path.relative_to(OUT)),sha256=digest,training_id=prior.get("id","see pilot selection receipt"),
            code_sha=prior.get("sha",""),head_seed=cfg["seed"],simple_seed=cfg["simple"],
            source=sha(SRC),basis=cfg.get("task","S-NT phase diagnostic"),config=json.dumps(cfg,sort_keys=True)))
    pd.DataFrame(weight_rows).to_csv(OUT/"weights.csv",index=False)
    cost=exp.groupby("category")[["calls","seconds"]].sum().to_dict("index")
    for row in history:
        if row["event"]=="account":
            cat=row.get("category","numerical-profile")
            cost.setdefault(cat,dict(calls=0,seconds=0.))["calls"]+=row.get("calls",0)
    totals=dict(seconds=sum(r.get("seconds",0) for r in history),batch_calls=sum(r.get("calls",0) for r in history))
    interrupted=sum(r.get("error")=="KeyboardInterrupt()" for r in history)
    totals["conservative_upper_batch_calls"]=totals["batch_calls"]+9*interrupted
    totals["interrupted_partial_batches_upper_bound"]=9*interrupted
    totals["first_to_last_gpu_event_seconds"]=(datetime.fromisoformat(exp.ended.dropna().max())-datetime.fromisoformat(exp.started.min())).total_seconds()
    write(OUT/"resources.json",dict(ceiling=dict(gpu_seconds=6000,batch_calls=52000,new_bytes=7*2**30),total=totals,
        categories=cost,explicit_capture_warmup_calls=sum(i.get("calls",0) for i in history if i["id"]=="capture-warmup"),
        new_results_bytes=sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()),external_api_cost=0,
        scope="Single active GPU worker. Job wall times include synchronized work and any in-job I/O. Process startup and out-of-job dataset loads are excluded. Calls count batched native 20-frame predictions; four frozen denoiser evaluations each. Interrupted training prefixes flush their counters at the preceding update and can contribute up to nine further calls per interruption."))
    manifest=[(str(p.relative_to(ROOT)),p.stat().st_size,sha(p)) for p in sorted(OUT.rglob("*")) if p.is_file() and p.name!="artifacts.csv"]
    pd.DataFrame(manifest,columns=["path","bytes","sha256"]).to_csv(OUT/"artifacts.csv",index=False)

if __name__=="__main__":main()
