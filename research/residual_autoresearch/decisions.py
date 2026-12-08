"""Publish decisions against the source-locked primary reference and full-MSE guard."""
import json
import shlex
import pandas as pd
from .record import OUT,sha,read,append


def summarize():
    lock=read(OUT/"lock.json");rows=[]
    paired=pd.read_csv(OUT/"paired.csv").set_index(["role","task","metric","method","reference"])
    for task,kinds in lock["source_values"].items():
        ref=lock["config"]["foundation"][task]
        for kind,v in kinds.items():
            key=kind.replace(":","-");selected=lock["selected"][task]==kind
            row=dict(task=task,method=key,reference=ref,selected=selected,source_guard=v["eligible"],
                source_pareto=kind in lock["pareto"][task])
            for role in ("calibration","test","cylinder"):
                for metric in ("dynamic","mse"):
                    x=paired.loc[(role,task,metric,key,ref)]
                    for k in ("gain","lo","hi","wins","n"):row[f"{role}_{metric}_{k}"]=x[k]
            deploy=selected and v["eligible"] and row["test_dynamic_lo"]>0 and row["test_mse_gain"]>=-lock["config"]["mse_noninferiority_percentage"][task]
            row["decision"]="KEEP_DEPLOY" if deploy else ("KEEP_RESEARCH" if selected else "DROP")
            row["reason"]="historical foil dynamic interval and physical guard" if deploy else (
                "locked candidate failed source/confirmation criterion" if selected else "not source-selected")
            rows.append(row)
    df=pd.DataFrame(rows);df.to_csv(OUT/"deployment.csv",index=False)
    events=[json.loads(l) for l in (OUT/"ledger.jsonl").read_text().splitlines()]
    starts={r["id"]:r for r in events if r["event"]=="start"}
    finished={r["id"]:r for r in events if r["event"]=="finish"}
    validation={r["id"]:r for r in events if r["event"]=="validation"}
    decisions={r["id"] for r in events if r["event"]=="decision"}
    # First event format shortened module names in historical invocations. Preserve original lines.
    decide=df.groupby("method").decision.apply(lambda s:"KEEP_DEPLOY" if "KEEP_DEPLOY" in set(s) else (
        "KEEP_RESEARCH" if "KEEP_RESEARCH" in set(s) else "DROP")).to_dict()
    runs=[]
    for id,s in starts.items():
        if id not in finished:raise RuntimeError("Unfinished experiment "+id)
        f={**finished[id],**validation.get(id,{})};cmd=shlex.split(s["command"])
        if len(cmd)>=3 and cmd[:2]==["python","-m"] and "." not in cmd[2]:cmd[2]="research.residual_autoresearch."+cmd[2]
        name=id.split("@")[0];dest=f.get("result","");receipt=""
        resolved=dest
        for p in (OUT/dest,OUT/"models"/dest,OUT/"oracle"/dest):
            if dest and p.is_file():
                receipt=sha(p);resolved=str(p.relative_to(OUT));break
        status=f.get("decision","KEEP_RESEARCH")
        parts=name.rsplit("-",2)
        if len(parts)==3 and parts[1].isdigit() and parts[2].isdigit() and not name.startswith(("E-","OR-","REFIT-")):
            key=parts[0]+"-"+parts[2]
            status=f.get("decision",decide.get(key,"KEEP_RESEARCH"))
        if id not in decisions:append(dict(id=id,event="decision",decision=status,evidence="deployment.csv; mechanisms.csv; REPORT.md"))
        runs.append(dict(id=id,parent=s["parent"],command=shlex.join(cmd),sha=s["sha"],source_sha=s["data"],
            config=json.dumps(s["config"],sort_keys=True),status=status,seconds=f["seconds"],calls=f["calls"],artifact=resolved or "transient source preparation; reconstruct with command",
            result_sha=receipt,parameters=f.get("parameters"),peak_mib=f.get("peak_mib"),error=f.get("error")))
    for event in events:
        if event["event"] not in ("cpu_analysis","accounting"):continue
        dest=event["result"]
        runs.append(dict(id=event["id"],parent=event["parent"],command=event.get("command","python -m research.residual_autoresearch.joint"),
            sha=event["sha"],source_sha=event["data"],config=json.dumps(dict(seed=event.get("seed"))),
            status=event["decision"],cpu_wall_seconds=event.get("cpu_wall_seconds"),calls=event["calls"],
            artifact=dest,result_sha=sha(OUT/dest)))
    pd.DataFrame(runs).to_csv(OUT/"experiments.csv",index=False)


if __name__=="__main__":summarize()
