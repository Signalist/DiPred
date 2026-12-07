"""Pair the learned deformation and strong issued comparators by original file."""
from types import SimpleNamespace

import pandas as pd
import torch
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
import audit_deformation as audit
from calibrated_centers import calibrated_panels
from deformation_data import ROOT
from fit_calibrated_deformation import OUT as FIT
from fit_coverage import STEPS,records
from run_innovations import read_json
from score_coverage import compare
from score_external import METRICS

OUT=ROOT/"deformation_score"
TEST=("sim_validation","new_forcing")
PAIRS=[("native_warp",r) for r in ("calibrated","calibrated_three_seeds","history_query","linear_tangent","free_field","strict_history",
                                    "fixed_H","prior_final","ordinary_logit","native","simple_refit","linear","empirical")]
PAIRS += [(r,"calibrated") for r in ("history_query","linear_tangent","free_field")]
PAIRS += [("strict_history","fixed_H")]
LABELS={"native":"Native DiPred","simple_refit":"SimpleRes","calibrated":"Released motion","native_warp":"Native-conditioned warp",
        "history_query":"History-query warp","linear_tangent":"Tangent","free_field":"Free correction","strict_history":"No DiPred warp"}


def load_leads(p):
    original=FIT/"physical_leads.csv.gz"
    assert sha_file(original)==read_json(FIT/"receipt.json")["products"][original.name]
    first=pd.read_csv(original)
    refs=[]
    for role in TEST:
        data=p[role]
        y=data["y"]
        rows=[dict(r,actual_dt_s=r["dt"],source_equivalent_dt_s=r["dt"],case=str(r["group"])) for r in data["rows"]]
        m=SimpleNamespace(rows=rows,target=y,mask=torch.ones_like(y[:,0],dtype=torch.bool))
        for step in STEPS:
            for i,seed in enumerate((42,7,109)):
                refs.extend(dict(v,role=role) for v in records(m,data["calibrated"][i],"reference","calibrated_three_seeds",step,seed))
    q=pd.DataFrame(refs)
    q=q.assign(first=q.mse.where(q.lead.eq(1)),early5=q.mse.where(q.lead.le(5)),late5=q.mse.where(q.lead.ge(16)))
    by=["domain","file","member","origin","rate","role","boundary","arm","checkpoint","lead"]
    z=q.groupby(by,as_index=False)[list(METRICS)].mean().assign(has_physical_dt=True)
    joint=pd.concat([first,z],ignore_index=True)
    assert not joint.duplicated(by).any()
    return joint.rename(columns={"arm":"label"})


def stats(q):
    common=q[((q.rate.eq(1)&q.lead.mod(2).eq(0))|(q.rate.eq(2)&q.lead.le(10)))].copy()
    common["physical_lead"]=common.lead.where(common.rate.eq(2),common.lead//2)
    assert common.groupby(["role","file","boundary","label","checkpoint","physical_lead"]).rate.nunique().eq(2).all()
    items=[]
    for view,t,metrics in (("complete",q,METRICS),("common",common,("mse",))):
        for (role,k),g in t.assign(clock=t.rate).groupby(["role","checkpoint"]):
            f=g.groupby(["domain","file","clock","label"],as_index=False)[list(metrics)].mean()
            for metric in metrics:
                for a,b in PAIRS:
                    items.extend(dict(role=role,view=view,checkpoint=k,metric=metric,arm=a,reference=b,**r)
                                 for r in compare(f,metric,a,b) if r["domain"]!="macro")
    return pd.DataFrame(items)


def strongest_oracle(panels):
    audit.ANCHORS=("calibrated",)
    z=[]
    for role in TEST:
        x=panels[role]
        extras=dict(x,refs=dict(x["refs"],calibrated=x["calibrated"][0]))
        table=audit.meta(x)
        table=table.assign(motion="overall",forcing="overall")
        for view in ("full","common"):
            z.extend(v for v in audit.frame_panel(extras,role,table,view) if v["kind"]=="oracle")
    t=pd.DataFrame(z).assign(condition="overall")
    t.to_csv(OUT/"strong_oracle_windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    audit.paired(t).to_csv(OUT/"strong_oracle_paired.csv",index=False)


def main():
    OUT.mkdir(exist_ok=True)
    p=calibrated_panels()
    q=load_leads(p)
    s=stats(q)
    s.to_csv(OUT/"paired.csv",index=False)
    fields=q.groupby(["role","domain","rate","checkpoint","label","file"])[list(METRICS)].mean()
    fields.to_csv(OUT/"file_scores.csv")
    fields.groupby(level=[0,1,2,3,4]).mean().to_csv(OUT/"domain_absolute.csv")
    strongest_oracle(p)
    plots=OUT/"figures"
    plots.mkdir(exist_ok=True)
    lines=[]
    points=q[q.label.isin(LABELS)&q.checkpoint.eq(640)]
    for (role,rate),group in points.groupby(["role","rate"]):
        a=group.groupby(["file","label","lead"]).mse.mean().groupby(level=[1,2]).mean().unstack("label")
        assert a.index.tolist()==list(range(1,21)) and set(a)==set(LABELS)
        render(a,LABELS,plots/f"{role}_rate{rate}")
        lines.append(a.assign(role=role,rate=rate).reset_index())
    pd.concat(lines,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    imgs=list(plots.glob("*.png"))
    assert len(imgs)==8 and all(Image.open(f).size==(1500,600) for f in imgs)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),fits=sha_file(FIT/"receipt.json"),oracle=sha_file(audit.OUT/"receipt.json"),
          new_native_denoises=0,products={str(p.relative_to(OUT)):sha_file(p) for p in OUT.rglob("*") if p.is_file() and p.name!="receipt.json"}))
    print(s.query("view=='complete' & metric=='mse' & checkpoint==640 & rate==0")[[
        "role","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
