"""Source group comparisons and same-rank offline ceilings for the transport span."""

import json

from PIL import Image
import numpy as np
import pandas as pd

from calibration_data import SERIES
from fit_phase import save, trusted
from run_phase import OUT as PHASE
from score_phase_tangents import METRICS, REFERENCES, average, boot, gain, render
from stage_refinement_fields import filestamp
from span_model import ARMS, LINEAR, STEPS
from fit_phase_transport_span import HERE, OUT, PRIOR, SEEDS

BASES=set(REFERENCES)|{"phase_lead"}
LABELS={"native":"Native DiPred","simple_refit":"SimpleRes","two_band_scale":"Calibrated blend",
        "phase_lead":"Lead-only spatial phase","signed_span":"Signed transport span",
        "shifted_span":"Shifted transport span","signed_linear_span":"Linear transport span"}


def tables():
    for scope in SERIES:
        scores,upper=[],[]
        for s in SEEDS:
            for j in ((3,) if scope==SERIES[-1] else (0,1,2)):
                loc=OUT/str(s)/str(j)
                note=trusted(loc,"leads.csv.gz")
                assert not set(note["training_groups"])&set(note["held_groups"])
                trusted(loc,"oracle.csv.gz")
                upper.append(pd.read_csv(loc/"oracle.csv.gz"))
                scores.append(pd.read_csv(loc/"leads.csv.gz"))
                prior=PHASE/str(s)/str(j)
                trusted(prior,"held_leads.csv.gz")
                t=pd.read_csv(prior/"held_leads.csv.gz")
                scores.append(t[t.arm.isin(("phase_lead","outside_scalar","fixed_half"))].assign(checkpoint=PRIOR))
                p=HERE.parent.parent.parent/"fixed_blend_residual"/"fits"/str(s)/str(j)/scope/"physical_leads.csv.gz"
                q=pd.read_csv(p)
                scores.append(q[q.arm.isin(REFERENCES[:4])&q.checkpoint.eq(144)].assign(checkpoint=PRIOR))
        yield scope,pd.concat(scores,ignore_index=True),pd.concat(upper,ignore_index=True)
    root=OUT/"poitiers"
    loc=root/"score"
    rec=trusted(loc,"leads.csv.gz")
    trusted(loc,"oracle.csv.gz")
    assert rec["issue"]==filestamp(root/"receipt.json")
    a=pd.read_csv(loc/"leads.csv.gz")
    b=pd.read_csv(PHASE/"poitiers"/"held_leads.csv.gz")
    c=pd.read_csv(HERE.parent.parent.parent/"fixed_blend_residual"/"poitiers"/"physical_leads.csv.gz")
    old=a.query('arm=="two_band_scale"').merge(b.query('arm=="two_band_scale"'),
                                             on=["file","origin","seed","lead"],validate="one_to_one")
    assert len(old)==35*20*3
    np.testing.assert_allclose(old.mse_x,old.mse_y,rtol=5e-6,atol=4e-9)
    all_=pd.concat((a,b[b.arm.isin(("phase_lead","outside_scalar","fixed_half"))].assign(checkpoint=PRIOR),
                   c[c.arm.isin(REFERENCES[:4])].assign(checkpoint=PRIOR)),ignore_index=True)
    yield "poitiers",all_.assign(rate=2),pd.read_csv(loc/"oracle.csv.gz")


def point_risk(p,scope):
    p=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    rows=[]
    for rate,a in (("pooled",p),*((str(k),r) for k,r in p.groupby("rate"))):
        for seed in (0,*SEEDS):
            v=a if seed==0 else a[a.seed.eq(seed)]
            q=average(v,METRICS,["arm","checkpoint"]).reset_index()
            for j in STEPS:
                select=q[(q.checkpoint.eq(j)&q.arm.isin(ARMS))|(q.checkpoint.eq(PRIOR)&q.arm.isin(BASES|{LINEAR}))]
                for metric in METRICS if j==PRIOR else ("mse","first","late5"):
                    x=select.pivot(index=["group","file"],columns="arm",values=metric)
                    pairs={("signed_span",k) for k in BASES|(set(ARMS)-{"signed_span"})|{LINEAR}}
                    if j==PRIOR:
                        pairs |= {(a,b) for a in (*ARMS,LINEAR) for b in ("phase_lead","two_band_scale")}
                    for a_,b_ in sorted(pairs):
                        if a_ in x and b_ in x:
                            z=boot(x[[a_,b_]],gain)
                            if z:
                                rows.append(dict(scope=scope,rate=rate,seed=seed,checkpoint=j,metric=metric,
                                                 arm=a_,reference=b_,**z))
    return pd.DataFrame(rows)


def ceiling(p):
    cols=("reference","oracle_mse")
    r=[]
    for rate,v in (("pooled",p),*((str(k),r) for k,r in p.groupby("rate"))):
        for band,q in (("full",v),("first4",v[v.lead.le(4)]),("late5",v[v.lead.ge(16)])):
            u=average(q,cols,["arm"])
            for arm,w in u.groupby(level="arm"):
                r.append(dict(rate=rate,band=band,arm=arm,reference="frozen",**boot(w[["oracle_mse","reference"]],gain)))
            e=u.oracle_mse.unstack()
            r.append(dict(rate=rate,band=band,arm="signed_span",reference="shifted_span",
                          **boot(e[["signed_span","shifted_span"]],gain)))
    return pd.DataFrame(r)


def curves(p,scope,dest):
    out=[]
    for cadence,v in p[p.checkpoint.eq(PRIOR)].groupby("rate"):
        table=average(v,("mse",),["arm","lead"]).groupby(["arm","lead"]).mean().mse.unstack(0)
        assert list(table.index)==list(range(1,21))
        render(table,{k:v for k,v in LABELS.items() if k in table},dest/f"{scope}_rate{cadence}")
        a=table.reset_index().melt(id_vars="lead",value_name="physical_mse")
        b=(100*(1-table.div(table.native,axis=0))).reset_index().melt(id_vars="lead",value_name="native_reduction_pct")
        out.append(a.merge(b,on=["arm","lead"],validate="one_to_one").assign(scope=scope,rate=cadence))
    return out


def run():
    fig=OUT/"figures"
    fig.mkdir(exist_ok=True)
    lead=[]
    for scope,p,o in tables():
        loc=OUT/"comparison"/scope
        loc.mkdir(exist_ok=True,parents=True)
        k=point_risk(p,scope)
        v=ceiling(o)
        k.to_csv(loc/"paired.csv",index=False)
        v.to_csv(loc/"oracle.csv",index=False)
        average(p,("mse",),["arm","checkpoint"]).groupby(["arm","checkpoint"]).mean().to_csv(loc/"absolute.csv")
        if scope!="poitiers":
            r=p[p.checkpoint.eq(PRIOR)&p.arm.isin((*ARMS,LINEAR))].copy()
            r["utility"]=2*r["dot"]-r["energy"]
            average(r,("dot","energy","utility"),["arm"]).groupby("arm").mean().to_csv(loc/"alignment.csv")
        lead.extend(curves(p,scope,fig))
        save(loc,scope=scope,primary_checkpoint=PRIOR,code=filestamp(__file__),
             new_native_denoises=0,new_confirmation_opened=0)
        print(scope,flush=True)
        print(k.query('rate=="pooled" and seed==0 and checkpoint==180 and metric=="mse"')[
              ["arm","reference","effect_pct","reynolds_lo","reynolds_hi"]].round(5).to_string(index=False),flush=True)
        print(v.query('rate=="pooled" and band=="full"')[[
              "arm","reference","effect_pct","reynolds_lo","reynolds_hi"]].round(5).to_string(index=False),flush=True)
    pd.concat(lead,ignore_index=True).to_csv(fig/"curves.csv",index=False)
    files=list(fig.glob("*.png"))
    assert len(files)==10 and all(Image.open(a).size==(1500,600) for a in files)
    save(fig,lead_count=20,dimensions=[1500,600],new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
