"""Score trajectory-paired physical risks and same-weight shift interventions."""

import json

from PIL import Image
import numpy as np
import pandas as pd
import torch

from calibration_data import SERIES
from fit_phase import save, trusted
from phase_state import STEPS
from run_phase import OUT as PRIOR_PHASE
from score_phase_tangents import METRICS, REFERENCES, average, boot, gain, render
from stage_refinement_fields import filestamp
from train_phase_state import OUT as PRIOR_STATE

from persistent_model import ARMS, LINEAR
from run_persistent import HERE, OUT, PRIMARY, SEEDS

BASES = set(REFERENCES)|{"phase_lead","prior_signed_state"}
LABELS = {"native":"Native DiPred","simple_refit":"SimpleRes","two_band_scale":"Source-calibrated ridge",
          "phase_lead":"Lead-only phase","signed_persistent":"Persistent signed displacement",
          "signed_initial":"Initial-only signed displacement","empty_persistent":"Persistent null displacement",
          "signed_linear":"Persistent linear readout"}


def tables():
    for scope in SERIES:
        point,support=[],[]
        for seed in SEEDS:
            for j in ((3,) if scope==SERIES[-1] else (0,1,2)):
                loc=OUT/str(seed)/str(j)
                note=trusted(loc,"held_leads.csv.gz")
                assert not set(note["source_groups"])&set(note["held_groups"])
                point.append(pd.read_csv(loc/"held_leads.csv.gz"))
                trusted(loc,"support_effect.csv.gz")
                support.append(pd.read_csv(loc/"support_effect.csv.gz"))
                p=PRIOR_PHASE/str(seed)/str(j)
                trusted(p,"held_leads.csv.gz")
                ref=pd.read_csv(p/"held_leads.csv.gz").query('arm in ["phase_lead","outside_scalar","fixed_half"]')
                point.append(ref.assign(checkpoint=PRIMARY))
                src=HERE.parent.parent/"fixed_blend_residual"/"fits"/str(seed)/str(j)/scope/"physical_leads.csv.gz"
                basic=pd.read_csv(src)
                point.append(basic[basic.checkpoint.eq(144)&basic.arm.isin(REFERENCES[:4])].assign(checkpoint=PRIMARY))
                loc0=PRIOR_STATE/str(seed)/str(j)
                trusted(loc0,"held_leads.csv.gz")
                old=pd.read_csv(loc0/"held_leads.csv.gz").query('arm=="signed_state" and checkpoint==180')
                point.append(old.assign(arm="prior_signed_state"))
        yield scope,pd.concat(point,ignore_index=True),pd.concat(support,ignore_index=True)
    loc=OUT/"poitiers"
    r=json.loads((loc/"score"/"receipt.json").read_text())
    assert r["issue"]==filestamp(loc/"receipt.json") and r["point_table"]==filestamp(loc/"held_leads.csv.gz")
    new=pd.read_csv(loc/"held_leads.csv.gz")
    ref=pd.read_csv(PRIOR_PHASE/"poitiers"/"held_leads.csv.gz")
    earlier=pd.read_csv(PRIOR_STATE/"poitiers"/"held_leads.csv.gz").query('arm=="signed_state" and checkpoint==180')
    imported=pd.read_csv(HERE.parent.parent/"fixed_blend_residual"/"poitiers"/"physical_leads.csv.gz")
    past=ref.query('arm=="two_band_scale"').merge(new.query('arm=="two_band_scale"'),on=["file","origin","seed","lead"],validate="one_to_one")
    assert len(past)==35*20*3
    np.testing.assert_allclose(past.mse_x,past.mse_y,rtol=7e-6,atol=3e-9)
    out=pd.concat((new,ref[ref.arm.isin(BASES-{"two_band_scale","prior_signed_state"})].assign(checkpoint=PRIMARY),
                   earlier.assign(arm="prior_signed_state"),
                   imported[imported.arm.isin(REFERENCES[:4])].assign(checkpoint=PRIMARY)),ignore_index=True)
    trusted(loc,"support_effect.csv.gz")
    yield "poitiers",out.assign(rate=2),pd.read_csv(loc/"support_effect.csv.gz")


def paired(p,scope):
    p=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    result=[]
    for rate,data in (("pooled",p), *((str(k),v) for k,v in p.groupby("rate"))):
        for seed in (0,*SEEDS):
            r=data if not seed else data[data.seed.eq(seed)]
            group=average(r,METRICS,["arm","checkpoint"]).reset_index()
            for step in STEPS:
                target=group[(group.checkpoint.eq(step)&group.arm.isin(ARMS))|
                             (group.checkpoint.eq(PRIMARY)&group.arm.isin(BASES|set(LINEAR)))]
                pairs={("signed_persistent",b) for b in BASES|set(LINEAR)|(set(ARMS)-{"signed_persistent"})}
                pairs|={(name,ref) for name in (*ARMS,*LINEAR) for ref in ("phase_lead","two_band_scale")}
                pairs|={("signed_linear","empty_linear"),("signed_linear","shifted_linear")}
                for metric in METRICS if step==PRIMARY else ("mse","first","late5"):
                    z=target.pivot(index=["group","file"],columns="arm",values=metric)
                    for a,b in sorted(pairs):
                        if a not in z or b not in z:
                            continue
                        q=boot(z[[a,b]],gain)
                        if q:
                            result.append(dict(scope=scope,rate=rate,seed=seed,step=step,metric=metric,
                                               arm=a,reference=b,**q))
    return pd.DataFrame(result)


def effects(p):
    keys=("correction_rms","empty_rms","shifted_rms")
    q=average(p,keys,["arm","lead"]).groupby(["arm","lead"]).mean()
    return q.assign(empty_ratio_pct=100*q.empty_rms/q.correction_rms.clip(lower=1e-14),
                    shifted_ratio_pct=100*q.shifted_rms/q.correction_rms.clip(lower=1e-14)).reset_index()


def figures(p,scope,loc):
    out=[]
    for rate,r in p[p.checkpoint.eq(PRIMARY)].groupby("rate"):
        trace=average(r,("mse",),["arm","lead"]).groupby(["arm","lead"]).mean().mse.unstack(0)
        assert list(trace.index)==list(range(1,21))
        render(trace,{k:v for k,v in LABELS.items() if k in trace},loc/f"{scope}_rate{rate}")
        f=trace.reset_index().melt(id_vars="lead",value_name="mse")
        g=(100*(1-trace.div(trace.native,axis=0))).reset_index().melt(id_vars="lead",value_name="native_reduction_pct")
        out.append(f.merge(g,on=["arm","lead"],validate="one_to_one").assign(scope=scope,rate=rate))
    return out


def score():
    torch.set_num_threads(4)
    cols=[]
    fig=OUT/"figures"
    fig.mkdir(exist_ok=True)
    for scope,p,s in tables():
        target=OUT/"comparison"/scope
        target.mkdir(exist_ok=True,parents=True)
        version=paired(p,scope)
        z=effects(s)
        version.to_csv(target/"paired.csv",index=False)
        z.to_csv(target/"support_rms.csv",index=False)
        average(p,("mse",),["arm","checkpoint"]).groupby(["arm","checkpoint"]).mean().to_csv(target/"absolute.csv")
        cols.extend(figures(p,scope,fig))
        save(target,scope=scope,primary_checkpoint=PRIMARY,code=filestamp(__file__),
             new_native_denoises=0,new_confirmation_opened=0)
        print(scope,flush=True)
        print(version.query('rate=="pooled" and seed==0 and step==180 and metric=="mse" and (arm=="signed_persistent" or arm=="signed_linear")')[
              ["arm","reference","effect_pct","reynolds_lo","reynolds_hi"]].round(6).to_string(index=False),flush=True)
        print(z.query("lead in [1,5,10,15,20]").round(6).to_string(index=False),flush=True)
    pd.concat(cols,ignore_index=True).to_csv(fig/"curves.csv",index=False)
    images=list(fig.glob("*.png"))
    assert len(images)==10 and all(Image.open(p).size==(1500,600) for p in images)
    save(fig,expected_leads=20,plot_dimensions=[1500,600],new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    score()
