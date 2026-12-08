"""Validate state artifacts and compare all frozen checkpoint risks."""

import json

from PIL import Image
import numpy as np
import pandas as pd
import torch

from calibration_data import SERIES
from fit_phase import GZIP, save, trusted
from phase_state import ARMS, STEPS
from run_phase import OUT as PROBE
from score_phase_tangents import METRICS, REFERENCES, average, boot, gain, render
from stage_refinement_fields import filestamp
from train_phase_state import HERE, OUT, SEEDS
from run_phase import save_diagnostic


BASES = (*REFERENCES,"phase_lead")
PRIMARY = 180
LABELS = {"native":"Native DiPred","simple_refit":"SimpleRes","two_band_scale":"Source-calibrated ridge",
          "phase_lead":"Lead-only spatial phase","signed_state":"Signed phase state",
          "shifted_state":"Misregistered phase state","empty_state":"Phase state without signed evidence"}


def tables():
    for scope in SERIES:
        parts = []
        for seed in SEEDS:
            for fold in ((3,) if scope==SERIES[-1] else (0,1,2)):
                loc=OUT/str(seed)/str(fold)
                a=trusted(loc,"held_leads.csv.gz")
                assert not set(a["source_groups"])&set(a["held_groups"])
                p=PROBE/str(seed)/str(fold)
                state=pd.read_csv(loc/"held_leads.csv.gz")
                reference=pd.read_csv(p/"held_leads.csv.gz").query('arm in ["phase_lead","outside_scalar","fixed_half"]')
                n=HERE.parent/"fixed_blend_residual"/"fits"/str(seed)/str(fold)/scope/"physical_leads.csv.gz"
                basic=pd.read_csv(n)
                existing=basic[basic.checkpoint.eq(144)&basic.arm.isin(REFERENCES[:4])]
                parts.extend((state,reference.assign(checkpoint=PRIMARY),existing.assign(checkpoint=PRIMARY)))
        yield scope,pd.concat(parts,ignore_index=True)
    loc=OUT/"poitiers"
    rec=json.loads((loc/"score"/"receipt.json").read_text())
    assert rec["point_table"]==filestamp(loc/"held_leads.csv.gz")
    q=pd.read_csv(loc/"held_leads.csv.gz")
    ref=pd.read_csv(PROBE/"poitiers"/"held_leads.csv.gz")
    old=pd.read_csv(HERE.parent/"fixed_blend_residual"/"poitiers"/"physical_leads.csv.gz")
    x=pd.concat((q,ref[ref.arm.isin(BASES)].assign(checkpoint=PRIMARY),
                 old[old.arm.isin(REFERENCES[:4])].assign(checkpoint=PRIMARY)),ignore_index=True)
    yield "poitiers",x.assign(rate=2)


def metrics(p,scope):
    x=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    rows=[]
    for rate, by_rate in (("pooled",x), *((str(k),v) for k,v in x.groupby("rate"))):
        for seed in (0,*SEEDS):
            part=by_rate if seed==0 else by_rate[by_rate.seed.eq(seed)]
            f=average(part,METRICS,["arm","checkpoint"])
            for step in STEPS:
                y=f.reset_index()
                selected=y[(y.checkpoint.eq(step)&y.arm.isin(ARMS))|(y.checkpoint.eq(PRIMARY)&y.arm.isin(BASES))]
                for metric in METRICS:
                    z=selected.pivot(index=["group","file"],columns="arm",values=metric)
                    pairs={("signed_state",v) for v in (*ARMS,*BASES) if v!="signed_state"}
                    pairs|={(v,"phase_lead") for v in ARMS}
                    pairs|={(v,"two_band_scale") for v in ARMS}
                    for a,b in sorted(pairs):
                        if a not in z or b not in z:
                            continue
                        r=boot(z[[a,b]],gain)
                        if r:
                            rows.append(dict(scope=scope,rate=rate,seed=seed,checkpoint=step,metric=metric,arm=a,reference=b,**r))
    return pd.DataFrame(rows)


def figures(p,scope,loc):
    curves=[]
    for cadence,x in p[p.checkpoint.eq(PRIMARY)].groupby("rate"):
        table=average(x,("mse",),["arm","lead"]).groupby(["arm","lead"]).mean().mse.unstack(0)
        assert list(table.index)==list(range(1,21))
        render(table,{k:v for k,v in LABELS.items() if k in table},loc/f"{scope}_rate{cadence}")
        a=table.reset_index().melt(id_vars="lead",value_name="physical_mse")
        b=(100*(1-table.div(table.native,axis=0))).reset_index().melt(id_vars="lead",value_name="native_reduction_pct")
        curves.append(a.merge(b,on=["arm","lead"],validate="one_to_one").assign(scope=scope,rate=cadence))
    return curves


def old_diagnostics():
    from dataset_v5 import LOCAL
    from poitiers_refinement import old_data
    from stage_refinement_fields import trusted_bank

    root=OUT/"poitiers"
    lock=json.loads((root/"receipt.json").read_text())
    score=json.loads((root/"score"/"receipt.json").read_text())
    assert not lock["labels_read"] and score["issue"]==filestamp(root/"receipt.json")
    path=LOCAL/"fixed_blend_residual"/lock["bank"]
    assert lock["bank_sha"]==filestamp(path)
    banks=torch.load(path,map_location="cpu",weights_only=True)
    previous,_=trusted_bank("poitiers_predictions")
    old,truth_hash,truth=old_data(True)
    assert truth_hash==score["truth"]
    m=pd.DataFrame(old["rows"])[["file","group","origin"]].assign(rate=2)
    frames=[]
    for key,values in banks.items():
        a={item.split("/")[0]:v for item,v in values.items() if int(item.split("/")[1])==PRIMARY}
        a["two_band_scale"]=previous["fields"][f"{key}/two_band_scale"]
        x=save_diagnostic(truth["y"],a,m,int(key),truth["mask"])
        frames.append(x)
    p=root/"primary_actions.csv.gz"
    pd.concat(frames,ignore_index=True).to_csv(p,index=False,compression=GZIP)
    d=root/"actions"
    d.mkdir(exist_ok=True)
    save(d,scored_receipt=filestamp(root/"score"/"receipt.json"),table=filestamp(p),
         new_native_denoises=0,new_confirmation_opened=0)


def action_summary(p):
    p=p.assign(net=2*p["dot"]-p["energy"])
    q=average(p[p.checkpoint.eq(PRIMARY)&p.arm.isin(ARMS)],("energy","dot","net"),["arm"]).groupby("arm").mean()
    return q


def run():
    torch.set_num_threads(4)
    old_diagnostics()
    view=OUT/"figures"
    view.mkdir(exist_ok=True)
    curves=[]
    for scope,p in tables():
        t=OUT/"comparison"/scope
        t.mkdir(exist_ok=True,parents=True)
        physical=metrics(p,scope)
        physical.to_csv(t/"paired.csv",index=False)
        a=average(p,METRICS[0:1],["arm","checkpoint"]).groupby(["arm","checkpoint"]).mean()
        a.to_csv(t/"absolute.csv")
        if scope=="poitiers":
            q=pd.read_csv(OUT/"poitiers"/"primary_actions.csv.gz").rename(columns={"alignment":"dot"}).assign(checkpoint=PRIMARY)
        else:
            q=p
        action_summary(q).to_csv(t/"actions.csv")
        curves.extend(figures(p,scope,view))
        save(t,scope=scope,primary_checkpoint=PRIMARY,code=filestamp(__file__),
             new_native_denoises=0,new_confirmation_opened=0)
        print(scope,flush=True)
        print(physical.query('rate=="pooled" and seed==0 and metric=="mse" and ((arm=="signed_state") or (checkpoint==180 and reference=="two_band_scale"))')[
              ["checkpoint","arm","reference","effect_pct","reynolds_lo","reynolds_hi"]].round(5).to_string(index=False),flush=True)
    pd.concat(curves,ignore_index=True).to_csv(view/"curves.csv",index=False)
    images=list(view.glob("*.png"))
    assert len(images)==10 and all(Image.open(p).size==(1500,600) for p in images)
    save(view,expected_leads=20,physical_dimensions=[1500,600],new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
