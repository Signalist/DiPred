"""Summarize short auxiliary and full-forecast displacement transfer by original."""

import json

import pandas as pd

from calibration_data import SERIES
from fit_phase import save, trusted
from run_phase import SEEDS
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
from transfer_bridge import GRID, OUT


def panels():
    for scope in SERIES:
        values=[]
        for seed in SEEDS:
            for j in ((3,) if scope==SERIES[-1] else (0,1,2)):
                root=OUT/str(seed)/str(j)
                rec=trusted(root,"paired_leads.csv.gz")
                assert set(rec["scalars"].values())<=set(GRID) and rec["legal_earlier_prediction_parity"]
                assert not set(rec["source_groups"])&set(rec["held_groups"])
                values.append(pd.read_csv(root/"paired_leads.csv.gz"))
        yield scope,pd.concat(values,ignore_index=True)
    path=OUT/"poitiers"/"scored"
    receipt=trusted(path,"paired_leads.csv.gz")
    assert receipt["lock_sha"]==filestamp(path.parent/"receipt.json")
    assert all(not receipt[k] for k in ("new_native_denoises","new_confirmation_opened"))
    yield "poitiers",pd.read_csv(path/"paired_leads.csv.gz")


def score(p,scope):
    fields=["reference","uncalibrated","calibrated","positive_bound","signed_bound"]
    cols=["task","variant","group","file","seed"]
    observed={}
    result=[]
    for band,points in (("pooled",p), *((str(k),z) for k,z in p.groupby("rate"))):
        for task,horizon in points.groupby("task"):
            assert set(horizon.lead)==set(range(1,5 if task=="short" else 21))
            d=horizon.groupby(cols)[fields].mean().groupby(cols[:-1]).mean()
            for variant,q in d.groupby(level="variant"):
                for metric in fields[1:]:
                    res=boot(q[[metric,"reference"]],gain)
                    result.append(dict(scope=scope,rate=band,task=task,variant=variant,metric=metric,
                                       reference="fixed",**res))
            p_=d.calibrated.unstack("variant")
            result.append(dict(scope=scope,rate=band,task=task,variant="signed",metric="calibrated",
                               reference="shifted",**boot(p_[["signed","shifted"]],gain)))
            if band=="pooled":
                agg=horizon.groupby(["variant","group","file","seed","lead"])[fields].mean()
                x=agg.groupby(["variant","group","file","lead"]).mean().groupby(["variant","lead"]).mean()
                for key in fields[1:]:
                    x[key+"_pct"]=100*(1-x[key]/x.reference)
                observed[task]=x.reset_index().assign(scope=scope,task=task)
    return pd.DataFrame(result),pd.concat(observed.values(),ignore_index=True)


def run():
    all_lead=[]
    for scope,d in panels():
        loc=OUT/"comparison"/scope
        loc.mkdir(exist_ok=True,parents=True)
        summary,lead=score(d,scope)
        summary.to_csv(loc/"paired.csv",index=False)
        all_lead.append(lead)
        save(loc,scope=scope,new_native_denoises=0,new_confirmation_opened=0)
        print(summary.query('rate=="pooled" and metric in ["calibrated","positive_bound","signed_bound"]')[
            ["scope","task","variant","metric","reference","effect_pct","reynolds_lo","reynolds_hi"]
        ].round(5).to_string(index=False),flush=True)
    pd.concat(all_lead,ignore_index=True).to_csv(OUT/"lead_curves.csv",index=False)


if __name__=="__main__":
    run()
