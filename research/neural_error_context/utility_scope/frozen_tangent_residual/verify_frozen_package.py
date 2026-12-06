"""Verify frozen anchors, learned residuals, released native paths and scientific receipts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from fit_frozen import HERE, SPECS
from frozen_inputs import ANCHORS, HISTORY
from kinematics_data import digest
from score_directions import IDS


def read(path):
    return json.loads(path.read_text())


def verify_leads(parent,n,arms,plots=8):
    p=parent/"physical_leads.csv.gz"
    d=pd.read_csv(p,low_memory=False)
    assert len(d)==n*arms*20
    assert not d.duplicated([*IDS,"arm","lead"]).any()
    assert d.groupby([*IDS,"arm"]).lead.nunique().eq(20).all()
    assert np.isfinite(d[["mse","dynamic","mean_field","lag1","lag4","energy","dot"]]).all().all()
    things=list(parent.glob("*.png"))
    assert len(things)==plots
    for fig in things:
        with Image.open(fig) as im:
            assert im.width*2==im.height*5
    return d


def canonical_and_activity(model,folder,arm_count):
    for name,count in (("canonical",372),("activity",42)):
        assert model["panels"][name]["windows"]==count
        d=verify_leads(folder/name,count,arm_count)
        if name=="activity":
            point_anchors(d)
    notes=read(folder/"online.json")
    assert notes["confirmation_opened"]==0


def point_anchors(d):
    source=HERE.parent/"activity_transitions"/"panel"/"physical_leads.csv.gz"
    reference=pd.read_csv(source,low_memory=False)
    keys=["pair","stratum","lead","arm"]
    modes=[k for k in ("native","simple_refit","prior_final",HISTORY) if k in d.arm.unique()]
    current=d[d.arm.isin(modes)][keys+["mse"]]
    previous=reference[reference.phase.eq("development")&reference.arm.isin(modes)][keys+["mse"]]
    fixed=current.merge(previous,on=keys,validate="one_to_one")
    assert len(fixed)==len(current) and np.allclose(fixed.mse_x,fixed.mse_y,atol=1e-9,rtol=1e-6)


def verify_frozen():
    path=HERE/"fit/42"
    m=read(path/"receipt.json")
    assert m["code"]==digest(HERE/"fit_frozen.py")
    assert m["anchors"]==list(ANCHORS) and m["train_windows"]==[2199,90] and m["confirmation_opened"]==0
    assert m["actual_future_only_for_loss"] and not m["free_field_branch"] and m["inference_no_native_history"]
    for anchor,arm in SPECS:
        key="__".join((anchor,arm))
        cur=m["models"][key]
        assert cur["weights"]==digest(path/f"{key}.pt") and cur["trainable"]==17425 and cur["updates"]==600
        h=pd.read_csv(path/f"{key}_training.csv")
        assert len(h)==600 and h.coefficient_energy.iloc[0]==0 and h.feature_grad.iloc[1:6].max()>0
    for name,n in (("canonical",372),("activity",42)):
        for anchor in ANCHORS:
            o=verify_leads(path/name/anchor,n,13)
            if name=="activity":
                point_anchors(o)
    z=pd.read_csv(path/"online.csv")
    assert z.cases.sum()==18 and z[z.anchor.eq(HISTORY)].denoises.eq(0).all() and z[z.anchor.ne(HISTORY)].denoises.eq(4).all()


def verify_gradient():
    p=HERE/"perturbation/42"
    x=read(p/"receipt.json")
    assert x["code"]==digest(HERE/"learned_perturbation.py") and not x["teacher"]
    assert x["readout_seed"]==42 if "readout_seed" in x else True
    assert x["confirmation_opened"]==0
    for arm,v in x["models"].items():
        assert v["weights"]==digest(p/f"{arm}.pt") and v["updates"]==300
        assert v["native_training_evaluations"]==(7200 if "tangent" in arm else 0)
        t=pd.read_csv(p/f"{arm}_training.csv")
        assert len(t)==300 and t.increment.iloc[0]==0 and t.hidden_gradient.iloc[1:6].max()>0
    canonical_and_activity(x,p,11)
    r=pd.read_csv(p/"online.csv")
    assert r.windows.sum()==18 and r[r.arm.eq("no_native_direct")].native_denoises_each.eq(0).all()
    assert r[r.arm.ne("no_native_direct")].native_denoises_each.eq(4).all()
    diag=read(HERE/"adjoint"/"receipt.json")
    assert diag["offline_only"] and diag["native_evaluations"]==504 and diag["confirmation_opened"]==0
    assert diag["maximum_adjoint_identity_error"]<1e-8


def verify_stage():
    p=HERE/"partial/42"
    x=read(p/"receipt.json")
    assert x["code"]==digest(HERE/"partial_issue.py") and x["updates_in_derivative_lane_only"]
    assert x["budget_per_online_case"]==4 and x["confirmation_opened"]==0
    for arm,v in x["models"].items():
        assert v["weights"]==digest(p/f"{arm}.pt") and v["steps"]==240
        assert v["training_primal_evaluations"]==240*6*4
        t=pd.read_csv(p/f"{arm}_training.csv")
        assert len(t)==240 and t.energy.iloc[0]==0 and t.hidden_gradient.iloc[1:6].max()>0
    canonical_and_activity(x,p,11)
    z=pd.read_csv(p/"online.csv")
    assert z.native_each.eq(4).all() and z.windows.sum()==12


if __name__=="__main__":
    verify_frozen()
    verify_gradient()
    verify_stage()
    print("Verified frozen point scores, exact model identities, twenty physical leads and live call budgets.",flush=True)
