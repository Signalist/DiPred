"""Independently check archived weights, matched file scores and legal forecast inputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_family import FAMILIES, HERE, validation_plan
from fit_frozen_observed import fields
from kinematics_data import device, digest
from observed_data import Families, build


def receipt(path):
    return json.loads(path.read_text())


def check_run(out,kind,guards,fit_name,arms,step_states):
    r = receipt(out/"receipt.json")
    assert r["native_calls"]==0 and r["code"]==digest(HERE/fit_name)
    folders = r["training"]
    assert set(folders)==set(guards)
    for family in folders:
        methods = folders[family]
        assert set(methods)==guards[family]
        schedules = set()
        for name,info in methods.items():
            schedules.add(info["training_schedule_sha256" if kind=="screen" else "schedule"])
            assert info["third_update_stem_gradient" if kind=="screen" else "stem_gradient"]>0
            assert info["parameters" if kind=="screen" else "trainable"]==25112
            for step,expected in info["weights"].items():
                assert digest(out/family/f"{name}_{step}.pt")==expected
            logs = pd.read_csv(out/family/f"{name}_training.csv")
            assert logs.correction_energy.iloc[0]==0 and logs.correction_energy.iloc[2]>0
            assert np.isfinite(logs.select_dtypes("number")).all().all()
        assert len(schedules)==1
    raw = pd.read_csv(out/"windows.csv.gz",low_memory=False)
    assert len(raw)==len(FAMILIES)*sum(len(s) for s in step_states.values())*414*len(arms)
    assert set(raw.arm)==set(arms)
    assert not raw.groupby(["fold","panel","step","state","arm"]).mse.count().eq(0).any()
    assert np.allclose(raw[["lead1","lead2","lead3","lead4"]].mean(axis=1),raw.mse,rtol=3e-7,atol=1e-12)
    keys = ["panel","domain","stratum","fold","state","step","file","arm"]
    values = ["mse","dynamic","lag1","energy","dot","lead1","lead2","lead3","lead4"]
    original = raw.groupby([*keys,"rate"])[values].mean().groupby(level=keys)[values].mean().sort_index()
    subjects = pd.read_csv(out/"files.csv.gz").set_index(keys).sort_index()
    assert original.index.equals(subjects.index)
    assert np.allclose(original[values],subjects[values],rtol=3e-7,atol=3e-9)
    boost = pd.read_csv(out/"paired.csv")
    for group,rows in boost.groupby(["panel","domain","stratum","fold","state","step"]):
        ref = subjects.reset_index()
        for column,value in zip(keys,group):
            if column=="fold" and value=="all":
                continue
            ref = ref[ref[column]==value]
        equal_files = ref.groupby(["file","arm"])[values].mean()
        for key,entries in rows.groupby("metric"):
            point = equal_files[key].unstack()
            for row in entries.itertuples():
                forecast = point[["signed",row.reference]].dropna()
                precision = 100*(1-forecast.signed.mean()/forecast[row.reference].mean())
                assert abs(precision-row.gain)<1e-4
                assert len(forecast)==row.trajectories and row.lower<=row.upper
    check = raw[raw.arm.eq("signed")]
    assert check.loc[check.state.eq("held"),"fold"].eq(check.loc[check.state.eq("held"),"query_family"]).all()
    assert check.loc[check.state.eq("known"),"fold"].ne(check.loc[check.state.eq("known"),"query_family"]).all()
    assert check.fold.ne(check.support_family).all() and check.fold.ne(check.peer_family).all()
    return raw


def assert_active_query_is_irrelevant_for_queryless():
    device()
    pool,table,_ = build("activity_development",Families())
    pool["anchor"] = pool["x"][:,:,15:16].expand(-1,-1,4,-1,-1)
    ix = np.arange(4)
    for fold in range(len(FAMILIES)):
        plan = validation_plan(len(table),fold,"held",179)[ix]
        altered = dict(pool,forecast=pool["forecast"].clone())
        altered["forecast"][:,2,fold] = float("nan")
        assert all(torch.equal(a,b) for a,b in zip(fields(pool,ix,plan,"queryless"),
                                                  fields(altered,ix,plan,"queryless")))
        assert not fields(altered,ix,plan,"signed")[0].isfinite().all()


def main():
    obs = HERE/"screen"/"42"
    fixed = HERE/"frozen"/"42"
    main_arms = ("signed","unsigned","shuffled","disagreement","motion")
    frozen_arms = ("signed","shuffled","disagreement","motion","queryless")
    raw = check_run(obs,"screen",{**{v:set(main_arms) for v in FAMILIES},"history":{"history"}},
                    "fit_family.py",(*main_arms,"history","raw","last"),{"held":[120,240,400],"known":[400]})
    reduced = check_run(fixed,"frozen",{v:set(frozen_arms) for v in FAMILIES},"fit_frozen_observed.py",
                        (*frozen_arms,"fixed"),{"held":[120,300]})
    assert receipt(fixed/"receipt.json")["frozen_history_weight"]==digest(obs/"history"/"history_400.pt")
    trace = pd.read_csv(obs/"online.csv")
    assert len(trace)==48 and trace.native_calls.eq(0).all() and trace.max_field_difference.max()<7e-4
    attribution = pd.read_csv(obs/"oracle_windows.csv.gz")
    assert len(attribution)==414*4*3*2
    assert np.allclose(attribution.reference_mse-attribution.signed_mse,attribution.net,
                       rtol=5e-5,atol=3e-8)
    assert_active_query_is_irrelevant_for_queryless()
    print(f"Verified {len(raw)} and {len(reduced)} physical cases with four scored leads each, "
          f"{len(attribution)} utility decompositions and {len(trace)} live issues.")


if __name__=="__main__":
    main()
