"""Repeat activity training with registered pairs matched on late motion."""

from coverage_design import HERE, clocks, regime

import argparse

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from context_data import load_groups
from fit_crossfit import final_pair
from fit_dynamic import setup
from fit_parity import parity_pack, replay_model
from fit_phase import GZIP, output_rows, save, training
from fit_regime_coverage import (PARITY, REFERENCES, STAGES, STATE_ARMS, activity_draws, coarse_blend,
                                 load_source_model, measured_slots, moments, predict_blend)
from kinematics_data import digest
from phase_corrector import predict
from strict_motion import motion_only


def activity_table(src):
    r = src[src.phase.eq("fit") & src.domain.eq("rayleigh_benard") & src.panel.eq("activity")].copy()
    assert set(r.stratum)=={"stable","transition"}
    r = regime(r)
    r = r.join(clocks(r))
    r["source_index"] = r.index
    fields = ["source_index","origin","change","physical_horizon","late","late_gap","input_sha256"]
    q = r.pivot(index=["file","member","pair"],columns="stratum",values=fields).reset_index()
    assert q.notna().all().all()
    result = pd.DataFrame(dict(file=q["file"],case_a=q[("source_index","transition")].astype(int),
        case_b=q[("source_index","stable")].astype(int),pair=q["pair"],member=q["member"],
        late_gap=q[("late_gap","transition")],change_a=q[("change","transition")],
        change_b=q[("change","stable")],origin_a=q[("origin","transition")],origin_b=q[("origin","stable")],
        horizon_a=q[("physical_horizon","transition")],horizon_b=q[("physical_horizon","stable")],
        hash_a=q[("input_sha256","transition")],hash_b=q[("input_sha256","stable")]))
    assert len(result)==14 and result.file.nunique()==8
    assert (result.change_a>result.change_b).all()
    assert (result.origin_a!=result.origin_b).all()
    return result


def run(seed):
    (src,x),held,fixed,identity = load_groups(with_shear=True)
    out = HERE/f"matched_activity_{seed}"
    out.mkdir(exist_ok=True)
    table = activity_table(src)
    table.to_csv(out/"pairs.csv",index=False)
    draw = activity_draws(table,measured_slots(src,STAGES[-1],seed),seed)
    sample,columns = [],("step","slot","source_index")
    for side,a in zip(("high","low"),draw):
        sample.append(pd.DataFrame(a).stack().reset_index().set_axis(columns,axis=1).assign(side=side))
    pd.concat(sample,ignore_index=True).to_csv(out/"draws.csv.gz",index=False,compression=GZIP)
    names = src.file.to_numpy()
    members = src.member.to_numpy()
    assert np.array_equal(names[draw[0]],names[draw[1]]) and np.array_equal(members[draw[0]],members[draw[1]])
    anchor = fixed["anchor"]
    p = motion_only(x,src,anchor)
    y = x["y"].cuda()
    weight = y.new_tensor([fixed["fixed_risk"][k] for k in src.domain])
    gram,dot = moments(x,anchor,weight)
    spec = out/"definition.json"
    write(spec,dict(data=identity,anchor=anchor,seed=seed,
       pairs=digest(out/"pairs.csv"),draws=digest(out/"draws.csv.gz"),
       protocol=digest(HERE/"MATCHED_ACTIVITY.md"),code=digest(HERE/"fit_matched_activity.py")))
    raw,ref,cache,archive = [],[],[],{}
    for rows,v in held:
        pack = motion_only(v,rows,anchor)
        r,s = final_pair(pack,42)
        pp,_ = replay_model(PARITY,parity_pack(rows,v,anchor),"odd_aligned",480)
        native = {k:v[k] for k in REFERENCES}
        for n,value in {**native,"frozen_point":v[anchor],"prior_aligned":r,
                        "prior_motion":s,"prior_odd":pp}.items():
            output_rows(ref,rows,n,0,seed,value,v["y"],v[anchor])
        cache.append((rows,v,pack))
    for side,a in zip(("high","low"),draw):
        folder = out/side
        folder.mkdir(exist_ok=True)
        for arm in STATE_ARMS:
            trained = folder/arm
            training(trained,p,y,weight,a,arm,seed,digest(spec),STAGES)
            archive[f"{side}/{arm}"] = digest(trained/"receipt.json")
            for t in STAGES:
                m = load_source_model(trained,p.shared.shape[1],t)
                for rows,v,pack in cache:
                    value = predict(m,pack,arm).cpu()
                    meta = rows.assign(experiment="activity",side=side)
                    output_rows(raw,meta,arm,t,seed,value,v["y"],v[anchor])
            print(f"matched activity, seed {seed}, {side}/{arm}: {len(a)} updates",flush=True)
        for stage in STAGES:
            coeff = coarse_blend(gram,dot,a,stage)
            for rows,v,pack in cache:
                value = predict_blend(v,anchor,coeff)
                output_rows(raw,rows.assign(experiment="activity",side=side),"batch_blend",
                            stage,seed,value,v["y"],v[anchor])
    pd.DataFrame(ref).to_csv(out/"references.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(raw).to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(out,definition=digest(spec),fits=archive,updates=4*STAGES[-1],new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    args = p.parse_args()
    setup()
    run(args.seed)
