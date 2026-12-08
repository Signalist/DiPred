"""Complete the equal-presentation, 120-distinct-window source dose."""

from coverage_design import HERE, OUT as REGISTERED

import argparse

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from context_data import load_groups
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, training, trusted
from fit_regime_coverage import (STATE_ARMS, STAGES, activity_draws, coarse_blend, load_source_model,
                                 measured_slots, moments, predict_blend)
from kinematics_data import digest
from phase_corrector import predict
from strict_motion import motion_only


def plan(src,seed):
    trusted(REGISTERED,"within_file_activity.csv")
    source = pd.read_csv(REGISTERED/"within_file_activity.csv")
    high,_ = activity_draws(source,measured_slots(src,STAGES[-1],seed),seed)
    thermal = src[src.domain.eq("rayleigh_benard") & src.panel.eq("canonical")]
    members = thermal.groupby(["file","origin"]).indices
    offsets = thermal.index.to_numpy()
    data = {}
    rng = np.random.default_rng(seed+725105)
    for t in source.itertuples():
        q = offsets[members[t.file,t.origin]]
        assert len(q)==3 and {t.case_a,t.case_b}<=set(q)
        data[t.case_a] = rng.permutation(q)
    visits = {}
    result = high.copy()
    for i,j in np.ndindex(high[:,4:].shape):
        a = int(high[i,j+4])
        prior = visits.get(a,0)
        result[i,j+4] = data[a][prior%3]
        visits[a] = prior+1
    actual,base = src.iloc[result[:,4:].flatten()],src.iloc[high[:,4:].flatten()]
    assert np.array_equal(actual[["file","origin"]],base[["file","origin"]])
    assert len(np.unique(result[:,4:]))==120
    return result


def run(seed):
    (src,bank),held,fixed,identities = load_groups(with_shear=True)
    out = HERE/f"dose_120_{seed}"
    out.mkdir(exist_ok=True)
    draw = plan(src,seed)
    pd.DataFrame(draw).stack().reset_index(name="source_index").to_csv(out/"draws.csv.gz",index=False,compression=GZIP)
    anchor = fixed["anchor"]
    p = motion_only(bank,src,anchor)
    y = bank["y"].cuda()
    weights = y.new_tensor([fixed["fixed_risk"][d] for d in src.domain])
    g,b = moments(bank,anchor,weights)
    spec = out/"definition.json"
    write(spec,dict(data=identities,anchor=anchor,seed=seed,distinct_thermal=120,
         protocol=digest(HERE/"ACTIVITY_DOSE.md"),code=digest(HERE/"activity_dose.py"),
         source=digest(REGISTERED/"receipt.json"),draws=digest(out/"draws.csv.gz")))
    ready = [(r,v,motion_only(v,r,anchor)) for r,v in held]
    raw,trained = [],{}
    for arm in STATE_ARMS:
        folder = out/arm
        training(folder,p,y,weights,draw,arm,seed,digest(spec),STAGES)
        trained[arm] = digest(folder/"receipt.json")
        for ck in STAGES:
            net = load_source_model(folder,p.shared.shape[1],ck)
            for row,v,pack in ready:
                prediction = predict(net,pack,arm).cpu()
                meta = row.assign(experiment="activity_mix",side="full_120")
                output_rows(raw,meta,arm,ck,seed,prediction,v["y"],v[anchor])
        print(f"120-window dose seed {seed}/{arm}: {len(draw)} updates",flush=True)
    for ck in STAGES:
        coeff = coarse_blend(g,b,draw,ck)
        for row,v,pack in ready:
            prediction = predict_blend(v,anchor,coeff)
            meta = row.assign(experiment="activity_mix",side="full_120")
            output_rows(raw,meta,"batch_blend",ck,seed,prediction,v["y"],v[anchor])
    pd.DataFrame(raw).to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(out,definition=digest(spec),fits=trained,updates=2*len(draw),new_native_denoises=0,
         new_confirmation_opened=0)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    a = p.parse_args()
    setup()
    run(a.seed)
