"""Measure overlap of source activity strata under observation-only matching."""

from coverage_design import HERE

import json

import numpy as np
import pandas as pd

from fit_phase import GZIP, save
from kinematics_data import digest

REG = HERE.parent/"activity_transitions"/"registered"
OUT = HERE/"activity_overlap"
CAPS = (4,8,12,16,24,40,64,160)
GAPS = (.10,.20,.35,.47)
EPSILON = 1e-12


def candidates(p,threshold):
    output = []
    for (file,member),rows in p.groupby(["file","member"]):
        transition = rows[rows.change.ge(threshold["transition"])]
        stable = rows[rows.change.le(threshold["stable"])]
        if transition.empty or stable.empty:
            continue
        a = transition.merge(stable,how="cross",suffixes=("_transition","_stable"))
        a = a.assign(file=file,member=member,
                origin_gap=lambda r:abs(r.origin_transition-r.origin_stable),
                late_gap=lambda r:abs(np.log((r.late_transition+EPSILON)/(r.late_stable+EPSILON))),
                dt_gap=lambda r:abs(np.log(r.dt_transition/r.dt_stable)),
                span_gap=lambda r:abs((r.last_target_at_transition-r.observed_at_transition)-
                                      (r.last_target_at_stable-r.observed_at_stable)))
        output.append(a[["file","member","origin_transition","origin_stable","origin_gap","late_gap",
                         "dt_gap","span_gap","change_transition","change_stable"]])
    return pd.concat(output,ignore_index=True)


def run():
    OUT.mkdir(exist_ok=True)
    receipt = json.loads((REG/"receipt.json").read_text())
    registered = pd.read_csv(REG/"candidates.csv.gz")
    src = registered[registered.phase.eq("fit") & registered.domain.eq("rayleigh_benard")]
    pairs = candidates(src,receipt["thresholds"]["rayleigh_benard"])
    assert pairs.origin_gap.gt(0).all()
    eligible = pairs[pairs.dt_gap.le(np.log(1.005)) & pairs.span_gap.le(.05)]
    stats = []
    for cap in CAPS:
        for motion in GAPS:
            q = eligible[eligible.origin_gap.le(cap) & eligible.late_gap.le(motion)]
            distinct = q.drop_duplicates(["file","member"])
            stats.append(dict(max_origin_gap=cap,max_log_late_gap=motion,eligible_pairs=len(q),
                              files=q.file.nunique(),member_slots=len(distinct)))
    pd.DataFrame(stats).to_csv(OUT/"support.csv",index=False)
    eligible.sort_values(["origin_gap","late_gap","span_gap"]).to_csv(OUT/"eligible_pairs.csv.gz",index=False,
                                                                          compression=GZIP)
    save(OUT,code=digest(HERE/"audit_activity_support.py"),candidate_observations=digest(REG/"candidates.csv.gz"),
         thresholds=digest(REG/"receipt.json"),original_files=src.file.nunique(),source_pairs=len(pairs),
         new_native_denoises=0,new_confirmation_opened=0,velocity_read=False)


if __name__=="__main__":
    run()
