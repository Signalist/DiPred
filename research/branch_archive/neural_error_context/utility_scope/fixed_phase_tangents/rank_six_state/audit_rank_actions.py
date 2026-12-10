"""Partition the fitted direction's utility into alignment, energy and offline ray ceilings."""

import numpy as np
import pandas as pd

from fit_phase import save, trusted
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

from run_rank_state import OUT


def ray(columns):
    dot=columns.alignment
    energy=columns.energy
    scalar=(dot/energy.where(energy>1e-20)).fillna(0)
    actual=columns["base"]-2*dot+energy
    np.testing.assert_allclose(columns.mse,actual,rtol=8e-6,atol=8e-9)
    positive=scalar.clip(0,1)
    signed=scalar.clip(-1,1)
    return columns.assign(shrink_only=columns["base"]-2*positive*dot+positive**2*energy,
                          sign_or_shrink=columns["base"]-2*signed*dot+signed**2*energy,
                          positive_alignment=dot.gt(0).astype(float))


def run():
    frames=[]
    for f in sorted(OUT.glob("fits/*/*/leads.csv.gz"))+sorted(OUT.glob("transfer/*/score/leads.csv.gz")):
        trusted(f.parent,f.name)
        frames.append(pd.read_csv(f))
    p=pd.concat(frames,ignore_index=True)
    p=p[~p.arm.eq("frozen")].copy()
    by_window=["scope","checkpoint","group","file","origin","rate","seed","arm"]
    required=("mse","base","alignment","energy")
    out=[]
    for scope,g in p.groupby("scope"):
        for step,q in g.groupby("checkpoint"):
            # One scalar for the entire issued window and the separate per-lead envelope.
            per_win=ray(q.groupby(by_window)[list(required)].mean().reset_index())
            options=[("one_for_window",per_win),("one_per_lead",ray(q)),("first_lead",ray(q[q.lead.eq(1)]))]
            for style,l in options:
                grouped=files(l,["arm"],(*required,"shrink_only","sign_or_shrink","positive_alignment"))
                for arm,d in grouped.groupby(level="arm"):
                    r=d[["alignment","energy","base","positive_alignment"]].mean()
                    for variant in ("mse","shrink_only","sign_or_shrink"):
                        out.append(dict(scope=scope,checkpoint=step,scaling=style,arm=arm,scored=variant,
                                        energy_pct=100*r.energy/r["base"],twice_alignment_pct=200*r.alignment/r["base"],
                                        fraction_positive_alignment=r.positive_alignment,**boot(d[[variant,"base"]],gain)))
    dest=OUT/"action_audit"
    dest.mkdir(exist_ok=True)
    z=pd.DataFrame(out)
    z.to_csv(dest/"paired.csv",index=False)
    save(dest,code=filestamp(__file__),future_labels_used_for_offline_only=True,new_native_denoises=0,
         new_confirmation_opened=0)
    ticker=z.query('arm=="signed_recurrent1" and checkpoint==192 and scaling!="first_lead"')
    print(ticker[["scope","scaling","scored","energy_pct","twice_alignment_pct","effect_pct"]].round(6).to_string(index=False))


if __name__=="__main__":
    run()
