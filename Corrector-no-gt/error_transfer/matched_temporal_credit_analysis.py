"""Estimate factorial closed-loop gains and the after-effects of a single-window intervention."""
import numpy as np
import pandas as pd

from .matched_temporal_credit import MODES, PULSES, R, TAG, TAIL
from .parent_innovation_denoising_score import gain_difference


def factorial(data):
    out = []
    for (lo,hi),period in data.groupby(["lo","hi"]):
        for seed in [*sorted(period.seed.unique()),"combined"]:
            rows = period if seed=="combined" else period[period.seed.eq(seed)]
            m = rows.groupby(["condition","file","arm"]).mse.mean().unstack("arm")
            contrasts = {
                "mean_only": m.simple-m.full_mean,
                "wave_only": m.simple-m.full_wave,
                "whole": m.simple-m.full,
                "interaction": m.full_mean+m.full_wave-m.simple-m.full,
            }
            for mechanism, contrast in contrasts.items():
                f = m.assign(candidate=contrast,control=0,field_energy=m.simple)
                out.append(dict(seed=seed,lo=lo,hi=hi,contrast=mechanism,
                                **gain_difference(f,"candidate","control")))
    table = pd.DataFrame(out)
    table.to_csv(R/f"{TAG}_factorial.csv",index=False)
    print(table.query('seed=="combined" and lo==21 and hi==200').round(4).to_string(index=False),flush=True)


def aftereffects(data):
    for (seed,role),group in data.groupby(["seed","role"]):
        n = 24 if role=="dev" else 46
        counts = group.groupby(["pulse_at","lag","arm"]).size()
        assert len(counts)==len(PULSES)*(TAIL+1)*(len(MODES)+1) and counts.eq(n).all()
    assert not data.duplicated(["seed","role","file","origin","pulse_at","lag","arm"]).any()
    temporal = data[data.lag.eq(0)&data.arm.isin(["full_mean","reversed","opposite"])]
    assert temporal.shift_dc.max()<1.e-12
    unchanged = data[data.arm.eq("noop")]
    assert unchanged[unchanged.lag.eq(0)].shift_power.eq(0).all()
    keys = ["seed","role","file","origin","pulse_at","lag"]
    immediate = data[data.lag.eq(0)].pivot(index=keys,columns="arm",values="mse")
    # On the common release the mean and mean-free changes are orthogonal.
    interaction = immediate.full_mean+immediate.full_wave-immediate.simple-immediate.full
    assert interaction.abs().max()<1.e-8
    full = data[data.arm.eq("full")][keys+["mse"]]
    no_op = unchanged.merge(full,on=keys,suffixes=("","_ref"),validate="one_to_one")
    assert no_op.shift_power.max()<1.e-8
    identity = no_op.groupby(["seed","role"])[["shift_power","mse","mse_ref"]]
    proof = identity.max().reset_index().drop(columns=["mse","mse_ref"]).rename(columns={"shift_power":"max_shift_power"})
    proof.to_csv(R/f"{TAG}_noop_audit.csv",index=False)

    results = []
    comparisons = (("full","full_mean"),("full","reversed"),("full","opposite"),
                   ("full_wave","simple"),("full_mean","simple"),("full","simple"))
    for role,base in data.groupby("role"):
        for when in [*PULSES,"all"]:
            time = base if when=="all" else base[base.pulse_at.eq(when)]
            for scope,period in [("immediate",time[time.lag.eq(0)]),("next",time[time.lag.eq(1)]),
                                 ("later",time[time.lag.ge(2)]),("all_children",time[time.lag.ge(1)])]:
                for seed in [*sorted(period.seed.unique()),"combined"]:
                    rows = period if seed=="combined" else period[period.seed.eq(seed)]
                    values = rows.groupby(["condition","file","arm"]).mse.mean().unstack("arm")
                    for candidate,control in comparisons:
                        f = (-values).assign(field_energy=values[control])
                        results.append(dict(role=role,pulse_at=when,scope=scope,seed=seed,candidate=candidate,control=control,
                                            **gain_difference(f,candidate,control)))
    summary = pd.DataFrame(results)
    summary.to_csv(R/f"{TAG}_pulse_paired.csv",index=False)
    print(summary.query('role=="dev" and pulse_at=="all" and seed=="combined"').round(3).to_string(index=False),
          flush=True)


if __name__=="__main__":
    factorial(pd.read_csv(R/f"{TAG}_closed_files.csv.gz"))
    aftereffects(pd.read_csv(R/f"{TAG}_pulse_files.csv.gz"))
