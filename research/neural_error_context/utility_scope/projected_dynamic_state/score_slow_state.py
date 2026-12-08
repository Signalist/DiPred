"""Compare the additional slow component with the high-pass-only field state."""

import argparse
from pathlib import Path

import pandas as pd

from block_data import HERE
from fit_block_state import SEEDS
from fit_phase import save, trusted
from fit_slow_parallel_motion import CONTROL as MOTION_CONTROL, OUT as MOTION
from fit_slow_query_control import CONTROL, OUT as QUERY
from fit_slow_state import OUT as FIT
from kinematics_data import digest
from score_block_state import actions, figures, read, stats
from slow_state import SLOW_ARMS

OUT = HERE/"slow_score"
DISPLAY = {"native":"Native DiPred","strict_history":"Strict history","constant_blend":"Frozen blend",
           "signed_selector":"Signed selector","projected_temporal_smooth":"Projected smoothing",
           "signed_recurrent":"High-pass signed recurrence","slow_signed_recurrent":"Slow + fast signed recurrence",
           "slow_signed_parallel":"Slow + fast signed parallel","slow_motion_recurrent":"Slow + fast motion recurrence",
           CONTROL:"Slow + fast history-query parallel",MOTION_CONTROL:"Slow + fast motion parallel"}


def run(seeds,out):
    out.mkdir(exist_ok=True)
    fast,refs,identity = read(seeds)
    raw,terms,prior = [fast],[],{}
    all_controls = {k:{} for k in (CONTROL,MOTION_CONTROL)}
    has_query = all((QUERY/str(seed)/"receipt.json").exists() for seed in seeds)
    for seed in seeds:
        folder = FIT/str(seed)
        for arm in SLOW_ARMS:
            pred,part = (f"{arm}_{label}.csv.gz" for label in ("physical_leads","components"))
            for part_name in (pred,part):
                trusted(folder,part_name)
            raw.append(pd.read_csv(folder/pred,low_memory=False))
            terms.append(pd.read_csv(folder/part,low_memory=False))
        prior[seed] = digest(folder/"receipt.json")
        for name,root in ((CONTROL,QUERY),(MOTION_CONTROL,MOTION)):
            if name==CONTROL and not has_query:
                continue
            if not all((root/str(j)/"receipt.json").exists() for j in seeds):
                continue
            f = root/str(seed)
            trusted(f,"physical_leads.csv.gz")
            raw.append(pd.read_csv(f/"physical_leads.csv.gz",low_memory=False))
            all_controls[name][seed] = digest(f/"receipt.json")
    raw = pd.concat(raw,ignore_index=True)
    ds = stats(raw,refs,out,tuple(raw.arm.unique()))
    actions(raw,refs,out)
    values = pd.concat(terms,ignore_index=True)
    dims = ["domain","panel","arm","checkpoint"]
    measures = ["slow_alignment","slow_energy","fast_alignment","fast_energy","physical_gain"]
    files = values.groupby([*dims,"file"])[[*measures,"anchor"]].mean().groupby(level=dims).mean()
    pp = 100*files[measures].div(files.anchor,axis=0)
    pp = pp.assign(slow_gain=pp.slow_alignment-pp.slow_energy,fast_gain=pp.fast_alignment-pp.fast_energy)
    pp.reset_index().to_csv(out/"components.csv",index=False)
    figures(raw,refs,out,DISPLAY)
    save(out,code={f:digest(HERE/f) for f in (Path(__file__).name,"score_block_state.py")},
         fast=identity,slow=prior,controls=all_controls,seeds=seeds,new_native_denoises=0,new_confirmation_opened=0)
    rows = ds.query('seed=="mean_seed" and checkpoint==480 and metric=="mse" and domain!="source"')
    print(rows[rows.arm.isin(SLOW_ARMS)&rows.reference.isin(("constant_blend","signed_recurrent","signed_selector",
          "slow_signed_parallel","slow_motion_recurrent","strict_history",CONTROL,MOTION_CONTROL))][
          ["domain","panel","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=[42])
    cli.add_argument("--output",type=Path,default=OUT)
    a = cli.parse_args()
    run(a.seeds,a.output)
