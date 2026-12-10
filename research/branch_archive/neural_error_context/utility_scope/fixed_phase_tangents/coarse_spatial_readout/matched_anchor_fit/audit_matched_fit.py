"""Compare converged checkpoints on each fixed training subset and unchanged evaluation fold."""

import numpy as np
import pandas as pd
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import save, trusted
from stage_refinement_fields import filestamp

from field_data import development
from fit_anchor_match import OUT, STEPS, STRONG, WEAK, inputs, predict, risk


@torch.no_grad()
def run():
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    side=dict(development(Support()))
    m=side["strong"]["meta"]
    y=side["strong"]["truth"].cpu()
    rows=[]
    keys=("file","rate","origin","group")
    for p in sorted(OUT.glob("*/leads.csv.gz")):
        r=trusted(p.parent,p.name)
        g=r["held_group"]
        idx=np.flatnonzero(m.group.ne(g).to_numpy())
        assert len(idx)==r["source_windows"]
        table=m.iloc[idx][list(keys)]
        for arm,src in ((STRONG,"strong"),(WEAK,"midpoint")):
            f=inputs(side[src],idx)
            baseline=risk(f["base"].cpu()-y[idx])
            for step in STEPS:
                loc=p.parent/arm
                trusted(loc,f"step{step}.pt")
                d=torch.load(loc/f"step{step}.pt",map_location="cpu",weights_only=True)
                v,_=predict(f,d)
                rm=risk(v-y[idx])
                rows.append(table.assign(held_group=g,checkpoint=step,arm=arm,base=baseline.mean(1).numpy(),
                                         mse=rm.mean(1).numpy(),first=rm[:,0].numpy()))
    result=pd.concat(rows,ignore_index=True)
    path=OUT/"fixed_training_audit"
    path.mkdir(exist_ok=True)
    result.to_csv(path/"windows.csv",index=False)
    stats=result.groupby(["held_group","checkpoint","arm","file"])[["base","mse","first"]].mean()
    stats=stats.groupby(level=["held_group","checkpoint","arm"]).mean().reset_index()
    stats["train_gain_pct"]=100*(1-stats.mse/stats.base)
    stats.to_csv(path/"by_fold.csv",index=False)
    save(path,code=filestamp(__file__),checkpoint_refitting=False,new_native_denoises=0,new_confirmation_opened=0)
    print(stats.groupby(["checkpoint","arm"]).train_gain_pct.mean().to_string(),flush=True)


if __name__=="__main__":
    run()
