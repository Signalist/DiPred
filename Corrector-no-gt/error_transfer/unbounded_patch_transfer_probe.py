"""Check the range change on the same external archive that exposed the original limit."""
import argparse
import copy
import json

import numpy as np
import pandas as pd

from flow import CHECKPOINT,Native,sha
from .frozen_gated_patch_external import TAG as BOUNDED_TAG
from .frozen_moving_patch_external import Archive
from .score_patch_tracking import tracking_metrics
from .score_signed_field import evaluate
from .train_signed_field import R,load as load_model
from .unbounded_patch_state import ARMS,UnboundedPatchState,paths

TAG="unbounded_patch_transfer_probe"


def compare(seed):
    archive=Archive()
    native=Native()
    active={arm:load_model(arm,seed,UnboundedPatchState,paths) for arm in ARMS}
    restored=copy.deepcopy(active["free_spatial"][0])
    restored.cell.bound=True
    active["free_reclipped"]=(restored,active["free_spatial"][1])
    measures=tracking_metrics(active["free_spatial"][0].basis)
    observations=[]
    for arm,(net,_) in active.items():
        rows=[evaluate(native,net,archive,[row],200,arm,extra_metrics=measures) for row in archive.rows]
        observations.append(pd.concat(rows,ignore_index=True))
        print(seed,arm,len(rows),flush=True)
    file=R/f"{BOUNDED_TAG}_{seed}_windows.csv.gz"
    baseline=json.loads((R/f"{BOUNDED_TAG}_verification.json").read_text())["results"][file.name]
    assert baseline["sha256"]==sha(file)
    frozen=pd.read_csv(file)
    previous=frozen.query('t<200 and arm in ["spatial","instant","point","simple","wide_simple","moving","no_corrector"]')
    previous=previous.assign(arm=previous.arm.replace({"spatial":"bounded_spatial","instant":"bounded_instant"}))
    frames=pd.concat([*observations,previous],ignore_index=True).assign(seed=seed)
    frames.to_csv(R/f"{TAG}_{seed}_windows.csv.gz",index=False)
    verify=dict(seed=seed,backbone=sha(CHECKPOINT),source_reference=baseline["sha256"],new_calls=len(active)*len(archive.rows)*10*4,
                weights={arm:ledger["weight"] for arm,(_,ledger) in active.items()})
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(verify,indent=2)+"\n")
    summary([seed])


def summary(seeds):
    indices=["condition","file","origin","t","arm"]
    tables=[pd.read_csv(R/f"{TAG}_{seed}_windows.csv.gz").assign(seed=seed).set_index(indices).sort_index() for seed in seeds]
    assert all(tables[0].index.equals(x.index) for x in tables[1:])
    frames=pd.concat(tables).reset_index()
    result=[]
    comparisons=(("free_spatial","bounded_spatial"),("free_instant","bounded_instant"),
                 ("free_spatial","free_instant"),("free_spatial","moving"),("free_spatial","simple"),
                 ("free_spatial","free_reclipped"))
    for name,lo,hi in (("first",0,20),("second",20,40),("main",20,200),("tail",160,200)):
        view=frames[(frames.t>=lo)&(frames.t<hi)]
        full=view.groupby(["condition","file","arm"]).mse.mean().unstack().mean()
        for metric in ("mse","within","mean_field","lag4","projected_lag4"):
            vals=view.groupby(["condition","file","arm"])[metric].mean().unstack()
            assert len(vals)==16 and vals.index.get_level_values(0).is_unique
            idx=np.random.default_rng(679).integers(len(vals),size=(10000,len(vals)))
            samples=pd.DataFrame(vals.to_numpy()[idx].mean(axis=1),columns=vals.columns)
            means=vals.mean()
            for arm,control in comparisons:
                lo_q,hi_q=np.quantile(100*(1.-samples[arm]/samples[control]),[0.025,0.975])
                result.append(dict(period=name,metric=metric,arm=arm,control=control,
                                   gain_pct=100*(1.-means[arm]/means[control]),p025=lo_q,p975=hi_q,
                                   pp_of_full_mse=100*(means[control]-means[arm])/full[control],
                                   better=(vals[arm]<vals[control]).sum(),files=len(vals),seeds=len(seeds)))
    out=pd.DataFrame(result)
    key="_".join(map(str,seeds))
    out.to_csv(R/f"{TAG}_{key}_paired.csv",index=False)
    print(out.query('period=="main"').round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--summary",type=int,nargs="+")
    args=parser.parse_args()
    if args.summary:
        summary(args.summary)
    else:
        compare(args.seed)
