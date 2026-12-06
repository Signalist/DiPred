"""Paired-file effect of changing only the fit-time frozen reference."""

from pathlib import Path

import pandas as pd

from kinematics_data import digest
from motion_controls import SEEDS
from run_innovations import HERE, RUNS, read_json, write
from score_innovations import METRICS,boot,gain

KEY = ["panel","rate","group","file","arm","checkpoint","seed"]


def main():
    prior = HERE/"results"
    exposed = HERE/"full_fit_results"
    out=HERE/"exposure"
    out.mkdir(exist_ok=True)
    pin={}
    for label,folder in (("out_of_fold",prior),("full_fit",exposed)):
        receipt=read_json(folder/"receipt.json")
        assert digest(folder/"files.csv")==receipt["products"]["files.csv"]
        pin[label]=digest(folder/"receipt.json")
    a = pd.read_csv(prior/"files.csv").set_index(KEY)
    b = pd.read_csv(exposed/"files.csv").set_index(KEY)
    joint=b[list(METRICS)].join(a[list(METRICS)],rsuffix="_out_of_fold",how="inner",validate="one_to_one")
    assert len(joint)==len(a)==len(b)
    out_rows=[]
    for (panel,rate,arm,step),part in joint.reset_index().groupby(["panel","rate","arm","checkpoint"]):
        for seed in (0,*SEEDS):
            active=part if seed==0 else part.loc[part.seed.eq(seed)]
            for m in METRICS:
                f=active.groupby(["group","file"])[[m,m+"_out_of_fold"]].mean()
                if f.iloc[:,1].gt(0).all():
                    stats=boot(f,gain)
                    out_rows.append(dict(panel=panel,rate=rate,arm=arm,checkpoint=step,
                                         seed=seed,metric=m,**stats))
    path=out/"paired.csv"
    pd.DataFrame(out_rows).to_csv(path,index=False)
    write(out/"receipt.json",dict(code=digest(Path(__file__)),inputs=pin,paired=digest(path),
         same_fit_schedule_and_scale_by_seed={str(s):digest(RUNS/f"in_fit_{s}"/"exposure_receipt.json") for s in SEEDS},
         independent_confirmation_opened=0,new_native_denoises=0))
    print(len(out_rows),"matched exposure comparisons",flush=True)


if __name__=="__main__":
    main()
