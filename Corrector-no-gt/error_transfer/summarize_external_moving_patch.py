"""Resample the 16 external Reynolds groups, each represented by one physical file."""
import argparse
import json

import numpy as np
import pandas as pd

from flow import sha
from .frozen_moving_patch import SEEDS
from .frozen_moving_patch_external import TAG
from .moving_patch_state import COMPARISONS
from .score_patch_tracking import METRICS
from .score_signed_field import PERIODS
from .train_signed_field import R


def run(tag=TAG,comparisons=COMPARISONS):
    verify=json.loads((R/(tag+"_verification.json")).read_text())["results"]
    rows=[]
    for seed in SEEDS:
        path=R/f"{tag}_{seed}_windows.csv.gz"
        assert sha(path)==verify[path.name]["sha256"]
        rows.append(pd.read_csv(path))
    data=pd.concat(rows,ignore_index=True)
    output=[]
    for lo,hi in PERIODS:
        if hi > data.t.max() + 20:
            continue
        view=data[(data.t>=lo-1)&(data.t<hi)]
        assert view.t.max()==hi-20
        for metric in METRICS:
            matrix=view.groupby(["condition","file","seed","arm"])[metric].mean().unstack()
            assert len(matrix)==len(SEEDS)*16 and matrix.notna().all().all()
            per_file=matrix.groupby(level=[0,1]).mean()
            assert per_file.index.get_level_values("condition").is_unique
            choice=np.random.default_rng(679).integers(len(per_file),size=(10000,len(per_file)))
            means=per_file.mean()
            resampled=per_file.to_numpy()[choice].mean(axis=1)
            simulated=pd.DataFrame(resampled,columns=per_file.columns)
            for candidate,control in comparisons:
                gain=100*(1-means[candidate]/means[control])
                samples=100*(1-simulated[candidate]/simulated[control])
                low,high=np.quantile(samples,[.025,.975])
                output.append(dict(dataset="external_archive",panel=data.panel.iloc[0],lo=lo,hi=hi,metric=metric,
                                   arm=candidate,control=control,value=means[candidate],reference=means[control],
                                   seeds=len(SEEDS),delta_pct=gain,p025=low,p975=high,files=len(per_file),
                                   better=(per_file[candidate]<per_file[control]).sum(),
                                   bootstrap_unit="Re/file"))
    table=pd.DataFrame(output)
    table.to_csv(R/(tag+"_42_7_across_re_paired.csv"),index=False)
    print(table.query('metric=="mse" and lo==21 and hi==200').round(4).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rate",action="store_true")
    if parser.parse_args().rate:
        from .frozen_patch_rate_state import ARMS,COMPARISONS,EXT_ARMS,TAG
        run(TAG+"_external",tuple(c for c in COMPARISONS if c[1] in (*EXT_ARMS,*ARMS)))
    else:
        run()
