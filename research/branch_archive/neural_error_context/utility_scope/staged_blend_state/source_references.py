"""Issue the released empirical and FFORMA history libraries on the same source windows."""

from pathlib import Path

import pandas as pd
import torch

from blend_data import HERE, load_issued
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save
from issued import Library, source_id
from kinematics_data import digest

OUT=HERE/"source_references"


@torch.inference_mode()
def run():
    setup()
    rows,raw,source=load_issued("source")
    library=Library(history=True)
    checks=("fforma6","empirical","persistence","past_mean")
    values={name:[] for name in checks}
    for pack in raw["x"].split(12):
        x=pack.cuda()
        issued=library(x)
        result=(issued[:,:,0],issued[:,:,1],x[:,:,-1:].expand_as(x),x.mean(2,True).expand_as(x))
        for name,p in zip(checks,result):
            values[name].append(p.cpu())
    raw_rows=[]
    reference=.5*(raw["h"]+raw["n"])
    for name,book in values.items():
        point=torch.cat(book)
        assert point.shape==raw["y"].shape and point.isfinite().all()
        output_rows(raw_rows,rows,name,480,42,point,raw["y"],reference)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(raw_rows).to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(OUT,code=digest(Path(__file__)),source=source,history_library=source_id("sim_fit"),
        recipes=list(checks),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
