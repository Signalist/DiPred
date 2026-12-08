"""Additional equal-parameter controls prompted by the calibration screen."""
import sys

import pandas as pd
import torch
from reliability.backbone import configure
from .conditional import Conditional,fit_conditional,measure
from .data import OUT,panel,simple
from .screen import MODELS
from .spectral import moments,fit_conv,partition,physical_mse


@torch.no_grad()
def run(seed):
    spec=simple(seed);fit=panel("fit");val=panel("calibration")
    groups=partition("shell","cuda")
    rows=[]
    for name in ("envelope","orderless"):
        ck=fit_conditional(fit,spec,name,groups)
        torch.save(ck,MODELS/f"{name}-{seed}.pt")
        rows.append(dict(name=name,parameters=2*ck["w"].numel(),mse=measure(Conditional(ck),val,spec)))
    ck=fit_conv(moments(fit,spec),width=(5,8))
    torch.save(ck,MODELS/f"conv40-{seed}.pt")
    rows.append(dict(name="conv40",parameters=ck["kernel"].numel(),mse=physical_mse(moments(val,spec),ck)))
    pd.DataFrame(rows).to_csv(OUT/f"controls-{seed}.csv",index=False)
    print(rows,flush=True)


if __name__=="__main__":
    configure()
    for seed in map(int,sys.argv[1:]): run(seed)
