"""Verify target-separated path issuance and plot all issued leads."""

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from differential_data import Support
from field_data import development
from fit_dynamic import setup
from fit_phase import trusted
from innovation_assay import measures
from innovation_packets import numeric_inputs
from stage_refinement_fields import filestamp

from issue_path import issue
from path_model import MODES


HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
spec=spec_from_file_location("path_plot_common",HERE.parent/"native_reference_access"/"plot_and_verify.py")
assert spec is not None and spec.loader is not None
charts=module_from_spec(spec)
spec.loader.exec_module(charts)


def run():
    trusted(OUT,"leads.csv.gz")
    raw=pd.read_csv(OUT/"leads.csv.gz")
    charts.ARMS.update(native_path=("Native path","#c1701c"),history_path=("History path","#1d9169"),
                       shifted_path=("Spatially shifted path","#9c66ac"),parallel_path=("Parallel path","#c04e57"))
    charts.figures(raw,OUT/"figures",("native","frozen_spatial","mixed_w16","native_path",
                                     "history_path","shifted_path","parallel_path"))
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    packet=dict(development(Support()))["strong"]
    archived,meta,_=numeric_inputs()
    fields=(archived["x"],packet["references"]["frozen_history_spatial"],
            packet["references"]["frozen_spatial"],packet["references"]["native"])
    matches={}
    k=["file","group","origin","rate","boundary"]
    assert meta[k].equals(packet["meta"][k])
    for arm in MODES:
        largest=0.
        for group,rows in meta.groupby("group"):
            ix=rows.index.to_numpy()
            q=dict(zip(("observed","history","reference","native"),(x[ix] for x in fields)))
            q.update(rate=rows.rate.to_numpy())
            path=OUT/str(int(group))/arm
            trusted(path,"step384.pt")
            pred=issue(path/"step384.pt",arm,q).cpu()
            b=q["reference"]
            y=packet["truth"][ix].cpu()
            values=measures(y,pred,torch.ones_like(y[:,:1]),b,pred-b)["mse"].numpy()
            block=raw[raw.arm.eq(arm)&raw.group.eq(group)&raw.checkpoint.eq(384)]
            for j,(_,r) in enumerate(rows.iterrows()):
                f=block[block.file.eq(r.file)&block.origin.eq(r.origin)&block.rate.eq(r.rate)&block.boundary.eq(r.boundary)]
                f=f.sort_values("lead")
                assert f.lead.tolist()==list(range(1,21))
                np.testing.assert_allclose(f.mse,values[j],rtol=7e-6,atol=1e-9)
                largest=max(largest,float(np.max(np.abs(f.mse.to_numpy()-values[j]))))
        matches[arm]=largest
    info=dict(code=filestamp(__file__),issue_code=filestamp(HERE/"issue_path.py"),windows=len(meta),leads=20,
              passed_products=charts.verified_products(OUT),standalone_mse_max_error=matches,
              new_confirmation_opened=0,new_native_denoises=0)
    (HERE/"verification.json").write_text(json.dumps(info,indent=2,sort_keys=True)+"\n")
    print(json.dumps(info,indent=2,sort_keys=True),flush=True)


if __name__=="__main__":
    run()
