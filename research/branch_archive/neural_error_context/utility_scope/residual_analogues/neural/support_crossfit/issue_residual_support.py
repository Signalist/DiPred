"""Issue the auxiliary-supported DiPred correction with only a physical history."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
import torch

from fit_material import set_device
from fit_prefix_aux import HERE, OUT as AUX, load
from fit_residual_support import ARMS, BASE, OUT, STEPS, features, observed_errors
from issue_measured import Issue, restore
from kinematics_data import digest
from projected_phase import short_issues
from revision_data import load_roles
from revision_refs import compare_simple


class ObservedHelper:
    def __init__(self, model):
        self.model = model

    def forecasts(self, prefix):
        return self.model(prefix)[:, :, :4], None


def issue(arm, step):
    kind = ARMS[arm][1]
    runtime = Issue(kind)
    runtime.model = restore(arm, OUT, step)
    if arm != "fforma_signed":
        fit = json.loads((AUX/"receipt.json").read_text())
        runtime.aux = ObservedHelper(load(fit["frozen_development_fold"], fit["models"][fit["frozen_development_fold"]]))
    return runtime


@torch.inference_mode()
def audit():
    stamp=json.loads((OUT/"receipt.json").read_text())
    assert stamp["auxiliary_receipt"]==digest(AUX/"receipt.json") and stamp["code"]==digest(HERE/"fit_residual_support.py")
    for arm, rec in stamp["training"].items():
        for step, h in rec["weights"].items():
            assert h==digest(OUT/f"{arm}_{step}.pt")
    raw = pd.read_csv(OUT/"physical_leads.csv.gz")
    assert len(raw)==stamp["raw_physical_rows"]==86400
    identity=["panel","stratum","file","origin","shift","checkpoint","arm"]
    assert not raw.duplicated([*identity,"lead"]).any() and raw.groupby(identity).lead.nunique().eq(20).all()
    figs = sorted(OUT.glob("*.png"))
    assert len(figs)==8
    for p in figs:
        with Image.open(p) as fig:
            assert fig.width*2==fig.height*5
    arm="aux_held_signed"
    runtime=issue(arm,STEPS[-1])
    data,index,_=load_roles(("source_selection",),["x","y","native",BASE,"strong_state_history","empirical"])
    ids=index.loc[index["shift"].eq(4)].index[:3].to_numpy()
    data={k:v[ids] for k,v in data.items()}
    compare_simple(data)
    support=observed_errors(data["x"],runtime.aux.model)
    assert torch.equal(support,short_issues(data["x"],runtime.aux))
    packed=features(data,dict(aux_held=support),arm)
    cached=data[BASE]+runtime.model(*packed,ARMS[arm][1])[0]
    verified=[]
    for j, original in enumerate(ids):
        x,y=(data[k][j:j+1] for k in ("x","y"))
        torch.cuda.synchronize()
        start=perf_counter()
        obtained,_=runtime.run(x)
        torch.cuda.synchronize()
        ms=1000*(perf_counter()-start)
        assert obtained.isfinite().all() and obtained.shape==x.shape
        expected=cached[j:j+1]
        difference=float((obtained-expected).abs().max())
        drift=float(((obtained-y).square().mean()/(expected-y).square().mean()-1).abs())
        assert difference<.004 and drift<.012
        verified.append(dict(file=index.loc[original,"file"],denoise_steps=list(runtime.steps),
                             max_velocity_difference=difference,relative_mse_drift=drift,elapsed_ms=ms))
    pd.DataFrame(verified).to_csv(OUT/"online.csv",index=False)
    verify=dict(code=digest(Path(__file__)), receipt=digest(OUT/"receipt.json"), verified_real_windows=len(verified),
                verified_physical_leads=len(raw), independent_confirmation_opened=0)
    (OUT/"online_receipt.json").write_text(json.dumps(verify,indent=2)+"\n")
    print("Verified single native trajectory with four denoises in",len(verified),"physical windows",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observed",type=Path,nargs="?")
    parser.add_argument("forecast",type=Path,nargs="?")
    parser.add_argument("--arm",choices=tuple(ARMS),default="aux_held_signed")
    parser.add_argument("--step",type=int,choices=STEPS,default=STEPS[-1])
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    if not args.audit and (args.observed is None or args.forecast is None):
        parser.error("supply observation and forecast file paths, or use --audit")
    set_device()
    if args.audit:
        audit()
    else:
        x=torch.as_tensor(np.load(args.observed,allow_pickle=False),dtype=torch.float32,device="cuda")
        single=x.ndim==4
        p,_=issue(args.arm,args.step).run(x[None] if single else x)
        np.save(args.forecast,(p[0] if single else p).cpu().numpy())
