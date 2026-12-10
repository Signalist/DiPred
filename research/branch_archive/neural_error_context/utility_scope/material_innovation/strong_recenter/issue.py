"""Issue one frozen-strong-point residual forecast from observed velocities."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from episode_data import Support
from fit import ARMS, HERE, STRONG
from fit_material import inputs, model_from, output, set_device
from flow import configure
from frozen_inputs import load_activity
from history_basis import native_defaults
from kinematics_data import digest
from projected_phase import short_issues
from revision_data import ReferenceIssue


class Issue:
    def __init__(self,arm,step=720):
        self.arm=arm
        self.reference=ReferenceIssue()
        self.support=Support()
        root=HERE/"screen42"
        receipt=json.loads((root/"receipt.json").read_text())
        assert receipt["frozen_point"]==STRONG
        path=root/f"{arm}_{step}.pt"
        assert digest(path)==receipt["training"][arm]["weights"][str(step)]
        self.net=model_from(path)
        self.steps=[]

    @torch.inference_mode()
    def parts(self,x):
        assert x.ndim==5 and tuple(x.shape[1:])==(2,20,32,64) and x.isfinite().all()
        x=x.contiguous()
        configure()
        self.steps=[]
        handle=self.reference.native.native.net.net.register_forward_pre_hook(
            lambda _,args:self.steps.append(int(args[1][0])))
        try:
            refs=self.reference(x)
        finally:
            handle.remove()
        assert self.steps==[99,66,33,0] and self.reference.denoises==4*len(x)
        native_defaults()
        pool=dict(x=x,support=short_issues(x,self.support),**refs)
        correction,*_=output(self.net,inputs(pool,np.arange(len(x)),self.arm),self.arm)
        return refs[STRONG],correction


@torch.inference_mode()
def audit():
    p,idx,lineage=load_activity("development")
    helper=Support()
    records=[]
    for arm in ("native_material","native_parallel"):
        engine=Issue(arm)
        for dom,g in idx[idx.stratum.eq("transition")].groupby("domain"):
            chosen=g.index.to_numpy()[:3]
            point=p[STRONG][chosen]
            x=p["x"][chosen]
            y=p["y"][chosen]
            cached={**p,"support":short_issues(p["x"],helper)}
            d,*_=output(engine.net,inputs(cached,chosen,arm),arm)
            u,v=engine.parts(x)
            assert engine.steps==[99,66,33,0]
            predicted=u+v
            error=(u-point).abs().max().item()
            ratio=abs(float((predicted-y).square().mean()/(point+d-y).square().mean())-1)
            assert error<.003 and ratio<.004
            timings=[]
            for i in range(4):
                torch.cuda.synchronize()
                start=time.monotonic()
                candidate=engine.parts(x[:1])
                torch.cuda.synchronize()
                assert (candidate[0]+candidate[1]).isfinite().all()
                if i:
                    timings.append((time.monotonic()-start)*1000)
            records.append(dict(domain=dom,arm=arm,windows=len(chosen),native_calls_per_window=4,
                                anchor_field_drift=error,complete_mse_relative_drift=ratio,
                                batch_one_median_ms=float(np.median(timings))))
    root=HERE/"screen42"
    table=pd.DataFrame(records)
    table.to_csv(root/"online.csv",index=False)
    stamp=dict(code=digest(Path(__file__)),data=lineage,native_counts_per_window=[99,66,33,0],
               windows=int(table.windows.sum()),controlled_transfer_used=False,reserved_opened=0)
    (root/"online.json").write_text(json.dumps(stamp,indent=2)+"\n")
    print("Verified 12 real old-panel issues at four native calls with the frozen strong point.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit",action="store_true")
    p.add_argument("arm",choices=ARMS,nargs="?")
    p.add_argument("input",type=Path,nargs="?")
    p.add_argument("output",type=Path,nargs="?")
    options=p.parse_args()
    set_device()
    if options.audit:
        audit()
        return
    if not(options.arm and options.input and options.output):
        p.error("provide mode, observation .npy and prediction .npy")
    x=torch.as_tensor(np.load(options.input,allow_pickle=False),device="cuda",dtype=torch.float32)
    one=x.ndim==4
    u,v=Issue(options.arm).parts(x[None] if one else x)
    y=u+v
    np.save(options.output,(y[0] if one else y).cpu().numpy())


if __name__=="__main__":
    main()
