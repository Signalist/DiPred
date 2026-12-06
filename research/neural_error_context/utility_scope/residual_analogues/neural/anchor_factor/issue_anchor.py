"""Issue the history-anchored neural corrector with a measured zero/four-native budget."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from PIL import Image

from episode_data import Support
from error_transfer.local_pulse_credit import Trajectory
from error_transfer.reflected_residual_training import Reference
from fit_anchor_factor import ARMS, HERE, HISTORY, KEY, OUT, design, registry, restore
from fit_material import set_device
from flow import configure
from history_basis import XOnlyCenter, native_defaults, physical
from issue_neural import Issue as IssuedAnchor
from kinematics_data import digest
from projected_phase import short_issues
from state_data import Native


class HistoryAnchorIssue:
    def __init__(self,arm,seed=42):
        self.key,self.arm=ARMS[arm]
        self.history=XOnlyCenter()
        self.support=Support()
        self.native=None if self.key=="history_recurrent" else Native()
        value=json.loads((OUT/str(seed)/"weights.json").read_text())[arm]
        self.model=restore(OUT/str(seed)/f"{arm}.pt",value["weights"])
        self.steps=[]

    @torch.inference_mode()
    def run(self,x):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite [N,2,20,32,64] physical velocities")
        x=x.contiguous()
        native_defaults()
        h,_,library,_=self.history(x)
        fields={"x":x,HISTORY:physical(h),"empirical":physical(library["empirical"]),
                "support":short_issues(x,self.support)}
        assert self.history.issue.native is None
        self.steps=[]
        if self.native is not None:
            configure()
            handle=self.native.net.net.register_forward_pre_hook(lambda _,args:self.steps.append(int(args[1][0])))
            try:
                with Trajectory(self.native) as trace:
                    fields["native"],_=trace.issue(Reference(None),None,x,0)
                    assert trace.calls==4*len(x)
            finally:
                handle.remove()
            assert self.steps==[99,66,33,0]
            native_defaults()
        d,_=self.model(*design(fields,old_check=False)[self.key],self.arm)
        return fields[HISTORY]+d


def serialized_verify():
    rec=json.loads((OUT/"receipt.json").read_text())
    assert rec["code"]==digest(HERE/"fit_anchor_factor.py") and rec["native_calls_train_or_scoring"]==0
    assert rec["fit_files"]==28 and rec["fit_windows"]==224
    raw=pd.read_csv(OUT/"physical_leads.csv.gz",low_memory=False)
    assert not raw.duplicated(["panel",*KEY,"arm","seed","lead"]).any()
    assert raw.groupby(["panel",*KEY,"arm","seed"]).lead.size().eq(20).all()
    for seed,state in rec["training"].items():
        assert len({v["draws_sha256"] for v in state.values()})==1
        for arm,x in state.items():
            assert x["parameters"]==49912 and x["exact_zero_start"] and x["step3_state_gradient"]>0
            assert digest(OUT/seed/f"{arm}.pt")==x["weights"]
    for name in OUT.glob("*.png"):
        with Image.open(name) as im:
            assert 2*im.width==5*im.height
    return len(raw)


@torch.inference_mode()
def audit():
    verified_leads=serialized_verify()
    bank,index,old,_,_=registry()
    new=design(bank)
    pure=HistoryAnchorIssue("history_base_history")
    native=HistoryAnchorIssue("history_base_native")
    issued=IssuedAnchor("history_recurrent","balanced")
    result=[]
    for rate in (1,2):
        ids=index[index.rate.eq(rate)].index.to_numpy()[:3]
        x=bank["x"][ids]
        frozen_b=old["history_recurrent__42"][ids].cuda()
        for label,engine,expected in (("history_base_history",pure,0),("history_base_native",native,4),
                                      ("issued_base_history",issued,4)):
            if label=="issued_base_history":
                cache=frozen_b
            else:
                d,_=engine.model(*(z[ids] for z in new[engine.key]),engine.arm)
                cache=bank[HISTORY][ids]+d
            forecast=engine.run(x)
            assert len(engine.steps)==expected
            error=float((forecast-cache).abs().max())
            relative=float((forecast-cache).square().mean().sqrt()/cache.square().mean().sqrt())
            assert error<.005 and relative<.01,(label,rate,error,relative)
            f=[]
            for j in range(7):
                torch.cuda.synchronize()
                t=perf_counter()
                out=engine.run(x[0:1])
                torch.cuda.synchronize()
                assert len(engine.steps)==expected and out.isfinite().all()
                if j:
                    f.append(1000*(perf_counter()-t))
            result.append(dict(arm=label,rate=rate,replay_cases=len(ids),native_calls_each=expected,
                               schedule=engine.steps,max_absolute_field_drift=error,relative_rms_drift=relative,
                               warm_batch1_p50_ms=float(np.median(f)),warm_batch1_p95_ms=float(np.quantile(f,.95))))
    pd.DataFrame(result).to_csv(OUT/"online.csv",index=False)
    receipt=dict(code=digest(Path(__file__)),score_sha=digest(OUT/"receipt.json"),native_zero_path_constructs_native=False,
                 physical_leads=verified_leads, live_case_arm_forecasts=sum(r["replay_cases"] for r in result),
                 confirmation_files_opened=0)
    (OUT/"online_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("Verified zero/four-denoise paths and",receipt["physical_leads"],"actual lead scores.",flush=True)


if __name__=="__main__":
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument("--audit",action="store_true")
    c.add_argument("--seed",type=int,default=42)
    c.add_argument("arm",nargs="?",choices=ARMS)
    c.add_argument("observed",nargs="?",type=Path)
    c.add_argument("forecast",nargs="?",type=Path)
    a=c.parse_args()
    set_device()
    if a.audit:
        audit()
    else:
        if not (a.arm and a.observed and a.forecast):
            c.error("supply arm, observations and output forecast")
        x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
        single=x.ndim==4
        p=HistoryAnchorIssue(a.arm,a.seed).run(x[None] if single else x).cpu().numpy()
        np.save(a.forecast,p[0] if single else p)
