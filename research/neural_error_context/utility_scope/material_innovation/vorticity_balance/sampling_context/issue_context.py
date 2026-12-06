"""Issue a new twenty-frame correction from one legal Native trajectory."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from context_model import ARMS, CONTEXTS, ContextCorrection, future_tokens, observed_tokens
from cylinder_data import BASE, read
from issue_cylinder_state import TIMES, frozen_spatial_issue
from kinematics_data import digest
from sampling_context.train_context import HERE, RESULT, SAVED, startup, write
from sequence_model import synthesize


class Predictor:
    def __init__(self, seed, arm, checkpoint=SAVED[-1]):
        path = RESULT/str(seed)
        record = json.loads((path/"receipt.json").read_text())
        assert record["frozen"]==digest(path/"lock.json")
        weights = path/arm/f"step{checkpoint}.pt"
        assert digest(weights)==record["arms"][arm]["weights"][str(checkpoint)]
        self.model = ContextCorrection().cuda().eval()
        self.model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
        self.arm = arm

    @torch.inference_mode()
    def __call__(self, x, center, known, rate, context):
        target = "history_endpoint" if self.arm=="history_recurrent" else "native"
        observed = observed_tokens(x,rate,context)
        future = future_tokens(x,center,known[target],rate)
        update,_ = self.model(observed,future,self.arm)
        return center+synthesize(update)


class Issue:
    def __init__(self):
        self.spatial = frozen_spatial_issue("midpoint")

    def __call__(self, x, rate):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite observations [N,2,20,32,64]")
        if rate not in CONTEXTS:
            raise ValueError("unsupported registered observation cadence")
        x = x.contiguous()
        frozen = self.spatial.engine.forecast(x)
        assert self.spatial.engine.steps == TIMES
        meta = pd.DataFrame(dict(rate=[rate]*len(x),dt=.02*rate,dx=self.spatial.dx,dy=self.spatial.dy))
        center = self.spatial.predict(x,frozen["midpoint"],meta,frozen["native"])
        return center,frozen


def audit(seed):
    tool = Issue()
    models = {arm:Predictor(seed,arm) for arm in ARMS}
    _,archive,meta = next(v for v in read() if v[0]=="registered_replay")
    trace = []
    for rate,g in meta.groupby("rate"):
        choose = g.index[~g.file.duplicated()][:2]
        for i in choose:
            known = {k:v[i:i+1] for k,v in archive.items() if k in (BASE,"x","native","history_endpoint")}
            now = known["x"]
            torch.cuda.synchronize()
            t = perf_counter()
            center, alternative = tool(now,int(rate))
            torch.cuda.synchronize()
            runtime = (perf_counter()-t)*1000
            for arm,p in models.items():
                for scope in ("full","sparse_short"):
                    expected = p(now,known[BASE],known,rate,scope)
                    torch.cuda.synchronize()
                    start = perf_counter()
                    prediction = p(now,center,alternative,rate,scope)
                    torch.cuda.synchronize()
                    correction = (perf_counter()-start)*1000
                    diff = prediction-expected
                    edge,rms = diff.abs().max().item(),diff.square().mean().sqrt().item()
                    assert edge<.006 and rms<.001 and prediction.isfinite().all()
                    trace.append(dict(arm=arm,rate=rate,context=scope,file=meta.file.iloc[i],
                                      origin=int(meta.origin.iloc[i]),native_and_anchor_ms=runtime,
                                      correction_ms=correction,total_ms=runtime+correction,
                                      max_abs_drift=edge,rms_drift=rms,original_steps=TIMES))
    out = HERE/"online.csv"
    pd.DataFrame(trace).to_csv(out,index=False)
    write(HERE/"online_receipt.json",dict(code=digest(Path(__file__)),checkpoint_receipt=digest(RESULT/str(seed)/"receipt.json"),
          comparisons=len(trace),unique_issued_windows=len(trace)//(2*len(ARMS)),
          native_denoises=4*len(trace)//(2*len(ARMS)),online_table=digest(out),independent_confirmation_opened=0))
    print("Verified",len(trace),"observed-only archived/online comparisons",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation",type=Path,nargs="?")
    parser.add_argument("forecast",type=Path,nargs="?")
    parser.add_argument("--rate",type=int,choices=tuple(CONTEXTS))
    parser.add_argument("--context",default="full")
    parser.add_argument("--arm",choices=ARMS,default="native_recurrent")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--audit",action="store_true")
    a=parser.parse_args()
    startup()
    if a.audit:
        audit(a.seed)
    else:
        if not (a.observation and a.forecast and a.rate) or a.context not in CONTEXTS[a.rate]:
            parser.error("supply observations, output, and a supported context and rate")
        x=torch.as_tensor(np.load(a.observation,allow_pickle=False),device="cuda",dtype=torch.float32)
        single=x.ndim==4
        if single:
            x=x[None]
        center,known=Issue()(x,a.rate)
        p=Predictor(a.seed,a.arm)(x,center,known,a.rate,a.context).cpu().numpy()
        np.save(a.forecast,p[0] if single else p)
