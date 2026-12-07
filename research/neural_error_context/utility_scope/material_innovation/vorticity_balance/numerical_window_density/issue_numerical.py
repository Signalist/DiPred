"""Issue a numerical-cylinder correction through exactly one frozen native trajectory."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from episode_data import Support
from fit_cylinder_state import predict, restore
from fit_numerical import ARMS, OUT as FIT, ROOT, SNAPSHOTS, bank_for
from issue_prospective_band import Forecaster, TIMES
from issue_training_windows import PREVIOUS, previous
from projected_phase import short_issues
from ridge_data import FOLDS
from run_innovations import read_json
from strict_motion_band import StrictIssue
from train_prefix import configure


class NumericalIssue:
    def __init__(self, seed, fold, arm):
        self.arm = arm
        self.mode,self.base,self.query,_,_ = ARMS[arm]
        self.pure = self.base==self.query=="strict_full"
        fitted = FIT/str(seed)
        key = f"{fold}/{arm}"
        f = fitted/key/"receipt.json"
        assert sha_file(f)==read_json(fitted/"receipt.json")["fits"][key]
        self.head = restore(self.mode,SNAPSHOTS[-1],f.parent,read_json(f)["model"])
        self.upstream = StrictIssue(42) if self.pure else Forecaster()
        if not self.pure:
            self.upstream.seed = {42:self.upstream.seed[42]}
        self.helper = Support()

    @torch.no_grad()
    def correct(self,x,refs,rate):
        p = dict(x=x,refs=refs,rows=pd.DataFrame({"rate":[rate]*len(x)}),
                 hindcast=short_issues(x,self.helper))
        bank,meta = bank_for(p,self.arm,targets=False)
        return predict(self.head,bank,meta,self.mode)

    @torch.no_grad()
    def __call__(self,x,rate):
        if x.shape!=(1,2,20,32,64) or not x.isfinite().all() or rate not in (1,2):
            raise ValueError("expected one finite physical sequence with a registered sampling interval")
        if self.pure:
            refs = {"strict_full":self.upstream(x,rate)}
            assert self.upstream.source.spatial.engine.steps==[]
            calls = 0
        else:
            shared,seeds = self.upstream(x,rate)
            stage = self.upstream.spatial.engine
            assert stage.steps==TIMES and stage.reference.denoises==4
            calls = stage.reference.denoises
            refs = {"native":shared["native"].cuda(),"full":seeds["42"]["full"].cuda(),
                    "strict_full":seeds["42"]["strict_full"].cuda()}
        return self.correct(x,refs,rate), calls


def audit():
    seed,fold = 42,0
    packet,_ = previous(include_targets=False)
    output = []
    for arm in ("six_recurrent","six_pure_parallel"):
        model = NumericalIssue(seed,fold,arm)
        for rate in (1,2):
            i = next(k for k,r in enumerate(packet["rows"]) if r["rate"]==rate and r["group"] in FOLDS[fold])
            x = packet["x"][i:i+1].cuda().contiguous()
            refs = {"native":packet["shared"]["native"][i:i+1].cuda(),**{
                    k:packet["predictions"]["42"][k][i:i+1].cuda() for k in ("full","strict_full")}}
            expected = model.correct(x,refs,rate)
            torch.cuda.synchronize()
            start = perf_counter()
            raw,n = model(x,rate)
            torch.cuda.synchronize()
            elapsed = (perf_counter()-start)*1000
            diff = (raw-expected).square().mean().sqrt().item()
            assert diff<.0002
            assert n==(0 if model.pure else 4)
            output.append(dict(arm=arm,file=packet["rows"][i]["file"],rate=rate,native_denoises=n,
                               prediction_rms_m_s=diff,elapsed_ms=elapsed))
    p = ROOT/"online.csv"
    report = pd.DataFrame(output)
    report.to_csv(p,index=False)
    write(ROOT/"online.json",dict(code=sha_file(__file__),older_issue=sha_file(PREVIOUS),
        fit=sha_file(FIT/"42/receipt.json"),native_denoises=sum(r["native_denoises"] for r in output),
        target_values_read=0,new_confirmation_opened=0,products={p.name:sha_file(p)}))
    print(report.to_string(index=False),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",nargs="?",type=Path)
    p.add_argument("forecast",nargs="?",type=Path)
    p.add_argument("--fold",type=int,choices=range(3),default=0)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--rate",type=int,choices=(1,2),default=1)
    p.add_argument("--arm",choices=ARMS,default="six_parallel")
    p.add_argument("--audit",action="store_true")
    vals = p.parse_args()
    configure()
    torch.set_num_threads(4)
    if vals.audit:
        audit()
    else:
        if vals.observed is None or vals.forecast is None:
            p.error("provide input and output NumPy paths")
        x = np.load(vals.observed,allow_pickle=False)
        if x.shape!=(2,20,32,64) or not np.isfinite(x).all():
            p.error("expected input shape (2,20,32,64) with finite physical velocities")
        model = NumericalIssue(vals.seed,vals.fold,vals.arm)
        y,_ = model(torch.tensor(x[None],device="cuda",dtype=torch.float32),vals.rate)
        with vals.forecast.open("xb") as f:
            np.save(f,y[0].cpu().numpy(),allow_pickle=False)
