"""Forecast from one observed 20-frame window using the terminal-state experiments."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file
from crosslead_hidden import fields_for
from fit_hidden import load
from fit_horizon_state import save_receipt
from fit_matrix import load as load_matrix
from fit_medium_transfer import Panel
from hidden_cache import HiddenArchive
from issue_hidden import HiddenIssuer
from issue_numeric_seed import bind
from issue_prospective_band import TIMES
from matrix_coordinates import prepare as coordinates
from measured_replay import PIV,observations
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from terminal_inputs import packets,terminal
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
OPTIONS={"pair":("paired_ordinary","paired_same_original","paired_other_original"),
         "clock":("clock_ordinary","clock_matched","clock_wrong"),
         "matrix":("matrix_physical","matrix_scalar","matrix_full","matrix_wrong_axes")}


class WindowIssuer(HiddenIssuer):
    def __init__(self,fold,role,seed,family,arm):
        super().__init__(fold,seed,"hidden_aligned",role)
        self.family=family
        self.arm=arm
        folder=ROOT/f"{family}_fit/{role}_{seed}"
        note=read_json(folder/"receipt.json")
        key=f"{fold}/{arm}"
        path=folder/key
        registry=note["models"] if family=="pair" else note["fits"]
        assert sha_file(path/"receipt.json")==registry[key]
        self.head=(load_matrix if family=="matrix" else load)(path,960)
        self.forecast_weights.pop("hidden_aligned")
        self.forecast_weights[arm]=sha_file(path/"step960.pt")

    @torch.inference_mode()
    def correct(self,x,rate,forecast,inputs):
        b,h,c=forecast
        rates=x.new_full((len(x),),rate)
        previous,d,z=self.prepare(x,rates,b,h,c)
        rows=pd.DataFrame(dict(rate=[rate]*len(x)))
        p=Panel("measured",bind(x,h,b,d,None,rows,previous["features"][:2]),d,z)
        if self.family=="matrix":
            q=coordinates(p,inputs,self.scales,self.arm)
        else:
            field,packet=packets(fields_for(p,inputs),self.scales)
            q=field,terminal(packet)
        delta,_,_=self.head(*q)
        point=p.base()
        answer=point+delta
        assert torch.equal(answer[:,:,0],point[:,:,0]) and answer.isfinite().all()
        return answer.cpu()


def audit(role,seed,family,arm):
    fold=0
    application=WindowIssuer(fold,role,seed,family,arm)
    hidden=HiddenArchive()
    bank,identity=observations()
    flow=bank["measured_original"]
    note=PIV/"recenter/issue.json"
    proof=read_json(note)
    file=CACHE/proof["cache"]
    assert sha_file(file)==proof["tensor"] and not proof["targets_read"]
    record=torch.load(file,map_location="cpu",weights_only=False)
    cols=["file","group","boundary","rate"]
    assert flow["rows"][cols].to_dict("records")==[{k:r[k] for k in cols} for r in record["rows"]]
    old=record["centres"][str(fold)][:,0]
    roster=flow["rows"]
    checks=[]
    for rate,r in roster[roster.group.isin(FOLDS[fold])].groupby("rate"):
        i=r.index[:1].tolist()
        x=flow["x"][i].cuda().contiguous()
        reference=tuple(t[i].cuda() for t in (flow["refs"]["native"],flow["refs"][HISTORY],old))
        expected=application.correct(x,int(rate),reference,hidden.lookup(x))
        torch.cuda.synchronize()
        t=perf_counter()
        y,feature=application.single_issue(x,int(rate))
        torch.cuda.synchronize()
        emit_ms=1000*(perf_counter()-t)
        t=perf_counter()
        real=application.correct(x,int(rate),y,feature)
        torch.cuda.synchronize()
        correction_ms=1000*(perf_counter()-t)
        rms=(real-expected).square().mean().sqrt().item()
        assert rms<2e-4,rms
        checks.append(dict(file=r.iloc[0].file,rate=int(rate),replay_rms_m_s=rms,upstream_ms=emit_ms,
                           terminal_correction_ms=correction_ms))
    output=ROOT/"online"/f"{role}_{seed}_{arm}"
    output.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(checks).to_csv(output/"windows.csv",index=False)
    save_receipt(output,"receipt.json",code=sha_file(__file__),role=role,seed=seed,arm=arm,fold=fold,
                 observations=identity,native_steps=TIMES,weights=application.forecast_weights,
                 native_checks=len(checks)*4,future_labels_read=0,new_confirmation_opened=0)
    print(pd.DataFrame(checks).to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--rate",type=int,choices=(1,2))
    p.add_argument("--fold",type=int,choices=(0,1,2),default=0)
    p.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    p.add_argument("--role",choices=("mixed","measured"),default="measured")
    p.add_argument("--family",choices=tuple(OPTIONS),default="clock")
    p.add_argument("--arm",default="clock_matched")
    p.add_argument("--audit",action="store_true")
    opts=p.parse_args()
    if opts.arm not in OPTIONS[opts.family]:
        p.error("Choose a checkpoint from the requested family")
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    if opts.audit:
        audit(opts.role,opts.seed,opts.family,opts.arm)
        return
    if opts.input is None or opts.output is None or opts.rate is None or opts.output.exists():
        p.error("Supply a physical observed sequence, a registered cadence and a new output path")
    value=np.load(opts.input,allow_pickle=False)
    if value.shape!=(2,20,32,64) or not np.isfinite(value).all():
        p.error("Expected finite velocity input shaped (2,20,32,64)")
    x=torch.as_tensor(value,device="cuda",dtype=torch.float32).unsqueeze(0)
    engine=WindowIssuer(opts.fold,opts.role,opts.seed,opts.family,opts.arm)
    result=engine.correct(x,opts.rate,*engine.single_issue(x,opts.rate))
    with opts.output.open("xb") as output:
        np.save(output,result[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
