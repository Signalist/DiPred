"""Produce one physical stage-direction forecast from one Native issue."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file
from fit_complement import predict as complement
from fit_complement_native import lawful
from fit_horizon_state import save_receipt
from fit_nested_ensemble import freeze_experts
from fit_stage import ROOT,predict,restore
from hidden_cache import HiddenArchive
from issue_episode import Captured,EpisodicIssuer
from issue_factor import FactorIssuer
from issue_prospective_band import TIMES
from measured_replay import PIV,observations
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from stage_direction_head import ARMS
from stage_geometry import build
from train_prefix import configure


class StageIssuer(EpisodicIssuer):
    bind=FactorIssuer.bind

    def __init__(self,fold,role,arm):
        super().__init__(fold,42,role,"prefix","direct_moment",480,480)
        self.arm=arm
        base=ROOT/"fits"/f"{role}_42"
        node=base/str(fold)/arm
        assert sha_file(node/"receipt.json")==read_json(base/"receipt.json")["fits"][f"{fold}/{arm}"]
        self.head=restore(node,480)
        self.forecast_weights[arm]=sha_file(node/"step480.pt")

    @torch.inference_mode()
    def inputs(self,p,packet):
        x=p.data["x"]
        rate=x.new_tensor(p.data["rows"].rate.to_numpy())
        b,h=(p.data["refs"][k] for k in ("native",HISTORY))
        if self.role=="measured":
            pair=freeze_experts(p,Captured(x,packet),self.complete)
            anchor=p.base()+pair[:,0]+pair[:,1]
        else:
            q=lawful(p,self.cutoff,self.helper,"complement_native")
            anchor=p.base()+complement(self.fine,q,"high_history").to(x)
        return build(x,rate,anchor,b,h,packet[0],self.proxy)

    @torch.inference_mode()
    def correct(self,x,rate,legal,packet):
        p=self.bind(x,rate,legal,pd.DataFrame(dict(rate=[rate]*len(x))))
        case=self.inputs(p,packet)
        return case.anchor.cpu()+predict(self.head,case,self.arm)[0]


def audit(model,args):
    archive=HiddenArchive()
    panels,ids=observations()
    observed=panels["measured_original"]
    saved=PIV/"recenter/issue.json"
    r=read_json(saved)
    archive_path=CACHE/r["cache"]
    assert sha_file(archive_path)==r["tensor"] and r["targets_read"]==0
    issued=torch.load(archive_path,map_location="cpu",weights_only=False)
    keys=["file","group","boundary","rate"]
    assert observed["rows"][keys].to_dict("records")==[{k:o[k] for k in keys} for o in issued["rows"]]
    point=issued["centres"][str(args.fold)][:,0]
    rows=[]
    for rate,p in observed["rows"][observed["rows"].group.isin(FOLDS[args.fold])].groupby("rate"):
        ix=p.index[:1].tolist()
        x=observed["x"][ix].cuda().contiguous()
        cached=tuple(b[ix].cuda() for b in (observed["refs"]["native"],observed["refs"][HISTORY],point))
        old=model.correct(x,int(rate),cached,archive.lookup(x))
        torch.cuda.synchronize()
        before=perf_counter()
        reference,internal=model.single_issue(x,int(rate))
        torch.cuda.synchronize()
        issued_time=perf_counter()
        fresh=model.correct(x,int(rate),reference,internal)
        torch.cuda.synchronize()
        end=perf_counter()
        rms=(fresh-old).square().mean().sqrt().item()
        assert rms<2e-4 and fresh.isfinite().all()
        rows.append(dict(file=p.iloc[0].file,rate=rate,physical_rms_m_s=rms,
                         native_and_fixed_issue_ms=(issued_time-before)*1e3,correction_ms=(end-issued_time)*1e3))
    out=ROOT/"online"/f"{args.role}_{args.arm}"
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(out/"windows.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),weights=model.forecast_weights,
                 source=ids,reference=sha_file(saved),native_stages=TIMES,future_labels_read=0,
                 new_native_denoises=4*len(rows),new_confirmation_opened=0)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input",type=Path)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--rate",choices=(1,2),type=int)
    cli.add_argument("--role",choices=("mixed","measured"),default="measured")
    cli.add_argument("--fold",choices=(0,1,2),type=int,default=0)
    cli.add_argument("--arm",choices=ARMS,default="stage_updates")
    cli.add_argument("--audit",action="store_true")
    args=cli.parse_args()
    if not args.audit and (args.input is None or args.output is None or args.rate is None or args.output.exists()):
        cli.error("Provide a finite observed window, cadence, and an unused output path")
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    system=StageIssuer(args.fold,args.role,args.arm)
    if args.audit:
        audit(system,args)
    else:
        a=np.load(args.input,allow_pickle=False)
        if a.shape!=(2,20,32,64) or not np.isfinite(a).all():
            cli.error("Expected physical velocities of shape 2 × 20 × 32 × 64")
        x=torch.as_tensor(a,device="cuda",dtype=torch.float32).unsqueeze(0)
        y=system.correct(x,args.rate,*system.single_issue(x,args.rate))
        with args.output.open("xb") as f:
            np.save(f,y[0].numpy(),allow_pickle=False)
