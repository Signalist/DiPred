"""Issue an observed-support residual episode from one original Native prediction."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file
from episode_model import ARMS,build_inputs
from fit_complement import predict
from fit_complement_native import lawful
from fit_direction_readout import FINE,sources
from fit_episode import FITS,ROOT,ROLES,load,vocabulary
from fit_horizon_state import save_receipt
from fit_medium_transfer import Panel
from fit_nested_ensemble import freeze_experts
from fit_patch import build_frozen
from hidden_cache import HiddenArchive
from issue_hidden import HiddenIssuer
from issue_numeric_seed import bind
from issue_prospective_band import TIMES
from measured_replay import PIV,observations
from prepare_prefix_direction import BANK
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked
from train_prefix import configure


class Captured:
    def __init__(self,x,features):
        self.observed=x
        self.features=features

    def lookup(self,x):
        assert torch.equal(self.observed,x)
        return self.features


class EpisodicIssuer(HiddenIssuer):
    def __init__(self,fold,seed,role,kind,arm,budget,step):
        super().__init__(fold,seed,"hidden_aligned","measured")
        self.forecast_weights.pop("hidden_aligned")
        self.role,self.kind,self.arm=role,kind,arm
        labels=checked(FINE.parent.parent/"audit","source_thresholds.csv")
        values=labels[labels.fold.eq(fold)&labels.selected][["band_height","band_width"]].drop_duplicates()
        assert len(values)==1
        self.cutoff=tuple(map(int,values.iloc[0]))
        self.fine,self.proxy=build_frozen(fold,self.cutoff,seed)
        self.warp=vocabulary(seed,fold,kind)
        self.forecast_weights["observed_proxy"]=sha_file(BANK/str(seed)/str(fold)/"observed_prefix/prefix.pt")
        if role=="measured":
            expert,scales,_,receipt=sources(seed,fold,"measured")
            self.complete=[(expert,scales)]
            self.forecast_weights["complete_terminal"]=receipt
        else:
            self.forecast_weights["fine_reference"]=sha_file(FINE/f"{fold}/complement_native/step960.pt")
        folder=FITS/f"{role}_{kind}_{seed}_{budget}"
        path=folder/f"{fold}/{arm}"
        assert sha_file(path/"receipt.json")==read_json(folder/"receipt.json")["fits"][f"{fold}/{arm}"]
        self.net=load(path,step)
        self.forecast_weights[arm]=sha_file(path/f"step{step}.pt")

    @torch.inference_mode()
    def correct(self,x,rate,legal,packet):
        native,h,c=legal
        clock=x.new_full((len(x),),rate)
        previous,d,z=self.prepare(x,clock,native,h,c)
        meta=pd.DataFrame(dict(rate=[rate]*len(x)))
        panel=Panel("measured",bind(x,h,native,d,None,meta,previous["features"][:2]),d,z)
        return self.correct_panel(panel,packet)

    @torch.inference_mode()
    def correct_panel(self,panel,packet):
        x=panel.data["x"]
        rate=x.new_tensor(panel.data["rows"].rate.to_numpy())
        base=panel.base()
        native,h=(panel.data["refs"][k] for k in ("native",HISTORY))
        if self.role=="measured":
            v=freeze_experts(panel,Captured(x,packet),self.complete)
            anchor=base+v[:,0]+v[:,1]
        else:
            aux=lawful(panel,self.cutoff,self.helper,"complement_native")
            anchor=base+predict(self.fine,aux,"high_history").to(x)
        episode=build_inputs(x,rate,anchor,native,h,packet[0],self.proxy,self.warp)
        correction,_,_=self.net(*episode.view(slice(None),self.arm))
        value=episode.anchor+correction
        assert value.shape==x.shape and torch.isfinite(value).all()
        return value.cpu()


def audit(system,args):
    archive=HiddenArchive()
    cohorts,obs=observations()
    trial=cohorts["measured_original"]
    register=PIV/"recenter/issue.json"
    receipt=read_json(register)
    weights=CACHE/receipt["cache"]
    assert sha_file(weights)==receipt["tensor"] and receipt["targets_read"]==0
    positions=torch.load(weights,map_location="cpu",weights_only=False)
    identifiers=["file","group","boundary","rate"]
    assert trial["rows"][identifiers].to_dict("records")==[{k:q[k] for k in identifiers} for q in positions["rows"]]
    center=positions["centres"][str(args.fold)][:,0]
    checks=[]
    for cadence,meta in trial["rows"][trial["rows"].group.isin(FOLDS[args.fold])].groupby("rate"):
        ix=meta.index[:1].tolist()
        x=trial["x"][ix].cuda().contiguous()
        history=tuple(q[ix].cuda() for q in (trial["refs"]["native"],trial["refs"][HISTORY],center))
        frozen=system.correct(x,int(cadence),history,archive.lookup(x))
        torch.cuda.synchronize()
        t=perf_counter()
        legal,packet=system.single_issue(x,int(cadence))
        torch.cuda.synchronize()
        middle=perf_counter()
        value=system.correct(x,int(cadence),legal,packet)
        torch.cuda.synchronize()
        end=perf_counter()
        err=(value-frozen).square().mean().sqrt().item()
        assert err<2e-4,err
        checks.append(dict(file=meta.iloc[0].file,rate=int(cadence),physical_rms_m_s=err,
                           native_and_frozen_issue_ms=1000*(middle-t),correction_ms=1000*(end-middle)))
    out=ROOT/"online"/f"{args.role}_{args.proxy}_{args.seed}_{args.arm}"
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(checks).to_csv(out/"windows.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),native_calls=len(checks),native_stages=TIMES,
                 weights=system.forecast_weights,observations=obs,prior_forecast=sha_file(register),
                 new_native_denoises=len(checks)*4,future_labels_read=0,new_confirmation_opened=0)
    print(pd.DataFrame(checks).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input",type=Path)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--rate",type=int,choices=(1,2))
    cli.add_argument("--fold",type=int,choices=(0,1,2),default=0)
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    cli.add_argument("--role",choices=ROLES,default="mixed")
    cli.add_argument("--proxy",choices=("prefix","warp"),default="prefix")
    cli.add_argument("--arm",choices=ARMS,default="ridge_signed")
    cli.add_argument("--step",type=int,choices=(240,480,960),default=480)
    cli.add_argument("--budget",type=int,choices=(240,480,960),default=480)
    cli.add_argument("--audit",action="store_true")
    args=cli.parse_args()
    if not args.audit and (args.input is None or args.output is None or args.rate is None or args.output.exists()):
        cli.error("Supply one input, an unused output path, and observed cadence")
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    system=EpisodicIssuer(args.fold,args.seed,args.role,args.proxy,args.arm,args.budget,args.step)
    if args.audit:
        audit(system,args)
    else:
        values=np.load(args.input,allow_pickle=False)
        if values.shape!=(2,20,32,64) or not np.isfinite(values).all():
            cli.error("Expected 2 × 20 × 32 × 64 finite physical velocity")
        x=torch.as_tensor(values,device="cuda",dtype=torch.float32).unsqueeze(0)
        output=system.correct(x,args.rate,*system.single_issue(x,args.rate))
        with args.output.open("xb") as handle:
            np.save(handle,output[0].numpy(),allow_pickle=False)
