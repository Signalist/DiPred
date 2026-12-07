"""Issue one locally matched residual from the original four Native stages."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from fit_match import ROOT,load,predict
from hidden_cache import HiddenArchive
from issue_episode import EpisodicIssuer
from issue_factor import FactorIssuer
from issue_prospective_band import TIMES
from local_match import ARMS,from_episode
from measured_replay import PIV,observations
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure


class MatchIssuer(EpisodicIssuer):
    bind=FactorIssuer.bind

    def __init__(self,fold,role,arm):
        super().__init__(fold,42,role,"prefix","direct_moment",480,480)
        self.arm=arm
        root=ROOT/"fits"/f"{role}_42"
        where=root/str(fold)/arm
        assert sha_file(where/"receipt.json")==read_json(root/"receipt.json")["fits"][f"{fold}/{arm}"]
        self.matcher=load(where,480)
        self.forecast_weights[arm]=sha_file(where/"step480.pt")

    @torch.inference_mode()
    def inputs(self,p,packet):
        ep=FactorIssuer.inputs(self,p,packet).forecast
        x=p.data["x"]
        rate=x.new_tensor(p.data["rows"].rate.to_numpy())
        refs=p.data["refs"]
        return from_episode(ep,x,rate,refs["native"],refs[HISTORY])

    @torch.inference_mode()
    def correct(self,x,rate,legal,packet):
        meta=pd.DataFrame(dict(rate=[rate]*len(x)))
        p=self.bind(x,rate,legal,meta)
        inputs=self.inputs(p,packet)
        return inputs.anchor.cpu()+predict(self.matcher,inputs,self.arm)[0]


def audit(model,args):
    archive=HiddenArchive()
    panels,known=observations()
    p=panels["measured_original"]
    receipt=PIV/"recenter/issue.json"
    info=read_json(receipt)
    src=CACHE/info["cache"]
    assert sha_file(src)==info["tensor"] and info["targets_read"]==0
    issued=torch.load(src,map_location="cpu",weights_only=False)
    k=["file","group","boundary","rate"]
    assert p["rows"][k].to_dict("records")==[{col:r[col] for col in k} for r in issued["rows"]]
    anchor=issued["centres"][str(args.fold)][:,0]
    checks=[]
    for rate,bucket in p["rows"][p["rows"].group.isin(FOLDS[args.fold])].groupby("rate"):
        index=bucket.index[:1].tolist()
        x=p["x"][index].cuda().contiguous()
        refs=tuple(t[index].cuda() for t in (p["refs"]["native"],p["refs"][HISTORY],anchor))
        frozen=model.correct(x,int(rate),refs,archive.lookup(x))
        torch.cuda.synchronize()
        before=perf_counter()
        base,packet=model.single_issue(x,int(rate))
        torch.cuda.synchronize()
        after_native=perf_counter()
        new=model.correct(x,int(rate),base,packet)
        torch.cuda.synchronize()
        end=perf_counter()
        parity=(frozen-new).square().mean().sqrt().item()
        assert parity<2e-4 and new.isfinite().all()
        checks.append(dict(file=bucket.iloc[0].file,rate=rate,physical_rms_m_s=parity,
                           native_and_fixed_ms=1e3*(after_native-before),correction_ms=1e3*(end-after_native)))
    out=ROOT/"online"/f"{args.role}_{args.arm}"
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(checks).to_csv(out/"windows.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),weights=model.forecast_weights,
                 observations=known,prior_issuance=sha_file(receipt),stages=TIMES,
                 future_labels_read=0,new_native_denoises=4*len(checks),new_confirmation_opened=0)
    print(pd.DataFrame(checks).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fold",type=int,choices=(0,1,2),default=0)
    cli.add_argument("--role",choices=("mixed","measured"),default="measured")
    cli.add_argument("--arm",choices=ARMS,default="patch_match")
    cli.add_argument("--rate",type=int,choices=(1,2))
    cli.add_argument("--input",type=Path)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--audit",action="store_true")
    args=cli.parse_args()
    if not args.audit and (args.input is None or args.output is None or args.rate is None or args.output.exists()):
        cli.error("Provide an observed velocity file, cadence and an unused output path")
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    engine=MatchIssuer(args.fold,args.role,args.arm)
    if args.audit:
        audit(engine,args)
    else:
        v=np.load(args.input,allow_pickle=False)
        if v.shape!=(2,20,32,64) or not np.isfinite(v).all():
            cli.error("Expected finite velocity of shape 2 × 20 × 32 × 64")
        x=torch.as_tensor(v,device="cuda",dtype=torch.float32).unsqueeze(0)
        val=engine.correct(x,args.rate,*engine.single_issue(x,args.rate))
        with args.output.open("xb") as handle:
            np.save(handle,val[0].numpy(),allow_pickle=False)
