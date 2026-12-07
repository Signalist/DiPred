"""Issue a pair-trained neural correction without accessing a donor archive."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file
from episode_model import build_inputs
from fit_complement import predict as complement
from fit_complement_native import lawful
from fit_horizon_state import save_receipt
from fit_nested_ensemble import freeze_experts
from fit_pair_state import MODES, ROOT, forward, load, observed_motion
from hidden_cache import HiddenArchive
from issue_episode import Captured,EpisodicIssuer
from issue_factor import FactorIssuer
from issue_prospective_band import TIMES
from measured_replay import PIV,observations
from regime_data import HISTORY
from response_reliability import ResponseInputs
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure


class PairIssuer(EpisodicIssuer):
    bind=FactorIssuer.bind

    def __init__(self,fold,seed,role,arm,step):
        super().__init__(fold,seed,role,"prefix","direct_moment",480,480)
        self.forecast_weights.pop("direct_moment")
        self.arm=arm
        root=ROOT/"fits"/f"{role}_{seed}"
        path=root/str(fold)/arm
        assert sha_file(path/"receipt.json")==read_json(root/"receipt.json")["fits"][f"{fold}/{arm}"]
        self.net=load(path,step)
        self.forecast_weights[arm]=sha_file(path/f"step{step}.pt")

    @torch.inference_mode()
    def field(self,p,packet):
        x=p.data["x"]
        rate=x.new_tensor(p.data["rows"].rate.to_numpy())
        refs=p.data["refs"]
        if self.role=="measured":
            v=freeze_experts(p,Captured(x,packet),self.complete)
            center=p.base()+v[:,0]+v[:,1]
        else:
            conditions=lawful(p,self.cutoff,self.helper,"complement_native")
            center=p.base()+complement(self.fine,conditions,"high_history").to(x)
        episode=build_inputs(x,rate,center,refs["native"],refs[HISTORY],packet[0],self.proxy)
        profile=ResponseInputs.from_episode(episode)
        second=observed_motion(p,slice(None),profile) if self.arm=="pair_motion" else profile
        delta,*_=forward(self.net,(profile,second),slice(None),self.arm)
        v=center+delta
        assert v.shape==x.shape and v.isfinite().all()
        return v.cpu()

    @torch.inference_mode()
    def correct(self,x,rate,legal,packet):
        p=self.bind(x,rate,legal,pd.DataFrame(dict(rate=[rate]*len(x))))
        return self.field(p,packet)


def audit(system,args):
    archive=HiddenArchive()
    pools,observed=observations()
    trial=pools["measured_original"]
    reference=PIV/"recenter/issue.json"
    r=read_json(reference)
    p=CACHE/r["cache"]
    assert sha_file(p)==r["tensor"] and r["targets_read"]==0
    prior=torch.load(p,map_location="cpu",weights_only=False)
    keys=["file","group","boundary","rate"]
    assert trial["rows"][keys].to_dict("records")==[{k:s[k] for k in keys} for s in prior["rows"]]
    center=prior["centres"][str(args.fold)][:,0]
    checks=[]
    for rate,q in trial["rows"][trial["rows"].group.isin(FOLDS[args.fold])].groupby("rate"):
        d=q.index[:1].tolist()
        x=trial["x"][d].cuda().contiguous()
        cached=tuple(v[d].cuda() for v in (trial["refs"]["native"],trial["refs"][HISTORY],center))
        expected=system.correct(x,int(rate),cached,archive.lookup(x))
        torch.cuda.synchronize()
        t=perf_counter()
        legal,packet=system.single_issue(x,int(rate))
        torch.cuda.synchronize()
        mid=perf_counter()
        v=system.correct(x,int(rate),legal,packet)
        torch.cuda.synchronize()
        end=perf_counter()
        difference=(v-expected).square().mean().sqrt().item()
        assert difference<2e-4
        checks.append(dict(file=q.iloc[0].file,rate=int(rate),physical_rms_m_s=difference,
                           native_and_frozen_issue_ms=1000*(mid-t),correction_ms=1000*(end-mid)))
    out=ROOT/"online"/f"{args.role}_{args.seed}_{args.arm}_{args.step}"
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(checks).to_csv(out/"windows.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),observations=observed,
                 forecaster=system.forecast_weights,native_stages=TIMES,reference=sha_file(reference),
                 future_labels_read=0,new_native_denoises=4*len(checks),new_confirmation_opened=0)
    print(pd.DataFrame(checks).to_string(index=False))


if __name__=="__main__":
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument("--input",type=Path)
    c.add_argument("--output",type=Path)
    c.add_argument("--rate",choices=(1,2),type=int)
    c.add_argument("--role",choices=("measured","mixed"),default="measured")
    c.add_argument("--seed",choices=(42,7,109),type=int,default=42)
    c.add_argument("--fold",choices=(0,1,2),type=int,default=0)
    c.add_argument("--arm",choices=MODES,default="pair_aligned")
    c.add_argument("--step",choices=(240,480,960),type=int,default=960)
    c.add_argument("--audit",action="store_true")
    a=c.parse_args()
    if a.audit and a.seed!=42:
        c.error("Online audit uses the seed-42 frozen reference cache.")
    if not a.audit and (a.input is None or a.output is None or a.rate is None or a.output.exists()):
        c.error("Supply one measured past window, its cadence, and an unused output path.")
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    model=PairIssuer(a.fold,a.seed,a.role,a.arm,a.step)
    if a.audit:
        audit(model,a)
    else:
        x=np.load(a.input,allow_pickle=False)
        if x.shape!=(2,20,32,64) or not np.isfinite(x).all():
            c.error("Expected finite physical velocity of shape (2, 20, 32, 64).")
        past=torch.as_tensor(x,device="cuda",dtype=torch.float32).unsqueeze(0)
        result=model.correct(past,a.rate,*model.single_issue(past,a.rate))
        with a.output.open("xb") as f:
            np.save(f,result[0].numpy(),allow_pickle=False)
