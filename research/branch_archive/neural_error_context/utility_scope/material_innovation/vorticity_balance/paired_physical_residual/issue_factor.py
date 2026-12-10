"""Issue a canonical residual forecast from one legal DiPred trajectory."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file
from episode_model import build_inputs
from factor_state import ARMS, state_input
from fit_complement import predict as complement
from fit_complement_native import lawful
from fit_factor import ROOT, load_factor, predict
from fit_horizon_state import save_receipt
from fit_medium_transfer import Panel
from fit_nested_ensemble import freeze_experts
from hidden_cache import HiddenArchive
from issue_episode import Captured, EpisodicIssuer
from issue_numeric_seed import bind
from issue_prospective_band import TIMES
from measured_replay import PIV, observations
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure


class FactorIssuer(EpisodicIssuer):
    def __init__(self, fold, seed, role, arm):
        super().__init__(fold,seed,role,"prefix","direct_moment",480,480)
        self.arm = arm
        root = ROOT/"factor"/f"{role}_{seed}"
        where = root/str(fold)/arm
        assert sha_file(where/"receipt.json")==read_json(root/"receipt.json")["fits"][f"{fold}/{arm}"]
        self.factor = load_factor(where,480)
        self.forecast_weights[arm] = sha_file(where/"step480.pt")

    @torch.inference_mode()
    def bind(self, x, rate, legal, meta):
        b,h,c = legal
        clock = x.new_full((len(x),),rate)
        original, direct, first = self.prepare(x,clock,b,h,c)
        return Panel("measured",bind(x,h,b,direct,None,meta,original["features"][:2]),direct,first)

    @torch.inference_mode()
    def inputs(self, p, packet):
        x = p.data["x"]
        rate = x.new_tensor(p.data["rows"].rate.to_numpy())
        native,h = (p.data["refs"][k] for k in ("native",HISTORY))
        if self.role=="measured":
            a = freeze_experts(p,Captured(x,packet),self.complete)
            anchor = p.base()+a[:,0]+a[:,1]
        else:
            args = lawful(p,self.cutoff,self.helper,"complement_native")
            anchor = p.base()+complement(self.fine,args,"high_history").to(x)
        ep = build_inputs(x,rate,anchor,native,h,packet[0],self.proxy,None)
        return state_input(x,rate,ep)

    @torch.inference_mode()
    def correct(self, x, rate, legal, packet):
        meta = pd.DataFrame(dict(rate=[rate]*len(x)))
        p = self.bind(x,rate,legal,meta)
        inputs = self.inputs(p,packet)
        return inputs.anchor.cpu()+predict(self.factor,inputs,self.arm)[0]


def audit(system,args):
    cache = HiddenArchive()
    tables, observation_ids = observations()
    stem = tables["measured_original"]
    token = PIV/"recenter/issue.json"
    receipt = read_json(token)
    path = CACHE/receipt["cache"]
    assert sha_file(path)==receipt["tensor"] and receipt["targets_read"]==0
    values = torch.load(path,map_location="cpu",weights_only=False)
    keys = ["file","group","boundary","rate"]
    assert stem["rows"][keys].to_dict("records")==[{k:r[k] for k in keys} for r in values["rows"]]
    reference = values["centres"][str(args.fold)][:,0]
    proof = []
    for rate,rows in stem["rows"][stem["rows"].group.isin(FOLDS[args.fold])].groupby("rate"):
        pick = rows.index[:1].tolist()
        x = stem["x"][pick].cuda().contiguous()
        predictors = tuple(v[pick].cuda() for v in (stem["refs"]["native"],stem["refs"][HISTORY],reference))
        original = system.correct(x,int(rate),predictors,cache.lookup(x))
        torch.cuda.synchronize()
        start = perf_counter()
        legal,packet = system.single_issue(x,int(rate))
        torch.cuda.synchronize()
        issued = perf_counter()
        result = system.correct(x,int(rate),legal,packet)
        torch.cuda.synchronize()
        finished = perf_counter()
        rms = (result-original).square().mean().sqrt().item()
        assert rms<2e-4 and result.isfinite().all(),rms
        proof.append(dict(file=rows.iloc[0].file,rate=rate,physical_rms_m_s=rms,
                          native_and_frozen_issue_ms=1e3*(issued-start),correction_ms=1e3*(finished-issued)))
    out = ROOT/"online"/f"{args.role}_{args.seed}_{args.arm}"
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(proof).to_csv(out/"windows.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),weights=system.forecast_weights,
                 observations=observation_ids,reference=sha_file(token),future_labels_read=0,
                 native_stages=TIMES,new_native_denoises=4*len(proof),new_confirmation_opened=0)
    print(pd.DataFrame(proof).to_string(index=False),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input",type=Path)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--rate",type=int,choices=(1,2))
    cli.add_argument("--fold",type=int,choices=(0,1,2),default=0)
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    cli.add_argument("--role",choices=("mixed","measured"),default="mixed")
    cli.add_argument("--arm",choices=ARMS,default="canonical_signed")
    cli.add_argument("--audit",action="store_true")
    args = cli.parse_args()
    if not args.audit and (args.input is None or args.output is None or args.rate is None or args.output.exists()):
        cli.error("Provide one 20-frame observation, its cadence, and an unused output path")
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    engine = FactorIssuer(args.fold,args.seed,args.role,args.arm)
    if args.audit:
        audit(engine,args)
    else:
        raw = np.load(args.input,allow_pickle=False)
        if raw.shape!=(2,20,32,64) or not np.isfinite(raw).all():
            cli.error("Expected finite velocity using 2 × 20 × 32 × 64")
        x = torch.as_tensor(raw,device="cuda",dtype=torch.float32).unsqueeze(0)
        z = engine.correct(x,args.rate,*engine.single_issue(x,args.rate))
        with args.output.open("xb") as f:
            np.save(f,z[0].numpy(),allow_pickle=False)
