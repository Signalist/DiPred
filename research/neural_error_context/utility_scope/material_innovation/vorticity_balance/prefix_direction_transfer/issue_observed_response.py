"""Issue an observation-conditioned direction readout using one Native trajectory."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file
from episode_data import Support
import fit_complement as fine
from fit_complement_native import lawful
from fit_direction_readout import FINE, MEDIA, ROOT, assemble, model_load, sources
from fit_horizon_state import save_receipt
from fit_medium_transfer import Panel
from fit_nested_ensemble import ARMS as ENSEMBLE_ARMS, OUT, cues, freeze_experts, infer, net_at
from hidden_cache import HiddenArchive, RECORD
from issue_hidden import HiddenIssuer
from issue_numeric_seed import bind
from issue_prospective_band import TIMES
from measured_replay import PIV, observations
from observed_response import ARMS
from prepare_prefix_direction import BANK
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked
from train_prefix import configure


class Packet:
    def __init__(self, current, features):
        self.current = current
        self.features = features

    def lookup(self, x):
        assert torch.equal(x, self.current)
        return self.features


class ResponseIssuer(HiddenIssuer):
    def __init__(self, fold, seed, step, budget, arm, medium):
        super().__init__(fold,seed,"hidden_aligned","measured")
        self.forecast_weights.pop("hidden_aligned")
        self.mode = arm
        self.bundle = [sources(seed,fold,r) for r in (MEDIA if arm in ENSEMBLE_ARMS else (medium,))]
        self.prefix = self.bundle[0][2]
        self.forecast_weights["observed_prefix"] = sha_file(BANK/str(seed)/str(fold)/"observed_prefix/prefix.pt")
        self.forecast_weights["terminal_receipts"] = [q[3] for q in self.bundle]
        if arm in ENSEMBLE_ARMS:
            package = OUT/f"{seed}_{budget}"
            path = package/f"{fold}/{arm}"
            self.corrector = net_at(path,step)
        else:
            package = ROOT/f"fits/{medium}_{seed}_{budget}"
            path = package/f"{fold}/{arm}"
            self.corrector = model_load(path,step)
            report = FINE.parent.parent/"audit"
            spectrum = checked(report,"source_thresholds.csv")
            v = spectrum[(spectrum.fold==fold)&(spectrum.selected)].iloc[0]
            self.cutoff = (int(v.band_height),int(v.band_width))
            complement = FINE/f"{fold}/complement_native"
            assert sha_file(complement/"receipt.json")==read_json(FINE/"receipt.json")["fits"][f"{fold}/complement_native"]
            self.fine_net = fine.load(complement,960,self.cutoff)
            self.fine_helper = Support()
            self.forecast_weights["complement"] = sha_file(complement/"step960.pt")
        assert sha_file(path/"receipt.json")==read_json(package/"receipt.json")["fits"][f"{fold}/{arm}"]
        self.forecast_weights[arm] = sha_file(path/f"step{step}.pt")

    @torch.inference_mode()
    def correct(self,x,rate,forecasts,features):
        b,h,c = forecasts
        rates = x.new_full((len(x),),rate)
        previous,d,z = self.prepare(x,rates,b,h,c)
        meta = pd.DataFrame(dict(rate=[rate]*len(x)))
        p = Panel("measured",bind(x,h,b,d,None,meta,previous["features"][:2]),d,z)
        return self.from_panel(p,features)

    @torch.inference_mode()
    def from_panel(self,p,features):
        packet = Packet(p.data["x"],features)
        if self.mode in ENSEMBLE_ARMS:
            v = freeze_experts(p,packet,[item[:2] for item in self.bundle])
            current = cues(p,self.prefix,v)
            base = current.point
            delta = infer(self.corrector,current,self.mode)
        else:
            fixed = fine.predict(self.fine_net,lawful(p,self.cutoff,self.fine_helper,"complement_native"),"high_history")
            base = p.base()+fixed.to(p.direct)
            model,scale,*_ = self.bundle[0]
            a = assemble(p,model,scale,self.prefix,packet,base)
            delta = self.corrector(a.query,a.support[self.mode],a.direction,self.mode)[0]
        point = base+delta
        assert torch.equal(point[:,:,0],base[:,:,0]) and torch.isfinite(point).all()
        return point.cpu()


def audit(stats, args):
    known = HiddenArchive()
    bank, identity = observations()
    p = bank["measured_original"]
    parent = PIV/"recenter/issue.json"
    note = read_json(parent)
    path = CACHE/note["cache"]
    assert sha_file(path)==note["tensor"] and note["targets_read"]==0
    fixed = torch.load(path,map_location="cpu",weights_only=False)
    keys = ["file","group","rate","boundary"]
    lines = p["rows"]
    assert lines[keys].to_dict("records")==[{k:r[k] for k in keys} for r in fixed["rows"]]
    center = fixed["centres"][str(args.fold)][:,0]
    checks = []
    for rate,g in lines[lines.group.isin(FOLDS[args.fold])].groupby("rate"):
        ix = g.index[:1].tolist()
        x = p["x"][ix].cuda().contiguous()
        registered = tuple(v[ix].cuda() for v in (p["refs"]["native"],p["refs"][HISTORY],center))
        cached = stats.correct(x,int(rate),registered,known.lookup(x))
        torch.cuda.synchronize()
        t = perf_counter()
        fresh = stats.single_issue(x,int(rate))
        torch.cuda.synchronize()
        finish = perf_counter()
        actual = stats.correct(x,int(rate),*fresh)
        torch.cuda.synchronize()
        rms = (actual-cached).square().mean().sqrt().item()
        assert rms < 2e-4
        checks.append(dict(rate=int(rate),file=g.iloc[0].file,replay_rms_m_s=rms,
                           upstream_ms=(finish-t)*1000,corrector_ms=(perf_counter()-finish)*1000))
    out = ROOT/"online"/f"{args.medium}_{args.seed}_{args.arm}_{args.step}"
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(checks).to_csv(out/"windows.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),fold=args.fold,seed=args.seed,arm=args.arm,
                 observation_ids=identity,native_cache=sha_file(RECORD/"receipt.json"),weights=stats.forecast_weights,
                 native_stages=TIMES,new_native_denoises=4*len(checks),future_labels_read=0,new_confirmation_opened=0)
    print(pd.DataFrame(checks).to_string(index=False),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--rate",type=int,choices=(1,2))
    p.add_argument("--fold",type=int,choices=(0,1,2),default=0)
    p.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    p.add_argument("--arm",choices=(*ARMS,*ENSEMBLE_ARMS),default="ensemble_signed")
    p.add_argument("--medium",choices=MEDIA,default="measured")
    p.add_argument("--step",type=int,choices=(240,480,960),default=480)
    p.add_argument("--budget",type=int,choices=(240,480,960),default=480)
    p.add_argument("--audit",action="store_true")
    args = p.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    if not args.audit and (args.input is None or args.output is None or args.rate is None or args.output.exists()):
        p.error("Supply an observed physical input, cadence, and unused output path")
    model = ResponseIssuer(args.fold,args.seed,args.step,args.budget,args.arm,args.medium)
    if args.audit:
        audit(model,args)
    else:
        value = np.load(args.input,allow_pickle=False)
        if value.shape!=(2,20,32,64) or not np.isfinite(value).all():
            p.error("Expected finite 2 × 20 × 32 × 64 physical velocities")
        x = torch.as_tensor(value,device="cuda",dtype=torch.float32).unsqueeze(0)
        output = model.correct(x,args.rate,*model.single_issue(x,args.rate))
        with args.output.open("xb") as handle:
            np.save(handle,output[0].numpy(),allow_pickle=False)


if __name__ == "__main__":
    main()
