"""Run a fitted dense-window point readout from only twenty real observations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from condition_issue import Native
from episode_data import Support
from fit_coordinate import STEPS, restore
from fit_density import HEADS, OUT as FIT, ROOT
from fit_signed_state import FOLDS
from issue_centres import load_centres, observed
from issue_history_response import PureHistory
from issue_piv_state import Issue
from ridge_data import fold_arrays
from run_innovations import read_json
from signed_state_model import prepare
from train_prefix import configure
from utility_data import backtest


class DenseIssue(Issue):
    def __init__(self, seed, fold, head):
        assert head in HEADS and 0 <= fold < len(FOLDS)
        self.arm = "parallel" if head=="fixed" else head
        self.pure = PureHistory(fold)
        self.support = Support() if head!="no_support" else None
        self.steps = []
        self.native = None if head=="zero_native" else Native()
        if self.native:
            self.native.net.net.register_forward_pre_hook(lambda _, a: self.steps.append(int(a[1][0])))
        fitted = FIT/str(seed)
        key = f"{fold}/added/{head}"
        weight = fitted/key
        assert sha_file(weight/"receipt.json")==read_json(fitted/"receipt.json")["fits"][key]
        self.net = restore(weight,STEPS[-1])
        self.strict_seed = type(self.pure.path).__init__.__globals__["SEEDS"].index(42)

    @torch.no_grad()
    def decode(self, x, base, b, _strict, rate):
        """Reread the same frozen C as the auxiliary field, as during training."""
        rates = torch.full((len(x),),rate,device=x.device,dtype=torch.long)
        support = backtest(x,self.support) if self.support is not None else x[:,:,:12].new_zeros(x[:,:,:12].shape)
        features = prepare(x,base,b,base,support,rates,self.arm)
        d, _ = self.net(*features,"parallel")
        return base+d


def audit():
    fold, seed = 0, 42
    q, obs = observed("measured")
    m = load_centres("measured")
    assert q["rows"]==m["rows"]
    _, held = fold_arrays(q["rows"],FOLDS[fold])
    report = []
    for head in ("no_support","zero_native"):
        engine = DenseIssue(seed,fold,head)
        for rate in (1,2):
            j = next(i for i in held if q["rows"][i]["rate"]==rate)
            clip = q["x"][j:j+1].cuda().contiguous()
            h = m["anchor"][j:j+1]
            c = (h+m["mean_native" if engine.native else "mean_history"][j:j+1]).cuda()
            b = (q["shared"]["native"] if engine.native else q["pred"]["42"]["strict_full"])[j:j+1].cuda()
            expect = engine.decode(clip,c,b,None,rate)
            obtained, anchor, millis = engine(clip,rate)
            rel = (obtained-expect).square().mean().sqrt().item()
            base = (anchor-c).square().mean().sqrt().item()
            assert max(rel,base)<.0002
            calls = len(engine.steps)
            assert calls == (4 if engine.native else 0)
            report.append(dict(arm=head,file=q["rows"][j]["file"],rate=rate,denoises=calls,
                               output_rms_m_s=rel,anchor_rms_m_s=base,elapsed_ms=millis))
    dest = ROOT/"online.csv"
    pd.DataFrame(report).to_csv(dest,index=False)
    write(ROOT/"online.json",dict(code=sha_file(__file__),observed=sha_file(obs),fit=sha_file(FIT/"42/receipt.json"),
        new_audit_native_denoises=sum(r["denoises"] for r in report),future_velocity_values_read=0,
        products={dest.name:sha_file(dest)}))
    print(pd.DataFrame(report).to_string(index=False),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation",nargs="?",type=Path)
    parser.add_argument("output",nargs="?",type=Path)
    parser.add_argument("--fold",type=int,default=0)
    parser.add_argument("--rate",type=int,choices=(1,2),default=1)
    parser.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    parser.add_argument("--head",choices=HEADS,default="no_support")
    parser.add_argument("--audit",action="store_true")
    opts = parser.parse_args()
    configure()
    torch.set_num_threads(4)
    if opts.audit:
        audit()
    else:
        if opts.observation is None or opts.output is None:
            parser.error("provide a (2,20,32,64) observation .npy and an output .npy file")
        x = np.load(opts.observation,allow_pickle=False)
        if x.shape != (2,20,32,64) or not np.isfinite(x).all():
            parser.error("observation must have shape (2,20,32,64) and finite physical velocities")
        issued, _, _ = DenseIssue(opts.seed,opts.fold,opts.head)(torch.as_tensor(x[None],device="cuda",dtype=torch.float32),opts.rate)
        with opts.output.open("xb") as dst:
            np.save(dst,issued[0].cpu().numpy(),allow_pickle=False)
