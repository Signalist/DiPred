"""Issue one 20-frame deployment forecast with a pure-history reference and optional Native query."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from build_issue import aux_full, short_forecasts
from cadence_data import Native
from episode_data import Support
from fit_components import ANCHOR, ARMS, HISTORY, NATIVE, OUT as FIT, ROOT, STEPS, features, prediction, restore
from history_basis import native_defaults
from issue_cylinder_state import TIMES
from issue_training_windows import previous
from native_components_history import SEEDS, replay
from projected_phase import short_issues
from ridge_data import FOLDS
from run_innovations import read_json
from strict_motion_band import StrictIssue
from train_prefix import configure


class ComponentIssue:
    def __init__(self, arm, seed, fold):
        self.arm = arm
        base = FIT/str(seed)
        key = f"{fold}/{arm}"
        assert sha_file(base/key/"receipt.json") == read_json(base/"receipt.json")["fits"][key]
        self.net = restore(base/key,STEPS[-1])
        self.history = {s:StrictIssue(s) for s in SEEDS}
        self.helper = Support()
        self.native = None if arm=="history_query" else Native()

    def decode(self, x, refs, rate):
        data = dict(x=x, refs=refs, rows=pd.DataFrame({"rate":[rate]*len(x)}),
                    hindcast=short_issues(x,self.helper))
        center,v = features(data,self.arm)
        return prediction(self.net,center,v)

    @torch.no_grad()
    def issue_native(self, x):
        steps = []
        native_defaults()
        hook = self.native.net.net.register_forward_pre_hook(lambda _,a:steps.append(int(a[1][0])))
        try:
            result = self.native(x)
        finally:
            hook.remove()
        assert steps == TIMES
        return result, len(steps)

    def __call__(self, x, rate):
        if x.shape!=(1,2,20,32,64) or not x.isfinite().all() or rate not in (1,2):
            raise ValueError("expected one finite physical 20-frame history and a registered sampling interval")
        native_defaults()
        past, aux = short_forecasts(x,self.helper).cuda(), aux_full(x,self.helper).cuda()
        with torch.enable_grad():
            h = [replay(m,x,rate,past,aux).cuda() for m in self.history.values()]
        refs = {HISTORY:h[0],ANCHOR:torch.stack(h).mean(0)}
        calls = 0
        if self.native is not None:
            refs[NATIVE], calls = self.issue_native(x)
        return self.decode(x,refs,rate),calls


def audit():
    data,note = previous()
    assert "y" not in data
    arms = ("native_dynamic","history_query")
    folder = FIT/"42"
    ledger = []
    for arm in arms:
        issue = ComponentIssue(arm,42,0)
        for rate in (1,2):
            i = next(j for j,r in enumerate(data["rows"]) if r["group"] in FOLDS[0] and r["rate"]==rate)
            x = data["x"][i:i+1].cuda().contiguous()
            issued = [v["strict_full"][i:i+1].cuda() for v in data["predictions"].values()]
            refs = {HISTORY:issued[0],ANCHOR:torch.stack(issued).mean(0),
                    NATIVE:data["shared"]["native"][i:i+1].cuda()}
            expected = issue.decode(x,refs,rate)
            torch.cuda.synchronize()
            start = perf_counter()
            actual,calls = issue(x,rate)
            torch.cuda.synchronize()
            elapsed = 1000*(perf_counter()-start)
            rms = (expected-actual).square().mean().sqrt().item()
            assert rms<.0001 and calls==(0 if arm=="history_query" else 4)
            ledger.append(dict(file=data["rows"][i]["file"],rate=rate,arm=arm,calls=calls,
                               pure_history_passes=3,elapsed_ms=elapsed,rms_m_s=rms))
    output = ROOT/"online.csv"
    table = pd.DataFrame(ledger)
    table.to_csv(output,index=False)
    write(ROOT/"online.json",dict(code=sha_file(__file__),fit=sha_file(folder/"receipt.json"),source=note,
        products={output.name:sha_file(output)},target_reads=0,new_native_denoises=int(table.calls.sum()),
        new_confirmation_opened=0))
    print(table.to_string(index=False),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observed",nargs="?",type=Path)
    parser.add_argument("forecast",nargs="?",type=Path)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--fold",type=int,default=0,choices=range(len(FOLDS)))
    parser.add_argument("--rate",type=int,default=1,choices=(1,2))
    parser.add_argument("--arm",choices=ARMS,default="native_dynamic")
    parser.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    configure()
    if args.audit:
        audit()
        return
    if args.observed is None or args.forecast is None:
        parser.error("provide observed and forecast NumPy paths")
    x = np.load(args.observed,allow_pickle=False)
    if x.shape!=(2,20,32,64) or not np.isfinite(x).all():
        parser.error("expected a finite physical history with shape (2,20,32,64)")
    predictor = ComponentIssue(args.arm,args.seed,args.fold)
    pred,_ = predictor(torch.as_tensor(x[None],device="cuda",dtype=torch.float32).contiguous(),args.rate)
    with args.forecast.open("xb") as f:
        np.save(f,pred[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
