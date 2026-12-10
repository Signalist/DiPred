"""Issue the published 20-frame forecast and its optional learned correction from past observations."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from episode_data import Support
from fit_operator import DIFFERENCE, OUT as FIT, ROOT, STEPS, restore
from issue_prospective_band import Forecaster, TIMES
from issue_training_windows import previous
from local_context_operator import ARMS, observed_features, query_features
from native_components_history import SEEDS
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure


class OperatorIssue:
    def __init__(self,arm,fold,seed,difference=False):
        self.arm = arm
        model = (DIFFERENCE if difference else FIT)/str(seed)
        key = f"{fold}/{arm}"
        assert sha_file(model/key/"receipt.json")==read_json(model/"receipt.json")["fits"][key]
        self.corrector = restore(model/key,STEPS[-1],difference)
        self.base = Forecaster()
        self.support = Support()

    @torch.inference_mode()
    def read(self,x,center,history,native,rate):
        p = observed_features(x,self.support)
        q = query_features(x,center,history,native,x.new_full((len(x),),rate))
        d,_ = self.corrector(*p,*q,self.arm)
        return (center+d).cpu()

    def __call__(self,x,rate):
        if x.shape!=(1,2,20,32,64) or not x.isfinite().all() or rate not in (1,2):
            raise ValueError("expected one finite physical history and a registered rate")
        common,refs = self.base(x,rate)
        assert self.base.spatial.engine.steps==TIMES and self.base.spatial.engine.reference.denoises==4
        assert all(model.pure_history.spatial.engine.steps==[] for model in self.base.seed.values())
        v,h = (torch.stack([refs[str(s)][k] for s in SEEDS]).mean(0).cuda() for k in ("full","strict_full"))
        return self.read(x,v,h,common["native"].cuda(),rate)


def audit(difference):
    frozen, note = previous()
    assert "y" not in frozen
    model = OperatorIssue("solve_aligned",0,42,difference)
    result=[]
    for rate in (1,2):
        j = next(i for i,r in enumerate(frozen["rows"]) if r["group"] in FOLDS[0] and r["rate"]==rate)
        i = slice(j,j+1)
        x = frozen["x"][i].cuda().contiguous()
        v,h = (torch.stack([frozen["predictions"][str(s)][k][i] for s in SEEDS]).mean(0).cuda()
               for k in ("full","strict_full"))
        n = frozen["shared"]["native"][i].cuda()
        expected = model.read(x,v,h,n,rate)
        torch.cuda.synchronize()
        start = perf_counter()
        actual = model(x,rate)
        torch.cuda.synchronize()
        time_ms = 1000*(perf_counter()-start)
        rms = (actual-expected).square().mean().sqrt().item()
        assert rms<.0001
        result.append(dict(file=frozen["rows"][j]["file"],rate=rate,
                           calls=model.base.spatial.engine.reference.denoises,elapsed_ms=time_ms,rms_m_s=rms))
    out = DIFFERENCE if difference else ROOT
    path = out/"online.csv"
    table = pd.DataFrame(result)
    table.to_csv(path,index=False)
    fit = (DIFFERENCE if difference else FIT)/"42/receipt.json"
    write(out/"online.json",dict(code=sha_file(__file__),fit=sha_file(fit),previous=note,target_reads=0,
        new_native_denoises=int(table.calls.sum()),new_confirmation_opened=0,products={path.name:sha_file(path)}))
    print(table.to_string(index=False),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observed",nargs="?",type=Path)
    parser.add_argument("forecast",nargs="?",type=Path)
    parser.add_argument("--fold",type=int,default=0,choices=range(len(FOLDS)))
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--rate",type=int,default=2,choices=(1,2))
    parser.add_argument("--arm",choices=ARMS,default="solve_aligned")
    parser.add_argument("--difference",action="store_true")
    parser.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    configure()
    if args.audit:
        audit(args.difference)
        return
    if args.observed is None or args.forecast is None:
        parser.error("provide observed and forecast NumPy paths")
    if args.difference and args.arm=="solve_blank":
        parser.error("the neutral difference is the frozen released forecast")
    x = np.load(args.observed,allow_pickle=False)
    if x.shape!=(2,20,32,64) or not np.isfinite(x).all():
        parser.error("expected a finite physical velocity history")
    predictor = OperatorIssue(args.arm,args.fold,args.seed,args.difference)
    y = predictor(torch.as_tensor(x[None],device="cuda",dtype=torch.float32).contiguous(),args.rate)
    with args.forecast.open("xb") as output:
        np.save(output,y[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
