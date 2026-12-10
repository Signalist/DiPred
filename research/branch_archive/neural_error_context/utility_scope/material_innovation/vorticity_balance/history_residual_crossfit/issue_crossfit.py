"""Run the registered corrector with an observed window and an explicit checkpoint."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from crossfit_readout import LOCK, ROOT, folder as group_directory, readout
from issue_attention import Forecast as FrozenHistoryPath
from leave_file import path as file_directory
from matched_modality import paths, validate
from mixed_anchors import folder as mixed_directory
from replicate_mixed import folder as repeated_directory
from ridge_data import FOLDS
from train_prefix import configure

RECIPES=("group_cross","file_cross","mixed_cross","mixed_seen")


def directory(recipe, seed, fold, mode):
    if recipe=="group_cross":
        return group_directory(seed,fold,f"crossfit_{mode}")
    if recipe=="file_cross":
        assert seed==42
        return file_directory(fold,"crossfit",mode)
    label="cross_and_seen" if recipe=="mixed_cross" else "seen_and_outer"
    return mixed_directory(fold,label,mode) if seed==42 else repeated_directory(fold,label,mode,seed)


class Forecast(FrozenHistoryPath):
    def __init__(self,recipe,mode,fold,seed):
        super().__init__("signed" if mode=="native" else "zero_native",fold,seed)
        self.checkpoint=directory(recipe,seed,fold,mode)

    @torch.no_grad()
    def read(self,x,h,p,b,rate):
        center,q=self.features(x,h,p,b,rate)
        return readout(q,center,self.checkpoint,320)


def audit():
    observed,_=paths()
    validate(observed)
    packet=torch.load(observed,map_location="cpu",weights_only=False)
    old=pd.DataFrame(packet["rows"])
    candidates=old[old.group.astype(int).isin(FOLDS[0])].drop_duplicates("rate")
    trace=[]
    for mode in ("native","zero"):
        model=Forecast("mixed_seen",mode,0,42)
        for j,row in candidates.iterrows():
            i=slice(j,j+1)
            x=packet["x"][i].cuda().contiguous()
            h=packet["shared"]["strong_state_history"][i].cuda()
            p=torch.stack([v["strict_full"][i] for v in packet["pred"].values()]).mean(0).cuda()
            b=p if mode=="zero" else packet["shared"]["native"][i].cuda()
            rate=int(row.rate)
            torch.cuda.synchronize()
            start=perf_counter()
            result=model(x,rate)
            torch.cuda.synchronize()
            elapsed=1000*(perf_counter()-start)
            ref=model.read(x,h,p,b,rate)
            drift=(result-ref).abs()
            trace.append(dict(mode=mode,file=row.file,actual_rate=rate,denoises=model.denoises,
                              issue_ms=elapsed,rmse=drift.square().mean().sqrt().item(),max_abs=drift.max().item()))
    table=pd.DataFrame(trace)
    assert len(table)==4 and sorted(table.denoises.to_list())==[0,0,4,4]
    assert table.rmse.lt(1e-3).all() and table.max_abs.lt(.006).all()
    path=ROOT/"issue_audit.csv"
    table.to_csv(path,index=False)
    write(ROOT/"issue_audit.json",dict(code=sha_file(__file__),fit=sha_file(LOCK),issue=sha_file(observed),
         weights={m: sha_file(directory("mixed_seen",42,0,m)/"step320.pt") for m in ("native","zero")},
         evidence=sha_file(path),windows=len(table),target_reads=0,denoises=int(table.denoises.sum())))
    print(table.to_string(index=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path,nargs="?")
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--recipe",choices=RECIPES,default="mixed_seen")
    p.add_argument("--mode",choices=("native","zero"),default="native")
    p.add_argument("--seed",type=int,choices=(7,42,109),default=42)
    p.add_argument("--fold",type=int,choices=range(len(FOLDS)),default=0)
    p.add_argument("--rate",type=int,choices=(1,2),default=2)
    p.add_argument("--audit",action="store_true")
    args=p.parse_args()
    configure()
    if args.audit:
        audit()
        return
    if args.input is None or args.output is None:
        p.error("input and output paths are required")
    frame=torch.as_tensor(np.load(args.input,allow_pickle=False),dtype=torch.float32,device="cuda")
    assert frame.shape==(2,20,32,64)
    model=Forecast(args.recipe,args.mode,args.fold,args.seed)
    pred=model(frame.unsqueeze(0).contiguous(),args.rate)[0].numpy()
    np.save(args.output,pred,allow_pickle=False)


if __name__=="__main__":
    main()
