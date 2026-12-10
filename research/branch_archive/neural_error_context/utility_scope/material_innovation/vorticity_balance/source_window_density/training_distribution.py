"""Describe observed variation and frozen-reference target differences across training windows."""
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from canonical_fields import source
from prepare_density import ISSUED, ROOT, TARGET, verified
from run_innovations import read_json
from train_prefix import configure


OUT = ROOT/"training_distribution"


def squared(x):
    return x.square().mean((1,2,3,4))


@torch.no_grad()
def join(rows, x, y, base, native, fold, partition):
    clock = torch.as_tensor(rows.rate.to_numpy(),device=x.device)
    sampled = torch.where(clock[:,None,None,None,None].eq(1),x[:,:,1::2],x[:,:,-10:])
    movement = sampled.diff(dim=2)
    e = y-base
    mean = e.mean(2,keepdim=True)
    diff = native-base
    moving = diff-diff.mean(2,keepdim=True)
    dynamic = e-mean
    fields = dict(observed_common_lag=squared(movement),window_mean_sq=squared(sampled.mean(2,keepdim=True)),
        frozen_mse=squared(e), frozen_dynamic_mse=squared(dynamic), frozen_mean_mse=squared(mean),
        native_gap_mse=squared(diff), native_dynamic_gap_mse=squared(moving),
        native_dynamic_twice_dot=(2*dynamic*moving).mean((1,2,3,4)))
    return rows[["file","group","boundary","rate"]].reset_index(drop=True).assign(fold=fold,partition=partition,
                  **{k:v.cpu().numpy() for k,v in fields.items()})


def main():
    configure()
    torch.set_num_threads(4)
    prior, records, stamps = source()
    old = prior["old"]
    assert read_json(TARGET)["issue"]==sha_file(ISSUED)
    new, target = verified(ISSUED,"issued"), verified(TARGET,"targets")
    assert new["rows"]==target["rows"]
    added = pd.DataFrame(new["rows"])
    report = []
    for fold,(fit,_,base,_) in records.items():
        anchor = new["anchors"][str(fold)]
        k = anchor["indices"]
        report.append(join(old["rows"].iloc[fit],old["x"][fit],old["y"][fit],base[fit,0],
                           old["refs"]["native"][fit],fold,"original"))
        report.append(join(added.iloc[k],new["x"][k],target["y"][k],anchor["fields"][:,0],new["native"][k],fold,"added"))
    raw = pd.concat(report,ignore_index=True)
    key = ["fold","partition","file","group","rate"]
    metrics = list(raw.columns[6:])
    equal = raw.groupby(key,as_index=False)[metrics].mean()
    summary = equal.groupby(["fold","partition","rate"],as_index=False)[metrics].mean()
    OUT.mkdir(exist_ok=True)
    raw.to_csv(OUT/"windows.csv",index=False)
    summary.to_csv(OUT/"summary.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),issued=sha_file(ISSUED),targets=sha_file(TARGET),
        existing_sources=stamps,new_native_denoises=0,new_confirmation_opened=0,
        products={n:sha_file(OUT/n) for n in ("windows.csv","summary.csv")}))
    print(summary.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
