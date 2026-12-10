"""Make per-medium terminal forecasts for genuine nested source calibration."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from crosslead_hidden import indexed_fields, normalize
from data_band import MatchedWindows
from fit_hidden import read_fields, train
from fit_horizon_state import save_receipt, verify
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids, ordered_draws
from prepare_prefix_direction import ROOT, terminal_inputs
from ridge_data import FOLDS
from run_innovations import read_json
from train_clock import fit as clock_fit
from train_prefix import configure

OUT = ROOT / "nested"
MEDIA = ("measured", "numerical")
UPDATES = 960


def groups(matching, table):
    pair_groups = table.groupby("pair").group.first()
    assert table.groupby("pair").group.nunique().eq(1).all()
    common = sorted(pair_groups.unique())
    assert len(common)==8
    # Interleave activity conditions without using any target outcome.
    halves = [list(map(int,common[shift::2])) for shift in (0,1)]
    matches = [{k:matching[k] for k in matching if pair_groups[k] in half} for half in halves]
    assert sum(map(len,matches)) == len(matching)
    return matches, halves


def restore_scales(path):
    note = verify(path)
    weight = path / "scale.pt"
    assert sha_file(weight)==note["products"][weight.name]
    return tuple(tuple(t.cuda() for t in q) for q in torch.load(weight,map_location="cpu",weights_only=True))


def run(seed, smoke):
    torch.backends.cuda.matmul.allow_tf32=False
    data, hidden = MatchedWindows(), HiddenArchive()
    root = OUT / str(seed)
    if not smoke:
        root.mkdir(exist_ok=True,parents=True)
    folds = {}
    for f, held in enumerate(FOLDS):
        a,b,_,matching,table,*_ = data.fold(f)
        n = len(a.data["rows"])
        splits, re = groups(matching,table)
        specs = {}
        for part in range(2):
            source = splits[part]
            check = splits[1-part]
            sample, test = matched_ids(source,n), matched_ids(check,n)
            order = ordered_draws(source,n,UPDATES,seed+f+part*37)
            receipts = {}
            for medium,p,shift in (("measured",a,0),("numerical",b,n)):
                indices = [i-shift for i in sample[medium]]
                held_ids = [i-shift for i in test[medium]]
                roster = p.data["rows"].iloc[indices]
                valid = p.data["rows"].iloc[held_ids]
                assert sorted(roster.group.unique())==re[part]
                assert sorted(valid.group.unique())==re[1-part]
                assert set(roster.file).isdisjoint(valid.file) and set(roster.group).isdisjoint(held)
                x,other = (p.data["x"][ids] for ids in (indices,held_ids))
                x_keys,other_keys = tensor_keys(x),tensor_keys(other)
                assert set(x_keys).isdisjoint(other_keys)
                directory = root/f"{f}/{part}/{medium}"
                definition = directory/"definition.json"
                model = directory/"state"
                identity = dict(code=sha_file(__file__),native=sha_file(RECORD/"receipt.json"),source=data.provenance,
                                seed=seed,outer=f,inner=part,outer_groups=list(held),fit_groups=re[part],
                                held_groups=re[1-part],source_medium=medium,fit_samples=x_keys,
                                held_samples=other_keys,updates=UPDATES)
                if not smoke:
                    model.mkdir(exist_ok=True,parents=True)
                    if not definition.exists():
                        write(definition,identity)
                    assert read_json(definition)==identity
                scales = normalize(indexed_fields(read_fields(p,hidden,indices)))
                features = terminal_inputs(p,hidden,scales,indices)
                compact = {i:j for j,i in enumerate(sample[medium])}
                orders = [[compact[i] for i in batch] for batch in order[medium]]
                base,truth = p.base()[indices],p.data["y"][indices]
                if smoke:
                    train(model,"hidden_aligned",features,base,truth,orders[:4],seed,None,[],True)
                    print("nested terminal information/gradient check",f,part,medium,len(indices),len(held_ids),flush=True)
                    continue
                scale_file = directory/"scale.pt"
                if not scale_file.exists():
                    torch.save(tuple(tuple(t.cpu() for t in q) for q in scales),scale_file)
                if medium=="measured":
                    paired = sorted({(r[0],r[1]) for r in orders})
                    left,right = zip(*paired)
                    torch.testing.assert_close(x[list(left),:,1::2],x[list(right),:,-10:],
                                               rtol=0,atol=0)
                    clock_fit(model,"clock_matched",features,base,truth,orders,
                              [[1,2,3,0] for _ in orders],seed,sha_file(definition),[])
                else:
                    train(model,"hidden_aligned",features,base,truth,orders,seed,sha_file(definition),[],False)
                pd.concat((roster.assign(use="fit",observed_sha256=x_keys),
                           valid.assign(use="held",observed_sha256=other_keys)),ignore_index=True
                          ).to_csv(directory/"roster.csv",index=False)
                save_receipt(directory,"receipt.json",state=sha_file(model/"receipt.json"),fit_groups=re[part],
                             held_groups=re[1-part],updates=UPDATES,new_native_denoises=0,new_confirmation_opened=0)
                receipts[medium] = sha_file(directory/"receipt.json")
                print("nested terminal sources",seed,f,part,medium,len(indices),len(held_ids),flush=True)
            specs[str(part)] = receipts
        if smoke:
            break
        directory = root/str(f)
        save_receipt(directory,"receipt.json",splits=re,models=specs,new_native_denoises=0,new_confirmation_opened=0)
        folds[str(f)] = sha_file(directory/"receipt.json")
    if not smoke:
        save_receipt(root,"receipt.json",folds=folds,updates=len(folds)*4*UPDATES,
                     new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    cli.add_argument("--smoke",action="store_true")
    args = cli.parse_args()
    configure()
    run(args.seed,args.smoke)
