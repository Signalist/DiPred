"""Contrast directions of held-out forecast utility with directions of residual magnitude."""
import argparse
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from diagnose_pair import join, matrices, moment, pack, prediction, ridge, weights
from fit_episode import strategy
from fit_horizon_state import save_receipt
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from ridge_data import FOLDS
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
RANKS = (4,8,12,20)


def fit_ridge(data, fit, mode):
    return tuple(ridge(data,fit,i,mode) for i in (0,1))


def held_utility(data, fit, score, mode):
    w = weights(data,score)
    additive = []
    for i, model in enumerate(fit_ridge(data,fit,mode)):
        delta = prediction(model,data.features[mode][i][score])
        true = data.residual[i][score]
        cross = moment(true,delta,w)
        additive.append(cross+cross.mT-moment(delta,delta,w))
    return torch.stack(additive).mean(0)


def learn(data, mask):
    groups = sorted(data.rows.group.unique())
    halves = data.rows.group.isin(groups[::2]).to_numpy()
    assert halves.any() and not halves.all()
    abstract = matrices(data,mask)
    measures = {f"true_{k}":v for k,v in abstract.items()}
    for k in ("signed","absolute"):
        one,two = (held_utility(data,h,~h,k) for h in (halves,~halves))
        measures[f"validated_{k}"] = (one+two)/2
        measures[f"one_half_{k}"] = one
    fits = {k:fit_ridge(data,mask,k) for k in ("signed","absolute")}
    eigenspaces = {k:torch.linalg.eigh(v)[1] for k,v in measures.items()}
    return fits,eigenspaces


def evaluate(panel, step, external, fits, axes, out):
    for kind, models in fits.items():
        for i,m in enumerate(models):
            delta = prediction(m,panel.features[kind][i])
            y = panel.residual[i]
            base = y.square().mean((1,2))
            free = (delta-y).square().mean((1,2))
            for axis,v in axes.items():
                for rank in RANKS:
                    q = v[:,-rank:]
                    selected = delta@q@q.mT
                    projected = (y-selected).square().mean((1,2))
                    alignment = 2*(y*selected).mean((1,2))
                    energy = selected.square().mean((1,2))
                    torch.testing.assert_close(base-alignment+energy,projected,atol=1e-11,rtol=1e-8)
                    if rank==20:
                        torch.testing.assert_close(free,projected,atol=1e-11,rtol=1e-8)
                    tab = torch.stack((base,free,projected,alignment,energy),dim=1).cpu().tolist()
                    for meta,vals in zip(panel.rows.itertuples(index=False),tab):
                        out.append(dict(file=meta.file,group=meta.group,boundary=meta.boundary,scope=external,
                                        fold=step,rate=i+1,features=kind,subspace=axis,rank=rank,
                                        base=vals[0],free=vals[1],mse=vals[2],alignment=vals[3],energy=vals[4]))


@torch.inference_mode()
def run(role):
    torch.backends.cuda.matmul.allow_tf32 = False
    bank,archive=MatchedWindows(),HiddenArchive()
    out = ROOT/"predictable"/role
    out.mkdir(exist_ok=True,parents=True)
    rows = []
    for fold,_ in enumerate(FOLDS):
        a,b,panels,matches,_,cutoff,*_ = bank.fold(fold)
        size = len(a.data["rows"])
        ids = matched_ids(matches,size)
        selection = [(a,ids["measured"]),(b,[i-size for i in ids["numerical"]])]
        selection = selection if role=="mixed" else selection[:1]
        c,aux = strategy(role,fold,42,cutoff)
        train = join([pack(p,i,archive,c,aux,True) for p,i in selection])
        seen = {s for p,ix in selection for s in tensor_keys(p.data["x"][ix])}
        fits, axes = learn(train,train.rows.file.notna().to_numpy())
        for p in panels:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            test = pack(p,slice(None),archive,c,aux,True)
            evaluate(test,fold,p.scope,fits,axes,rows)
        print("source-half validated directions",role,fold,flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out/"originals.csv.gz",index=False,compression=GZIP)
    keys = ["scope","rate","features","subspace","rank"]
    vals = ["base","free","mse","alignment","energy"]
    s = df.groupby(keys+["file"])[vals].mean().groupby(level=keys).mean()
    s.assign(risk_gain_pct=100*(1-s.mse/s.base),against_free_pct=100*(1-s.mse/s.free)).to_csv(out/"summary.csv")
    save_receipt(out,"receipt.json",code=sha_file(__file__),cache=sha_file(RECORD/"receipt.json"),
                 data=bank.provenance,builder=sha_file(ROOT/"diagnose_pair.py"),ranks=RANKS,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role",choices=("mixed","measured"),default="mixed")
    args=parser.parse_args()
    configure()
    run(args.role)
