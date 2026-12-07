"""Isolate redistribution at fixed weights, and compare matched retraining."""
import argparse

import pandas as pd
import torch

from acquire_poitiers import sha_file
from balanced_match import BalancedMatcher,usage
from data_band import MatchedWindows
from fit_balance import restore
from fit_episode import strategy
from fit_horizon_state import save_receipt
from fit_match import ROOT,load,pack
from hidden_cache import HiddenArchive,RECORD
from ridge_data import FOLDS
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from train_prefix import configure


@torch.inference_mode()
def run(role):
    torch.backends.cuda.matmul.allow_tf32=False
    bank,archive=MatchedWindows(),HiddenArchive()
    out=ROOT/"reuse"/role
    out.mkdir(exist_ok=True,parents=True)
    original=ROOT/"fits"/f"{role}_42"
    alternate=ROOT/"balance"/f"{role}_42"
    rows=[]
    for f,_ in enumerate(FOLDS):
        _,_,targets,_,_,cutoff,*_=bank.fold(f)
        anchor,proxy=strategy(role,f,42,cutoff)
        p=original/str(f)/"patch_match"
        q=alternate/str(f)/"balanced_aligned"
        assert sha_file(p/"receipt.json")==read_json(original/"receipt.json")["fits"][f"{f}/patch_match"]
        assert sha_file(q/"receipt.json")==read_json(alternate/"receipt.json")["fits"][f"{f}/balanced_aligned"]
        matcher=load(p,480)
        replace=BalancedMatcher().cuda().eval()
        replace.load_state_dict(matcher.state_dict())
        fit=restore(q,480)
        arms=[("independent",matcher,"patch_match"),("same_weight_balance",replace,"balanced_aligned"),
              ("same_weight_shift",replace,"balanced_displaced"),("retrained_balance",fit,"balanced_aligned")]
        for target in targets:
            u=pack(target,slice(None),archive,anchor,proxy)
            y=target.data["y"]
            meta=target.data["rows"][["file","rate","group","boundary"]].to_dict("records")
            for name,net,arm in arms:
                packs=[]
                for idx in torch.arange(len(u)).split(6):
                    delta,_,w=net(*u.view(idx,arm))
                    distribution=usage(w)
                    loss=(u.anchor[idx]+delta-y[idx]).square().mean((1,2,3,4))
                    center=w.unflatten(-1,(6,9))[...,4].sum(-1).mean((1,2,3))
                    spread=distribution.var(-1).mean((1,2))
                    top=distribution.amax(-1).mean((1,2))
                    packs.append(torch.stack((loss,center,spread,top),dim=1).cpu())
                for tags,(mse,center,spread,top) in zip(meta,torch.cat(packs).tolist()):
                    rows.append(dict(**tags,scope=target.scope,fold=f,arm=name,mse=mse,center_mass=center,
                                     reuse_variance=spread,largest_usage=top))
        print("fixed state weights compared with matched retraining",role,f,flush=True)
    data=pd.DataFrame(rows)
    data.to_csv(out/"file_windows.csv",index=False)
    cols=["mse","center_mass","reuse_variance","largest_usage"]
    keys=["scope","rate","arm"]
    data.groupby(keys+["file"])[cols].mean().groupby(level=keys).mean().to_csv(out/"average.csv")
    stats=[]
    for (scope,rate),v in data.groupby(["scope","rate"]):
        q=v.groupby(["group","file","arm"]).mse.mean().unstack("arm")
        for arm in q:
            if arm!="independent":
                stats.append(dict(scope=scope,rate=rate,arm=arm,reference="independent",**boot(q[[arm,"independent"]],gain)))
    pd.DataFrame(stats).to_csv(out/"paired.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),source=bank.provenance,
                 native=sha_file(RECORD/"receipt.json"),weights={p.parent.name:sha_file(p/"receipt.json") for p in
                 (original,alternate)},new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=("mixed","measured"),default="mixed")
    a=cli.parse_args()
    configure()
    run(a.role)
