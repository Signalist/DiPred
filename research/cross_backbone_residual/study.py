"""Source-only model selection. The held streams are scored after the lock is written."""
import json
import pandas as pd
from .data import ARMS,PRIMARY,OUT,Bank,configure,digest,write_json
from .linear import FOLDER,LinearHead
import torch
from .train import SEEDS,SCREEN,WEIGHTS,TRACES,key,restore,stratified,train

def path(b,k,s,tag):
    return WEIGHTS/(key(b,k,s,tag)+".pt")

def val_score(p):
    q=pd.read_csv(TRACES/(p.stem+"-curve.csv"))
    return q.query("role=='validation' and step>0").mse.min()

def main():
    configure()
    # Diagnose the published architecture before ranking the redesigned readouts.
    b="dipred";fit,val=Bank("fit",b),Bank("val",b)
    for k in ("warm","scratch","joint"):
        train(b,k,42,"legacy",fit,val)
    prior=restore(path(b,"warm",42,"legacy"))
    train(b,"joint_ts",42,"legacy",fit,val,prior=prior)
    for n in (1,4,16):
        ix=stratified(fit,fit.warm,n)
        for k in ("scratch","warm","joint","joint_ts"):
            train(b,k,42,f"tiny{n}",fit,val,steps=700,subset=ix,prior=prior,tiny=True)
    del fit,val
    for b in ARMS:
        fit,val=Bank("fit",b),Bank("val",b)
        kinds=SCREEN if b in PRIMARY else ("joint","none","warm")
        for k in kinds:train(b,k,42,"screen",fit,val)
        del fit,val
    ranking={}
    for b in PRIMARY:
        ranking[b]=min(("joint","mean","separate","lead","attention","mem1","mem2","mem4","mem8"),
                       key=lambda k:val_score(path(b,k,42,"screen")))
    write_json(OUT/"screen-selection.json",ranking)
    all_paths=[]
    for b in ARMS:
        fit,val=Bank("fit",b),Bank("val",b)
        for s in SEEDS:
            kinds=["joint","none","warm"]
            if b in PRIMARY:kinds+=["scratch",ranking[b],"state","increment"]
            for k in dict.fromkeys(kinds):
                train(b,k,s,"confirm",fit,val,steps=1500)
            # Stronger source-selected spatial learner versus a same-architecture no-history readout.
            if b in PRIMARY:
                for k in (ranking[b],):
                    train(b,k,s,"matched_none",fit,val,steps=1500)
                    train(b,k,s,"matched_state",fit,val,steps=1500)
        if b in PRIMARY:
            for fraction in (.25,.5):
                # Whole files, nested source-only sets, interleave sorted file names across Re.
                names=sorted({r[0] for r in fit.meta})
                order=__import__("numpy").random.default_rng(512).permutation(names)
                chosen=set(order[:round(len(order)*fraction)])
                ix=[i for i in fit.warm if fit.meta[i][0] in chosen]
                train(b,ranking[b],42,f"files{int(fraction*100)}",fit,val,steps=1500,subset=ix)
            for width in (16,64):
                train(b,ranking[b],42,f"width{width}",fit,val,steps=1500,width=width)
            candidates={k:sum(val_score(path(b,k,s,"confirm")) for s in SEEDS)/len(SEEDS)
                        for k in {ranking[b],"joint"}}
            exact=pd.read_csv(OUT/f"spatial-source-{b}.csv")
            v=exact.query("kind=='spatial_r' and role=='val'")
            candidates["spatial_r"]=v.mse.min()
            best=min(candidates,key=candidates.get)
            write_json(OUT/f"prior-choice-{b}.json",dict(chosen=best,validation=candidates))
            raw=v.raw.iloc[0]
            if candidates[best]<raw:
                for s in SEEDS:
                    prior=(LinearHead(torch.load(FOLDER/(f"{b}-spatial_r-0-ridge.pt"))).cuda()
                           if best=="spatial_r" else restore(path(b,best,s,"confirm")))
                    for k in ("joint_ts","clean_ts"):
                        train(b,k,s,"confirm",fit,val,steps=900,prior=prior)
        del fit,val
    for p in sorted(WEIGHTS.glob("*.pt")):
        tag=p.stem.rsplit("-",1)[-1]
        if not tag.startswith("tiny") and tag not in {"adam","long"}:
            all_paths.append((p.name,digest(p)))
    write_json(OUT/"lock.json",dict(weights=dict(all_paths),selection=ranking,
        rule="Smallest positive validation MSE at recorded checkpoints; zero/raw reported separately."))
if __name__=="__main__":main()
