"""Issue all measured reference fields with the correct outer-fold weights."""
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from acquire import fingerprint,save
from acquire_poitiers import CACHE,sha_file,write
from condition_issue import directions,native_defaults
from fit_rotating import LOCK as SCREEN,ROOT
from issue_centres import OUTPUT,load_centres,means,observed
from issue_history_response import PureHistory
from mean_control import OUT as HISTORY_MEAN
from point_decompose import OUT as POINT_MEAN
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from train_prefix import configure

OUT=ROOT/"outer_anchor"


def archive(fold):
    return CACHE/f"rotating-outer-mean-v1-{sha_file(ROOT/'OUTER_ANCHOR.md')[:12]}-{fold}.pt"


def load_outer(fold):
    f=archive(fold)
    proof=read_json(OUT/"receipt.json")
    assert proof["archives"][str(fold)]==sha_file(f)
    return torch.load(f,map_location="cpu",weights_only=False)


@torch.no_grad()
def main():
    configure()
    torch.set_num_threads(4)
    native_defaults()
    OUT.mkdir(exist_ok=True)
    obs,path=observed("measured")
    centred=load_centres("measured")
    assert obs["rows"]==centred["rows"]
    u=obs["shared"]["strong_state_history"]
    p=torch.stack([v["strict_full"] for v in obs["pred"].values()]).mean(0)
    bindings={}
    ledger=[]
    for fold,group in enumerate(FOLDS):
        target=archive(fold)
        checkpoint1=POINT_MEAN/f"{fold}_42_point_mean"/"receipt.json"
        checkpoint2=HISTORY_MEAN/f"{fold}_42_history_mean"/"receipt.json"
        model_id={"native":sha_file(checkpoint1),"pure":sha_file(checkpoint2)}
        accepted=OUT/f"fold{fold}.json"
        fit,held=fold_arrays(obs["rows"],group)
        assert set(fit).isdisjoint(held)
        if accepted.exists():
            r=read_json(accepted)
            assert r["cache"]==sha_file(target) and r["source"]==sha_file(path)
            assert r["origin"]==sha_file(OUTPUT) and r["code"]==sha_file(__file__)
            bindings[str(fold)]=r["cache"]
            ledger.extend(r["ledger"])
            continue
        h=PureHistory(fold)
        issued={"native":centred["anchor"]+centred["mean_native"],"pure":centred["anchor"]+centred["mean_history"]}
        fold_ledger=[]
        for rate in (1,2):
            slots=[i for i in fit if obs["rows"][i]["rate"]==rate]
            for first in range(0,len(slots),4):
                ids=slots[first:first+4]
                x=obs["x"][ids].cuda().contiguous()
                b=obs["shared"]["native"][ids].cuda()
                proxy=p[ids].cuda()
                start=perf_counter()
                anchor=h.point(x,u[ids].cuda(),proxy,rate)
                secant=h.secant(x,rate,directions(x,h.path.helper)["aligned"])
                mn,mh=means((x,b,[{"rate":rate} for _ in ids]),anchor,proxy,u[ids].cuda(),secant,fold,h.path.helper)
                torch.cuda.synchronize()
                ms=(perf_counter()-start)*1000
                issued["native"][ids]=(anchor+mn).cpu()
                issued["pure"][ids]=(anchor+mh).cpu()
                fold_ledger.extend(dict(fold=fold,rate=rate,file=obs["rows"][i]["file"],index=i,
                                        batch_ms=ms,native_denoises=0,history_secants=2) for i in ids)
        assert {q["index"] for q in fold_ledger}==set(fit)
        assert all(torch.isfinite(a).all() for a in issued.values())
        save(dict(issued,fit=fit,held=held,observations=[fingerprint(x) for x in obs["x"]]),target)
        bindings[str(fold)]=sha_file(target)
        ledger.extend(fold_ledger)
        write(accepted,dict(cache=bindings[str(fold)],source=sha_file(path),origin=sha_file(OUTPUT),code=sha_file(__file__),
                            folded_mean_models=model_id,ledger=fold_ledger))
        print("measured outer fold",fold,"training references issued",len(fit),flush=True)
    t=OUT/"ledger.csv"
    pd.DataFrame(ledger).to_csv(t,index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),protocol=sha_file(ROOT/"OUTER_ANCHOR.md"),
          previous=sha_file(OUTPUT),screen=sha_file(SCREEN),target_values_read=0,
          history_secants=sum(z["history_secants"] for z in ledger),native_denoises=0,archives=bindings,
          folds={str(f):sha_file(OUT/f"fold{f}.json") for f in range(len(FOLDS))},table=sha_file(t)))


if __name__=="__main__":
    main()
