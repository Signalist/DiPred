"""Rebase only the de-meaned numerical trajectory before an equal-budget refit."""
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from episode_data import Support
from fit_smoother import LOCK as UPSTREAM, OUT as BANK, ROOT, STEPS, fit, load, pattern, predict, preparation, summary, train_data
from issue_centres import OUTPUT as CENTERS, observed
from observed_attention import rows as physical_rows
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_external import GZIP
from smoother_model import ARMS
from train_prefix import configure

OUT=ROOT/"strong_numeric"
LOCK=OUT/"definition.json"
SEED=42


def rebase(p):
    """Keep the same physical window mean when trading up the numerical dynamics."""
    cache,_=observed("numerical")
    x,b=cache["x"].cuda(),cache["shared"]["native"].cuda()
    h=p.fields["strict_full"].cuda()
    old=p.base
    centred=h.double()-h.double().mean(2,keepdim=True)
    p.base=(old.double().mean(2,keepdim=True)+centred).float()
    p.fields["old_mean_center"]=p.fields["frozen_mean"]
    p.fields["frozen_mean"]=p.base.cpu()
    old_history_mean=p.fields["frozen_history_mean"].cuda().double().mean(2,keepdim=True)
    p.fields["frozen_history_mean"]=(old_history_mean+centred).float().cpu()
    p.mean_roundoff=(p.base.double().mean(2)-old.double().mean(2)).abs().max().item()
    assert p.mean_roundoff < 6e-8, p.mean_roundoff
    assert p.inp[0].shape[0]==len(x)
    recorded=p.rows
    assert [(r["file"],r["boundary"],r["rate"]) for r in recorded]==[(r["file"],r["boundary"],r["rate"]) for r in cache["rows"]]
    r=torch.tensor([row["rate"] for row in recorded],device=x.device)
    helper=Support()
    new=[preparation(x[i:i+8].contiguous(),h[i:i+8],h[i:i+8],b[i:i+8],r[i:i+8],helper) for i in range(0,len(x),8)]
    p.inp=tuple(torch.cat([s[k] for s in new]) for k in range(3))
    return p


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    proof=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"ANCHOR.md"),base=sha_file(UPSTREAM),centres=sha_file(CENTERS),
               previous=sha_file(BANK/"mixed"/"receipt.json"),seed=SEED,steps=list(STEPS),
               numerical_dynamics="strict_full; window mean retained")
    if LOCK.exists():
        assert read_json(LOCK)==proof
    else:
        write(LOCK,proof)
    panels,_=load()
    panels["numerical"]=rebase(panels["numerical"])
    panels["measured"].fields["old_mean_center"]=panels["measured"].fields["frozen_mean"]
    raw=[]
    for fold,g in enumerate(FOLDS):
        selection={k:fold_arrays(p.rows,g) for k,p in panels.items()}
        ids={k:v[0] for k,v in selection.items()}
        order=pattern(tuple(len(k) for k in ids.values()),SEED,"mixed")
        for arm in ARMS:
            fit(train_data(panels,ids,arm),order,arm,SEED,OUT/f"{fold}_{SEED}_{arm}")
        for domain,p in panels.items():
            keep=selection[domain][1]
            target=p.target[keep].cpu()
            pair=SimpleNamespace(rows=[p.rows[i] for i in keep],target=target,mask=torch.ones_like(target[:,0],dtype=torch.bool))
            for step in STEPS:
                forecasts={k:v[keep] for k,v in p.fields.items()}
                for arm in ARMS:
                    forecasts[arm]=predict(p.inp[int(arm=="zero_native")][keep],p.inp[2][keep],p.base[keep],
                                           OUT/f"{fold}_{SEED}_{arm}",arm,step)
                forecasts["zero_native_total"]=forecasts["zero_native"]-forecasts["frozen_mean"]+forecasts["frozen_history_mean"]
                raw.extend(dict(q,modality=domain,boundary=pair.rows[j//20%len(keep)]["boundary"])
                           for j,q in enumerate(physical_rows(pair,forecasts,SEED,step)))
        print("strong numerical centre fold",fold,flush=True)
    v=pd.DataFrame(raw)
    keys=["modality","file","origin","rate","checkpoint","seed","arm"]
    assert not v.duplicated([*keys,"lead"]).any() and v.groupby(keys).lead.nunique().eq(20).all()
    v=v.assign(first=v.mse.where(v.lead.eq(1)),early5=v.mse.where(v.lead.le(5)),late5=v.mse.where(v.lead.ge(16)))
    v.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    summary(v,OUT)
    write(OUT/"receipt.json",dict(lock=sha_file(LOCK),rows=len(v),mean_roundoff=panels["numerical"].mean_roundoff,new_denoises=0,updates=len(FOLDS)*len(ARMS)*STEPS[-1],
          fits={p.parent.name:sha_file(p) for p in OUT.glob("*/receipt.json")},
          products={p.name:sha_file(p) for p in OUT.glob("*.csv*")}))


if __name__=="__main__":
    main()
