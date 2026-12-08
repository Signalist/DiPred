"""Score matched observation signs on original-separated and already opened panels."""

from pathlib import Path

import numpy as np
import pandas as pd

from audit_exact_originals import draws, interval
from blend_data import HERE
from fit_blend import OUT as FIT, SEEDS
from fit_phase import GZIP, save, trusted
from fit_sign_controls import ARMS as TESTS, OUT as CONTROLS
from kinematics_data import digest
from replay_sim import OUT as SIM
from score_blend import KEYS, PAIRED, file_view, read
from score_phase import pairs

OUT=HERE/"score_signs"


def from_fits(kind):
    raw,pointers=[],{}
    for seed in SEEDS:
        for fold in (range(4) if kind=="source" else ["deployment"]):
            a,b=FIT/str(seed)/str(fold),CONTROLS/str(seed)/str(fold)
            pointers[f"{seed}/{fold}"]=[digest(p/"receipt.json") for p in (a,b)]
            raw.append(read(a,"physical_leads.csv.gz").query('arm in ["signed","motion","base_only","observations","scalar","fixed_blend"]'))
            raw.append(read(b,"physical_leads.csv.gz"))
    return file_view(pd.concat(raw,ignore_index=True)),pointers


def score(kind,data,pointers):
    directory=OUT/kind
    directory.mkdir(exist_ok=True)
    assert data.groupby(KEYS[:-1]).seed.nunique().eq(len(SEEDS)).all()
    average=data.groupby(KEYS[:-1])[PAIRED].mean().reset_index().assign(seed="mean_seed")
    full=pd.concat((data.assign(seed=lambda z:z.seed.astype(str)),average),ignore_index=True)
    full.to_csv(directory/"file_metrics.csv.gz",index=False,compression=GZIP)
    full.groupby([*KEYS[:5],"seed"])[PAIRED].mean().reset_index().to_csv(directory/"absolute.csv",index=False)
    rows,cache,rng=[],{},np.random.default_rng(669829)
    for key,p in full.groupby([*KEYS[:4],"seed"]):
        by={a:v.set_index("file").sort_index() for a,v in p.groupby("arm")}
        for name in ("signed",*TESTS):
            for ref in (*TESTS,"motion","fixed_blend","history_signed","history","native_staged"):
                if name==ref or ref not in by:
                    continue
                a,b=by[name],by[ref]
                assert a.index.equals(b.index)
                n=len(a)
                for m in PAIRED:
                    item=pairs(a,b,m,rng)
                    if not item:
                        continue
                    if key[-1]=="mean_seed" and key[3]=="pooled" and 3<=n<=10:
                        if n not in cache:
                            cache[n]=draws(n)
                        item["group_lo"],item["group_hi"]=interval(a[m].to_numpy(),b[m].to_numpy(),*cache[n])
                    rows.append(dict(zip([*KEYS[:4],"seed"],key),arm=name,reference=ref,metric=m,**item))
    q=pd.DataFrame(rows)
    q.to_csv(directory/"paired.csv",index=False)
    save(directory,seeds=list(SEEDS),kind=kind,inputs=pointers,new_native_denoises=0,new_confirmation_opened=0)
    print(kind,flush=True)
    print(q.query('arm=="signed" and rate=="pooled" and seed=="mean_seed" and checkpoint==480 and metric=="mse"')[
          ["domain","panel","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    for kind in ("source","development"):
        score(kind,*from_fits(kind))
    p=SIM/"results"
    score("simulation",read(p,"file_metrics.csv.gz",),
          {"simulation":digest(p/"receipt.json")})
    save(OUT,code=digest(Path(__file__)),seeds=list(SEEDS),kinds=["source","development","simulation"],
         scores={k:digest(OUT/k/"receipt.json") for k in ("source","development","simulation")},
         new_native_denoises=0,new_confirmation_opened=0)
