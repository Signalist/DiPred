"""Complete the add-back point by explicit Native query contrast after the source swap."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_coverage import write
from context_data import SEEDS, SIGNED
from cross_members import METRICS, OUT as CROSS
from crossed_native import fields_for
from fit_dynamic import setup
from fit_members import HERE, STAGES
from fit_phase import GZIP, output_rows, points, save, training, trusted
from fit_regime_coverage import load_source_model
from fit_shear_transfer import HISTORY, HIST_QUERY, OUT as SHEAR, banks
from kinematics_data import digest
from phase_corrector import predict
from score_phase import pairs

OUT = SHEAR/"anchor_query"
HN = "history_native_query"
CORNERS = {"ridge_native_query":SIGNED,"ridge_history_query":HIST_QUERY,"history_only":HISTORY,HN:HN}
CONTRASTS = (("ridge_native_query",HIST_QUERY),(HN,HISTORY),("ridge_native_query",HISTORY),
             ("ridge_native_query",HN),(HN,"strict_history"),(HISTORY,"strict_history"))


def fit(seed,source):
    _,src,fields,held,anchor,weights,identity = source
    previous = SHEAR/str(seed)
    trust = trusted(previous,"draws.csv.gz")
    records = {k:trusted(previous,f"{v}_physical_leads.csv.gz") for k,v in CORNERS.items() if k!=HN}
    receipt = digest(previous/"receipt.json")
    draws = pd.read_csv(previous/"draws.csv.gz").source_index.to_numpy().reshape(STAGES[-1],8)
    out = OUT/str(seed)
    out.mkdir(exist_ok=True)
    definition = out/"definition.json"
    write(definition,dict(code=digest(Path(__file__)),protocol=digest(HERE/"SHEAR_FACTORIAL.md"),source=identity,
                          receipts=receipt,draws=trust["products"]["draws.csv.gz"],seed=seed,loss_scale=weights))
    train = fields_for(fields,src,"strict_history","native")
    dev = [(r,v,fields_for(v,r,"strict_history","native")) for r,v in held]
    y = fields["y"].cuda()
    scale = y.new_tensor([weights[k] for k in src.domain])
    root = out/HN
    training(root,train,y,scale,draws,SIGNED,seed,digest(definition),STAGES)
    raw = []
    for ck in STAGES:
        net = load_source_model(root,train.shared.shape[1],ck)
        for r,v,p in dev:
            output_rows(raw,r,HN,ck,seed,predict(net,p,SIGNED).cpu(),v["y"],v[anchor])
    actual = pd.DataFrame(raw)
    actual.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    result = [points(actual)]
    for k in records:
        earlier = pd.read_csv(previous/f"{CORNERS[k]}_physical_leads.csv.gz",low_memory=False)
        result.append(points(earlier.assign(arm=k)))
    refs = HERE/f"fits_{seed}"
    trusted(refs,"references.csv.gz")
    core = pd.read_csv(refs/"references.csv.gz",low_memory=False).query('arm=="strict_history"')
    baselines = [points(core.assign(checkpoint=stage)) for stage in STAGES]
    a = pd.concat(result+baselines,ignore_index=True).assign(training="shear_exposed")
    past = trusted(CROSS/str(seed),"windows.csv.gz")
    older = pd.read_csv(CROSS/str(seed)/"windows.csv.gz").query('arm in @CORNERS')
    b = pd.concat([older,*baselines],ignore_index=True).assign(training="thermal_only")
    whole = pd.concat((a,b),ignore_index=True)
    whole.to_csv(out/"windows.csv.gz",index=False,compression=GZIP)
    save(out,definition=digest(definition),fit=digest(root/"receipt.json"),source=receipt,
         older=past["products"]["windows.csv.gz"],updates=len(draws),new_native_denoises=0,new_confirmation_opened=0)
    print(seed,HN,len(draws),flush=True)
    return whole


def report(table):
    dims = ["domain","panel","checkpoint","seed","training"]
    data = pd.concat((table.assign(seed=table.seed.astype(str)),table.assign(seed="mean_seed")),ignore_index=True)
    files = data.groupby([*dims,"file","arm"])[list(METRICS)].mean().reset_index()
    files.to_csv(OUT/"files.csv.gz",index=False,compression=GZIP)
    rng = np.random.default_rng(768541)
    out = []
    for keys,z in files.groupby(dims):
        choices = {k:f.set_index("file")[list(METRICS)] for k,f in z.groupby("arm")}
        for a,b in CONTRASTS:
            assert choices[a].index.equals(choices[b].index)
            for metric in METRICS:
                if (v:=pairs(choices[a],choices[b],metric,rng)):
                    out.append(dict(zip(dims,keys),arm=a,reference=b,metric=metric,**v))
    result = pd.DataFrame(out)
    result.to_csv(OUT/"paired.csv",index=False)
    names = ["domain","panel","checkpoint","file"]
    q = files[files.seed.eq("mean_seed")].set_index([*names,"training","arm"])[list(METRICS)].unstack(("training","arm"))
    effects = []
    for keys,r in q.groupby(level=names[:3]):
        pick = rng.integers(0,len(r),size=(3500,len(r)))
        for m in METRICS:
            for name,live,other in (("ridge","ridge_native_query",HIST_QUERY),("strict_history",HN,HISTORY)):
                vec = [r[m,phase,other]-r[m,phase,live] for phase in ("shear_exposed","thermal_only")]
                scale = r[m,"thermal_only","strict_history"].to_numpy()
                delta = (vec[0]-vec[1]).to_numpy()
                boot = 100*delta[pick].mean(1)/scale[pick].mean(1)
                lo,hi = np.quantile(boot,[.025,.975])
                effects.append(dict(zip(names[:3],keys),metric=m,anchor=name,relative_change_pp=100*delta.mean()/scale.mean(),
                                    group_lo=lo,group_hi=hi,files=len(r)))
    pd.DataFrame(effects).to_csv(OUT/"query_interaction.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=list(SEEDS))
    args = p.parse_args()
    setup()
    OUT.mkdir(exist_ok=True)
    data = banks()
    report(pd.concat([fit(seed,data) for seed in args.seeds],ignore_index=True))
    save(OUT,fit={s:digest(OUT/str(s)/"receipt.json") for s in args.seeds},seeds=args.seeds,
         updates=len(args.seeds)*STAGES[-1],new_native_denoises=0,new_confirmation_opened=0)
