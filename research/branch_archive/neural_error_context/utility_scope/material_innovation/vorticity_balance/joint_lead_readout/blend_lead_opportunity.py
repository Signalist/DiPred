"""Oracle separation and source-fitted blend of the two frozen controls."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from boundary_control import ProxyPanel, model as restore_boundary
from decompose_leads import apply_rate, clock, terms
from kinematics_data import digest
from motion_controls import SEEDS
from physical_metrics import rows
from run_innovations import read_json, write
from score_prefix import tensor_hash
from train_lead_transition import HERE as PRIOR, Issued, OUT as LEAD_RUNS, restore as restore_lead
from train_prefix import COMPRESS, configure

HERE=Path(__file__).resolve().parent
OUT=HERE/"opportunity"


@torch.no_grad()
def frozen_points(seed,bundle,panel):
    p=ProxyPanel(panel,seed)
    p.prepare(bundle)
    inc=p.issue(restore_lead(seed,("edge_proxy",))["edge_proxy"],"edge_proxy")
    free=p.issue(restore_boundary(seed,"direct_proxy"),"direct_proxy")
    tensors={"old_free":free,"old_edge":inc,"wide":p.base}
    issued={a:tensor_hash(a,v) for a,v in tensors.items()}
    p.target()
    return p,tensors,issued


def oracle_mix(base,other,y):
    d=other-base
    fields=(1,3,4)
    dot=((y-base)*d).mean(fields,keepdim=True)
    energy=d.square().mean(fields,keepdim=True).clamp_min(1e-15)
    return base+(dot/energy).clamp(0,1)*d


def blend(v,idx,base,other):
    params=pd.Series({(int(r),j+1):w for r,a in v.items() for j,w in enumerate(a)})
    return apply_rate(params,idx,base,other)


@torch.no_grad()
def main(seeds,replay):
    configure()
    OUT.mkdir(exist_ok=True)
    locks,issued,data,diag={},{},[],[]
    for seed in seeds:
        f=Issued(seed)
        train,pins,issued[f"{seed}/train"]=frozen_points(seed,f,"fit")
        fit=clock(terms(train.idx,pins["old_free"],pins["old_edge"],train.truth,"edge_minus_free",seed)).clip(0,1)
        locks[str(seed)]={str(r):fit.loc[r].tolist() for r in (1,2)}
        for panel in ("source_held","registered_replay") if replay else ("source_held",):
            p,z,e=frozen_points(seed,f,panel)
            issued[f"{seed}/{panel}"]=e
            free,edge=z["old_free"],z["old_edge"]
            mix=apply_rate(fit,p.idx,free,edge)
            oracle=oracle_mix(free,edge,p.truth)
            for k,u in dict(z,fit_blend=mix,oracle_blend=oracle).items():
                data.extend(dict(r,seed=seed) for r in rows(p.meta,k,u,p.truth,p.base))
            diag.append(terms(p.idx,free,edge,p.truth,"edge_minus_free",seed).assign(panel=panel))
    raw=OUT/"physical_leads.csv.gz"
    table=pd.DataFrame(data)
    archive=PRIOR/"boundary_results/physical_leads.csv.gz"
    stamp=read_json(PRIOR/"boundary_results/receipt.json")
    assert digest(archive)==stamp["raw"]
    reference=pd.read_csv(archive)
    keys=["panel","seed","rate","file","origin","boundary","lead"]
    for new,old in (("old_free","direct_proxy"),("old_edge","edge_proxy")):
        measured=table.loc[table.arm.eq(new)].set_index(keys).mse.sort_index()
        frozen=reference.loc[reference.arm.eq(old)].set_index(keys).mse.reindex(measured.index)
        assert frozen.notna().all() and (frozen-measured).abs().max()<1e-7
    table.to_csv(raw,index=False,compression=COMPRESS)
    raw_dirs=OUT/"directions.csv.gz"
    pd.concat(diag,ignore_index=True).to_csv(raw_dirs,index=False,compression=COMPRESS)
    folded=table.assign(first=table.mse.where(table.lead.eq(1)),late5=table.mse.where(table.lead.ge(16)))
    f=folded.groupby(["panel","arm","file"])[["mse","first","late5","lag1","lag4"]].mean()
    summary=OUT/"summary.csv"
    result=f.groupby(level=[0,1]).mean().reset_index()
    result.to_csv(summary,index=False)
    write(OUT/"receipt.json",dict(code=digest(Path(__file__)),source_fit_coefficients=locks,
          old_edge={str(s):digest(LEAD_RUNS/str(s)/"freeze.json") for s in seeds},
          old_free={str(s):digest(PRIOR/"boundary_runs"/str(s)/"freeze.json") for s in seeds},
          forecast_only_hashes=issued,products={p.name:digest(p) for p in (raw,raw_dirs,summary)},
          independent_confirmation_opened=0,new_native_denoises=0))
    print(result.round(8).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=list(SEEDS))
    p.add_argument("--replay",action="store_true")
    a=p.parse_args()
    main(a.seeds,a.replay)
