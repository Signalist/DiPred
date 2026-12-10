"""Use same-clock predecessor diagnostics while keeping truth out of model state."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from coverage_data import Banks
from fit_balanced_loss import OUT as WIDE
from fit_cold_geometry import GEOMETRIES,OUT as COLD
from fit_coverage import BASE,STEPS
from fit_isolated_first import IsolatedState,SPEC as ISOLATED_SPEC,prior_inputs
from prepare_coverage import ROOT
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"cold_state_diagnostic"
DIRECTIONS=("current_action","previous_legal_action","previous_native_disagreement","true_previous_residual")
MEASURES=("mse","dynamic")


def endpoint(root,key):
    fit=root/key/"receipt.json"
    assert read_json(root/"receipt.json")["fits"][key]==sha_file(fit)
    path=fit.parent/f"step{STEPS[-1]}.pt"
    assert read_json(fit)["products"][path.name]==sha_file(path)
    m=IsolatedState().cuda().eval().requires_grad_(False)
    m.load_state_dict(torch.load(path,map_location="cuda",weights_only=True))
    return m,sha_file(path)


def at(tensor,steps):
    return tensor.index_select(2,steps)


@torch.inference_mode()
def produce(m,bank,src,ids,fold,scope):
    table,values,ref=src
    results=[]
    for rate in (1,2):
        group=[i for i in ids if table.loc[i,"rate"]==rate]
        later=torch.arange(3,20,2,device="cuda") if rate==1 else torch.arange(1,10,device="cuda")
        earlier=later-(2 if rate==1 else 1)
        for i in range(0,len(group),8):
            samples=group[i:i+8]
            features=tuple(v[samples].cuda() for v in bank["query"][BASE])
            d=m(*features,"parallel")[0]
            p=ref["prior_final"][samples].cuda()
            e=values["y"][samples].cuda()-p
            disagreement=ref["native"][samples].cuda()-p
            for metric in MEASURES:
                field=(d,disagreement,e)
                if metric=="dynamic":
                    field=tuple(f-f.mean(2,keepdim=True) for f in field)
                action,gap,res=field
                target=at(res,later)
                acts=(at(action,later),at(action,earlier),at(gap,earlier),at(res,earlier))
                for direction,action in zip(DIRECTIONS,acts):
                    dim=(1,2,3,4)
                    data=torch.stack((target.square().mean(dim),(target*action).mean(dim),action.square().mean(dim)),1).cpu().tolist()
                    for row,(base,dot,energy) in zip(table.loc[samples].to_dict("records"),data):
                        results.append(dict(fold=fold,split=scope,domain=row["domain"],file=row["file"],rate=rate,member=row["member"],
                                            origin=row["origin"],boundary=row["boundary"],metric=metric,direction=direction,
                                            baseline=base,dot=dot,energy=energy))
    return results


def score(records):
    raw=pd.DataFrame(records)
    assert not raw.duplicated(["fold","split","domain","file","rate","member","origin","metric","direction"]).any()
    common=raw.query("split=='held'").groupby(["fold","domain","file","boundary","direction","metric"]).rate.nunique()
    assert common.eq(2).all()
    fields=["baseline","dot","energy"]
    fitted=raw.query("split=='train'").groupby(["fold","domain","rate","direction","metric","file"])[fields].mean()
    fitted=fitted.groupby(level=[0,1,2,3,4]).mean().groupby(level=[0,2,3,4]).mean()
    fitted["source_scale"]=(fitted["dot"]/fitted.energy).clip(0,1)
    fitted.to_csv(OUT/"source_scale.csv")
    q=raw.merge(fitted.source_scale,on=["fold","rate","direction","metric"],validate="many_to_one")
    q["oracle_scale"]=(q["dot"]/q.energy.clip(lower=1e-20)).clip(0,1)
    for mode in ("source","oracle"):
        coef=q[f"{mode}_scale"]
        q[f"{mode}_utility"]=2*coef*q["dot"]-coef.pow(2)*q.energy
    values=[*fields,"source_utility","oracle_utility"]
    keys=["fold","split","domain","rate","direction","metric"]
    file=q.groupby([*keys,"file"])[values].mean()
    score=file.groupby(level=keys).mean()
    score=score.assign(source_pct=100*score.source_utility/score.baseline,
                       oracle_pct=100*score.oracle_utility/score.baseline,
                       twice_alignment_pct=200*score["dot"]/score.baseline,energy_pct=100*score.energy/score.baseline)
    score.to_csv(OUT/"summary.csv")
    q.to_csv(OUT/"windows.csv.gz",index=False,compression=GZIP)
    return score.reset_index()


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    data=Banks()
    bank=prior_inputs(data,ISOLATED_SPEC)
    fit={}
    rows=[]
    for g in GEOMETRIES:
        m,fit[g]=endpoint(COLD,f"42/{g}/balanced")
        for split,pack in data.panels.items():
            t=pack[0]
            indices=t.index[t.domain.isin(GEOMETRIES)&t.domain.ne(g) if split=="train" else t.domain.eq(g)].to_list()
            rows.extend(produce(m,bank[split],pack,indices,g,split))
    m,fit["wide"]=endpoint(WIDE,"prior_final")
    for split,pack in data.panels.items():
        ids=pack[0].index[pack[0].domain.isin(GEOMETRIES)].to_list()
        rows.extend(produce(m,bank[split],pack,ids,"wide",split))
    report=score(rows)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),protocol=sha_file(ROOT/"TRUE_STATE_DIAGNOSTIC.md"),weights=fit,
          cold_fit=sha_file(COLD/"receipt.json"),source=sha_file(ROOT/"coverage_source.json"),rows=len(rows),new_native_denoises=0,
          products={p.name:sha_file(p) for p in OUT.glob("*.csv*")}))
    print(report.query("split=='held' & metric=='dynamic'")[["fold","domain","rate","direction","source_pct","oracle_pct"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
