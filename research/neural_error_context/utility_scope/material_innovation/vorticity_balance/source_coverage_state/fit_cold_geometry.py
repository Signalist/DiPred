"""Remove whole numerical geometries while preserving every legal matched-cadence slot."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from coverage_data import Banks,Orders,PLAN
import fit_balanced_replication as balance
import fit_coverage as core
from fit_isolated_first import IsolatedState,SPEC as ISOLATED_SPEC,prior_inputs
from prepare_coverage import ROOT
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"cold_geometry_fit"
SPEC=ROOT/"cold_geometry_definition.json"
CLOCKS=(.02,.04)
GEOMETRIES=("numerical_controlled_cylinder","numerical_cylinder","numerical_foil")
LOSSES=("plain","balanced")


def replace(order,draw,rows,held,seed):
    rng=np.random.default_rng(seed)
    domains=rows.domain.to_numpy()
    result=[]
    for b in order:
        assert len(b)==8
        q=list(b)
        places=(4,6)
        for i in places:
            if domains[b[i]]!=held:
                continue
            other=domains[b[10-i]]
            eligible=[g for g in GEOMETRIES if g not in (other,held)]
            donor=eligible[rng.integers(len(eligible))]
            source=draw.map[donor]
            file=draw.files[donor][rng.integers(len(source))]
            q[i:i+2]=source[file][rng.integers(len(source[file]))].tolist()
        assert all(domains[j]!=held for j in q)
        assert all(j==k for j,k in zip(q,b) if domains[k]!=held)
        for i in places:
            assert domains[q[i]]==domains[q[i+1]] and tuple(rows.loc[q[i:i+2],"rate"])==(1,2)
        assert domains[q[4]]!=domains[q[6]]
        result.append(q)
    return result


def counts(path,table,order):
    ids=[v for s in order for v in s]
    q=table.loc[ids]
    values=[]
    exposure=Counter(k for batch in order for k in set(table.domain.to_numpy()[batch]))
    for domain,d in q.groupby("domain"):
        values.append(dict(domain=domain,updates_with_window=exposure[domain],
                           draws=len(d),files=d.file.nunique(),distinct_windows=len(set(d.index)),
                           cadence1=int(d.rate.eq(1).sum()),cadence2=int(d.rate.eq(2).sum())))
    pd.DataFrame(values).to_csv(path,index=False)
    return dict(Counter(q.domain))


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    spec=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"COLD_GEOMETRY.md"),source=sha_file(ROOT/"coverage_source.json"),
              plan=sha_file(PLAN),sealed_wide=sha_file(balance.OUT/"receipt.json"),training=sha_file(balance.__file__),
              seeds=list(balance.SEEDS),held_geometries=list(GEOMETRIES),clocks=list(CLOCKS))
    if SPEC.exists():
        assert read_json(SPEC)==spec
    else:
        write(SPEC,spec)
    b=Banks()
    bank=prior_inputs(b,ISOLATED_SPEC)
    train,y,refs=b.panels["train"]
    held,z,used=b.panels["held"]
    for t in (train,held):
        for g in GEOMETRIES:
            a=t[t.domain.eq(g)]
            assert np.allclose(a.dt,a.rate*CLOCKS[0],atol=1e-6)
            assert a.groupby(["file","boundary"]).rate.nunique().eq(2).all()
    points=held.to_dict("records")
    for point in points:
        point["actual_dt_s"]=point.get("dt",float("nan"))
        point["source_equivalent_dt_s"]=point["actual_dt_s"]
        point["case"]=str(point["group"])
        for name in ("dt","boundary"):
            if pd.isna(point.get(name)):
                point.pop(name,None)
    meta=SimpleNamespace(rows=points,target=z["y"],mask=torch.ones_like(z["y"][:,0],dtype=torch.bool))
    balance.SPEC=SPEC
    core.DEFINITION=SPEC
    core.RotatingState=IsolatedState
    geometry_loss=balance.weights((train,y,refs),"prior_final")
    lead_rows=[]
    actions=[]
    models={}
    updates=0
    for s in balance.SEEDS:
        sampler=Orders(train,b,"broad",s)
        broad=[sampler.draw() for _ in range(core.STEPS[-1])]
        used_order=balance.OUT/f"{s}/prior_history_query/order.json"
        assert read_json(used_order)==broad
        sampler.files={k:sorted(v) for k,v in sampler.map.items()}
        folder=OUT/str(s)
        folder.mkdir(exist_ok=True)
        base_counts=counts(folder/"wide_exposure.csv",train,broad)
        for geo in GEOMETRIES:
            filtered=replace(broad,sampler,train,geo,s)
            fold=folder/geo
            fold.mkdir(exist_ok=True)
            n=counts(fold/"exposure.csv",train,filtered)
            assert geo not in n and n.get("source")==base_counts["source"]
            assert n.get("numerical_fsi")==base_counts["numerical_fsi"]
            assert sum(n.values())==sum(base_counts.values())
            scale=geometry_loss.drop(index=geo)
            selection=torch.as_tensor(train.domain.map(scale.pow(-.5)).to_numpy(),dtype=torch.float32)
            norm=selection[torch.as_tensor(filtered)].mean()
            assert norm.isfinite() and norm>0
            for label in LOSSES:
                path=fold/label
                path.mkdir(exist_ok=True)
                w=None if label=="plain" else selection/norm
                table=pd.DataFrame(dict(frozen_train_mse=scale,weight=1. if w is None else scale.pow(-.5)/float(norm)))
                if not (path/"weights.csv").exists():
                    table.to_csv(path/"weights.csv")
                updates+=balance.fit(bank["train"],y["y"],filtered,w,path,s)
                models[str(path.relative_to(OUT))]=sha_file(path/"receipt.json")
                for step in core.STEPS:
                    v,r=core.score_fit("held","parallel",path,z["y"],bank["held"],points,step,s)
                    name=f"without_{geo[len('numerical_'):]}/{label}"
                    lead_rows.extend(dict(q,excluded_geometry=geo,objective=label) for q in core.records(meta,v,"cold",name,step,s))
                    actions.extend(dict(q,excluded_geometry=geo,objective=label,arm=name) for q in r)
                print(s,geo,label,"scored",flush=True)
    q=pd.DataFrame(lead_rows)
    idx=["domain","file","origin","rate","member","seed","checkpoint","arm"]
    assert not q.duplicated([*idx,"lead"]).any() and q.groupby(idx).lead.nunique().eq(20).all()
    q=q.assign(first=q.mse.where(q.lead.eq(1)),early5=q.mse.where(q.lead.le(5)),late5=q.mse.where(q.lead.ge(16)))
    q.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(actions).to_csv(OUT/"utility.csv.gz",index=False,compression=GZIP)
    write(OUT/"receipt.json",dict(definition=sha_file(SPEC),fits=models,rows=len(q),registered_updates=len(models)*core.STEPS[-1],
          executed_updates_this_invocation=updates,new_native_denoises=0,
          products={str(p.relative_to(OUT)):sha_file(p) for p in (*OUT.glob("*.csv.gz"),*OUT.rglob("*exposure.csv"))}))


if __name__=="__main__":
    main()
