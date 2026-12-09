"""Freeze measured resolution heads and score previously opened numerical benchmarks."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from boundary_data import HALF
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from issue_boundary import SCHEMES, prepare, read
from innovation_assay import long_rows, measures
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
from train_fresh_state import CACHE


HERE=Path(__file__).resolve().parent
ROOT=HERE/"numerical_transfer"
OUT=ROOT/"scores"
SEEDS=(42,7,109)
ARMS=("same_coarse","detail_signed","detail_no_signed","detail_permuted")


def experiment(seed):
    return HERE/"resolution_fit" if seed==42 else HERE/"resolution_repeat"/str(seed)


def freeze():
    result={}
    for s in SEEDS:
        outer=experiment(s)
        trusted(outer,"physical_leads.csv.gz")
        for j in (0,1,2):
            where=outer/str(j)
            for k in ARMS:
                folder=where/k
                trusted(folder,"step384.pt")
                result[f"{s}/{j}/{k}"]=filestamp(folder/"step384.pt")
    settings=dict(code=filestamp(__file__),protocol=filestamp(HERE/"TRANSFER_PROTOCOL.md"),
                  source_only_weights=result,checkpoint=384,seed_order=SEEDS,published_numeric_anchor="mixed_42")
    OUT.mkdir(parents=True,exist_ok=True)
    lock=OUT/"candidate_freeze.json"
    if lock.exists():
        assert json.loads(lock.read_text())=={**settings,"seed_order":list(SEEDS)}
    else:
        lock.write_text(json.dumps(settings,indent=2,sort_keys=True)+"\n")
    return filestamp(lock)


def views(packet,j):
    legal={name:packet[k] for name,k in (("observed","x"),("native","b"),("history","h"),("hidden","hidden"))}
    meta=pd.DataFrame(packet["rows"])
    rate=meta.rate.to_numpy()
    if "source_equivalent_dt_s" in meta:
        recorded=meta.source_equivalent_dt_s.to_numpy()
        exists=recorded>0
        np.testing.assert_allclose(recorded[exists],rate[exists]*.02,atol=1e-7)
    legal["rate"]=torch.as_tensor(rate)
    aux=HALF/str(j)/"auxiliary"/"outer"
    nn=SCHEMES["resolution"][2]
    prepared=prepare(legal,aux)
    d0=nn(prepared)
    fields,_,support=prepared
    d1=nn(({**fields,"hidden":packet["direct"]},None,support))
    return d0,d1,meta


def scored(y,prepared,ref,meta,scope,j,seed):
    base=prepared["mixed_hidden"]
    valid=torch.ones_like(y[:,:1])
    batch=[]
    for name,p in prepared.items():
        a=ref if name=="direct_detail_signed" else base
        metrics=measures(y,p,valid,a,p-a)
        tab=long_rows(meta,seed,scope,name,metrics).assign(fold=j)
        batch.append(tab)
    return pd.concat(batch,ignore_index=True)


def run():
    setup()
    torch.set_num_threads(4)
    lock=freeze()
    proof=trusted(ROOT,"registration.csv")
    packet=CACHE/proof["packet_file"]
    assert filestamp(packet)==proof["packet_sha256"]
    eligible=torch.load(packet,map_location="cpu",weights_only=True)
    no_truth={name:val for name,val in eligible.items()}
    assembled={}
    for label,p in no_truth.items():
        j,scope=label.split("/")
        j=int(j)
        a,b,meta=views(p,j)
        fields={**p["refs"],"mixed_hidden":p["hidden"],"frozen_strong_direct":p["direct"],"fixed_anchor":p["fixed"]}
        for seed in SEEDS:
            path=experiment(seed)/str(j)
            predictions={k:read(path/k/"step384.pt",a,"resolution",k) for k in ARMS}
            predictions["direct_detail_signed"]=read(path/"detail_signed"/"step384.pt",b,"resolution","detail_signed")
            assembled[f"{label}/{seed}"]={**fields,**predictions}
        print("Issued frozen numerical detail",j,scope,len(p["x"]),flush=True)
    file=CACHE/"boundary-fixed-numerical-detail-predictions.pt"
    torch.save(assembled,file)
    label_file=CACHE/proof["targets_file"]
    assert filestamp(label_file)==proof["targets_sha256"]
    truth=torch.load(label_file,map_location="cpu",weights_only=True)
    parts=[]
    for tag,p in assembled.items():
        j,scope,seed=tag.split("/")
        sources=eligible[f"{j}/{scope}"]
        parts.append(scored(truth[f"{j}/{scope}"],p,sources["direct"],pd.DataFrame(sources["rows"]),scope,int(j),int(seed)))
    measures_all=pd.concat(parts,ignore_index=True)
    measures_all.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    risk=measures_all.assign(first=measures_all.mse.where(measures_all.lead.eq(1)),
                             early5=measures_all.mse.where(measures_all.lead.le(5)),
                             late5=measures_all.mse.where(measures_all.lead.ge(16)))
    names=["mse","first","early5","late5","dynamic","mean_field","lag1","lag4"]
    comparisons=[]
    for scope,subset in risk.groupby("scope"):
        for seed,p in ((0,subset),*subset.groupby("seed")):
            base=files(p,["arm"],names)
            for field in names:
                matrix=base[field].unstack("arm")
                for arm in [*ARMS,"direct_detail_signed","mixed_hidden"]:
                    for benchmark in ["mixed_hidden","frozen_strong_direct","fixed_anchor","native","detail_no_signed","same_coarse","detail_permuted"]:
                        if benchmark!=arm:
                            comparisons.append(dict(scope=scope,seed=seed,metric=field,arm=arm,reference=benchmark,
                                                    **boot(matrix[[arm,benchmark]],gain)))
    out=pd.DataFrame(comparisons)
    out.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),freeze=lock,source=filestamp(ROOT/"receipt.json"),
         written_before_truth=file.name,issued=filestamp(file),new_native_denoises=0,new_confirmation_opened=0)
    print(out.query('seed==0 and metric=="mse" and arm in ["detail_signed","direct_detail_signed"] and reference in ["mixed_hidden","frozen_strong_direct"]')
          [["scope","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    run()
