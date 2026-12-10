"""Score frozen correction weights when queried and added at two reference strengths."""

import json

import pandas as pd
import torch

from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from fresh_state import lawful_features
from innovation_assay import long_rows, measures
from issue_fresh_state import issue
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
from train_fresh_state import CACHE, HERE, NESTED, OUT


SOURCE=HERE/"anchor_stress"
RESULT=SOURCE/"risk"
ARMS=("parallel_raw","parallel_motion","parallel_fresh","recurrent_fresh")


def rows(y,meta,anchor,forecast,reference,arm,query,fold,inner):
    valid=torch.ones_like(y[:,:1])
    m=measures(y,forecast,valid,anchor,forecast-anchor)
    return long_rows(meta,42,"measured_original",arm,m).assign(query=query,reference=reference,fold=fold,inner=inner)


def run():
    setup()
    torch.set_num_threads(4)
    receipt=trusted(SOURCE,"inner_reference_rows.csv")
    f=CACHE/receipt["archive"]
    assert filestamp(f)==receipt["issued"]
    shadow=torch.load(f,map_location="cpu",weights_only=True)
    trial=trusted(OUT,"physical_leads.csv.gz")
    assert trial["nested"]==receipt["source"]
    products=[]
    for j in (0,1,2):
        s=json.loads((NESTED/str(j)/"receipt.json").read_text())
        past=CACHE/s["predictors"]
        known=CACHE/s["label_archive"]
        assert filestamp(past)==s["predictors_sha256"] and filestamp(known)==s["label_sha256"]
        there=trusted(OUT/str(j),"leads.csv.gz")
        aux=CACHE/there["auxiliary_issue"]
        assert filestamp(aux)==there["auxiliary_sha256"]
        group=torch.load(past,map_location="cpu",weights_only=True)["held"]
        support=torch.load(aux,map_location="cpu",weights_only=True)["held"]
        y=torch.load(known,map_location="cpu",weights_only=True)["held"]
        full=group["hidden"]
        meta=pd.DataFrame(group["rows"]).assign(panel="measured_original")
        primary=lawful_features(group,support)
        cached={k:issue(OUT/str(j)/k/"step384.pt",primary,k)-full for k in ARMS}
        for inner in (0,1):
            weak=shadow[f"{j}/{inner}"]
            change=lawful_features({**group,"hidden":weak},support)
            adjusted={k:issue(OUT/str(j)/k/"step384.pt",change,k)-weak for k in ARMS}
            for base,center in (("full",full),("inner",weak)):
                products.append(rows(y,meta,center,center,base,"frozen","none",j,inner))
                for q,d in (("full",cached),("inner",adjusted)):
                    for arm,update in d.items():
                        products.append(rows(y,meta,center,center+update,base,arm,q,j,inner))
    details=pd.concat(products,ignore_index=True)
    RESULT.mkdir(exist_ok=True)
    details.to_csv(RESULT/"physical_leads.csv.gz",index=False,compression=GZIP)
    comparisons=[]
    for base,scored in details.groupby("reference"):
        base_table=files(scored,["arm","query"],["mse","alignment","energy","dynamic","lag1","lag4"])
        for score in ("mse","dynamic","lag1","lag4"):
            matrix=base_table[score].unstack(["arm","query"])
            for arm in ARMS:
                for q in ("full","inner"):
                    a=matrix[[(arm,q),("frozen","none")]].copy()
                    a.columns=["candidate","reference"]
                    rmse=boot(a,gain)
                    comparisons.append(dict(reference=base,arm=arm,query=q,score=score,**rmse))
        energy=base_table[["alignment","energy"]].groupby(level=["arm","query"]).mean()
        energy.to_csv(RESULT/f"{base}_physical_utility.csv")
    paired=pd.DataFrame(comparisons)
    paired.to_csv(RESULT/"paired.csv",index=False)
    save(RESULT,code=filestamp(__file__),references=receipt["issued"],fit=filestamp(OUT/"receipt.json"),
         new_native_denoises=0,new_confirmation_opened=0)
    print(paired.query('score=="mse"')[["reference","query","arm","effect_pct","file_lo","file_hi","reference_mse"]].to_string(index=False))


if __name__=="__main__":
    run()
