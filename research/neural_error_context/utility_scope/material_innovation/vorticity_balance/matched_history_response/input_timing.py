"""Test original versus wrong observed-time perturbations with one archived Native primal."""
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from condition_issue import RECEIPT as NATIVE, load_tangents
from issue_history_response import RECEIPT, ROOT, load_responses
from load_signal import measured_fold
from response_geometry import evaluate, fields, summary
from ridge_data import FOLDS, fold_arrays
from scale_screen import binding
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "timing"


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    blob,y,previous=binding()
    history=load_responses()
    native=load_tangents()
    assert blob["rows"]==history["rows"]==native["rows"] and history["observations"]==native["observations"]
    raw=[]
    for fold,group in enumerate(FOLDS):
        _, ids=fold_arrays(blob["rows"],group)
        batch=measured_fold(blob,y,previous,fold,42,True)
        for j in range(0,len(ids),4):
            idx=list(range(j,min(j+4,len(ids))))
            ix=[ids[k] for k in idx]
            subset=type(batch)([batch.rows[k] for k in idx],batch.observed[idx],batch.native[idx],batch.upstream[idx],
                     batch.strict[idx],batch.anchor[idx],batch.target[idx],batch.mask[idx],{})
            secants={key:history[key][ix].cuda() for key in ("strong_history","upstream_history")}
            for control in ("mistimed","motion"):
                banks=fields(subset,native["fields"]["aligned"][ix].cuda(),secants)
                banks["mistimed_tangent"]=native["fields"][control][ix].cuda()
                scored,_=evaluate(subset,banks)
                raw.extend(dict(r,control=control) for r in scored)
    values=pd.DataFrame(raw)
    assert len(values)==64*20*2*9*2
    assert not values.duplicated(["mode","arm","file","origin","rate","lead","control"]).any()
    values.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    result=[]
    for key,q in values.groupby("control"):
        result.append(summary(q).assign(control=key))
    pairs=pd.concat(result,ignore_index=True)
    pairs.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),history=sha_file(RECEIPT),native=sha_file(NATIVE),
           rows=len(values),new_native_denoises=0,targets_used=True,
           products={p.name:sha_file(p) for p in OUT.glob("*.csv*")}))
    print(pairs.query("rate==0 and segment=='all' and arm=='point_then_tangent' and reference=='point_then_shifted'")
          [["control","mode","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
