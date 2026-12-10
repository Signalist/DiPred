"""Test whether the observed in-medium improvement needs intermediate hidden activations."""

from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from data_band import MatchedWindows
from fit_band_state import STEPS
from fit_hidden import load,prediction,read_fields,train
from fit_hidden_controls import SEED,VARIANTS,variants
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive, RECORD
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP

ROOT=Path(__file__).resolve().parent


def run():
    torch.backends.cuda.matmul.allow_tf32=False
    data=MatchedWindows()
    hidden=HiddenArchive()
    existing=ROOT/"fits/measured_42"
    out=ROOT/"measured_stage_controls"
    out.mkdir(exist_ok=True)
    stamp=out/"definition.json"
    metadata=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"STAGE_CONTROL_PROTOCOL.md"),
                  archive=sha_file(RECORD/"receipt.json"),measured_fit=sha_file(existing/"receipt.json"),
                  arm=list(VARIANTS),seed=SEED,training_media="measured",checkpoint=list(STEPS))
    if not stamp.exists():
        write(stamp,metadata)
    assert read_json(stamp)==metadata
    rows,fits=[],{}
    booked=read_json(existing/"receipt.json")
    for f,_ in enumerate(FOLDS):
        measured,_,panels,matched,*_=data.fold(f)
        ids=matched_ids(matched,len(measured.data["rows"]))["measured"]
        root=existing/str(f)
        scale=root/"scales.pt"
        assert sha_file(scale)==booked["scales"][str(f)]
        norms=tuple(tuple(t.cuda() for t in a) for a in torch.load(scale,map_location="cpu",weights_only=True))
        order=read_json(root/"hidden_aligned/order.json")
        assert len(order)==STEPS[-1] and max(i for row in order for i in row)<len(ids)
        source,_=variants(read_fields(measured,hidden,ids),norms,SEED+f*29)
        target=[(p,variants(read_fields(p,hidden),norms,SEED+f*29+j+2)[0]) for j,p in enumerate(panels)]
        base,truth=measured.base()[ids],measured.data["y"][ids]
        for arm in VARIANTS:
            key=f"{f}/{arm}"
            path=out/key
            path.mkdir(exist_ok=True,parents=True)
            train(path,arm,source[arm],base,truth,order,SEED,sha_file(stamp),target,False)
            fits[key]=sha_file(path/"receipt.json")
            for step in STEPS:
                model=load(path,step)
                for panel,packet in target:
                    d,_,_=prediction(model,packet[arm],arm)
                    assert not d[:,:,0].any()
                    records(rows,panel,f,arm,step,SEED,panel.base().cpu()+d)
            print("in-medium denoise-stage control",f,arm,flush=True)
    v=with_columns(pd.DataFrame(rows))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not v.duplicated(key+["lead"]).any() and v.groupby(key).lead.nunique().eq(20).all()
    v.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(stamp),fits=fits,updates=len(fits)*STEPS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
