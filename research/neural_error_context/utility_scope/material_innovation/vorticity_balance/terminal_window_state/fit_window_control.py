"""Refit the terminal readout with same-original, other-window hidden directions."""

from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from data_band import MatchedWindows
from fit_band_state import STEPS
from fit_hidden import load,prediction,read_fields,signed_rows,train
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive,RECORD
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from terminal_inputs import SWAPS,order,packets,substitute,terminal
from audit_window import scale

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/"native_hidden_crosslead"
SEED=42
CONTROL="trained_other_window"
ALIGNED="terminal_aligned_ref"


def items(p,archive,inds,moments,f):
    values=read_fields(p,archive,inds)
    query,end=packets(values,moments)
    z=terminal(end)
    roster=p.data["rows"] if inds is None else p.data["rows"].iloc[inds]
    donor=order(roster,SWAPS[0],SEED+f)
    assert not (donor<0).any()
    replacement,_=substitute(z,donor)
    return {ALIGNED:(query,z),CONTROL:(query,replacement)}


def run():
    torch.backends.cuda.matmul.allow_tf32=False
    data=MatchedWindows()
    archive=HiddenArchive()
    out=ROOT/"window_controls"
    out.mkdir(exist_ok=True)
    note=out/"definition.json"
    params=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),
                captured=sha_file(RECORD/"receipt.json"),source=data.provenance,seed=SEED,
                matched_anchor="frozen strong direct plus the pre-issued legal first frame",
                order="exact registered sequence from original terminal fit",steps=list(STEPS))
    if not note.exists():
        write(note,params)
    assert read_json(note)==params
    raw,signed,roots=[],[],{}
    for f,_ in enumerate(FOLDS):
        a,b,panels,matching,*_=data.fold(f)
        m=len(a.data["rows"])
        roster=matched_ids(matching,m)
        inds=roster["measured"],[i-m for i in roster["numerical"]]
        for role,dir_name in (("measured","measured_stage_controls"),("mixed","stage_controls")):
            parent=PREVIOUS/dir_name
            p=parent/f"{f}/terminal_hidden"
            bound=read_json(parent/"receipt.json")
            assert sha_file(p/"receipt.json")==bound["fits"][f"{f}/terminal_hidden"]
            order_rows=read_json(p/"order.json")
            moments=scale(f"{role}_{SEED}",f)
            inputs=[items(x,archive,ix,moments,f) for x,ix in zip((a,b),inds)]
            y=torch.cat((a.data["y"][inds[0]],b.data["y"][inds[1]]))
            base=torch.cat((a.base()[inds[0]],b.base()[inds[1]]))
            train_fields=tuple(torch.cat(v) for v in zip(*(x[CONTROL] for x in inputs)))
            checks=[(x,items(x,archive,None,moments,f)) for x in panels]
            root=out/f"{role}/{f}"
            root.mkdir(exist_ok=True,parents=True)
            train(root,CONTROL,train_fields,base,y,order_rows,SEED,sha_file(note),checks,False)
            roots[f"{role}/{f}"]=sha_file(root/"receipt.json")
            for step in STEPS:
                baseline=load(p,step)
                paired=load(root,step)
                for t,dct in checks:
                    ref=t.base().cpu()
                    for label,model,query in ((ALIGNED,baseline,ALIGNED),(CONTROL,paired,CONTROL),
                                               ("control_on_current",paired,ALIGNED)):
                        d,_,_=prediction(model,dct[query],label)
                        assert not d[:,:,0].any()
                        before=len(raw)
                        records(raw,t,f,label,step,SEED,ref+d)
                        for row in raw[before:]:
                            row["training_media"]=role
                        signed_rows(signed,t,label,role,f,SEED,step,ref+d,d)
            print("matched within-original refit",role,f,flush=True)
    v=with_columns(pd.DataFrame(raw))
    key=["scope","file","rate","boundary","arm","checkpoint","seed","training_media"]
    assert not v.duplicated(key+["lead"]).any() and v.groupby(key).lead.nunique().eq(20).all()
    v.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(signed).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(note),models=roots,updates=len(roots)*960,
                 terminal_aligned_weights_reused=True,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
