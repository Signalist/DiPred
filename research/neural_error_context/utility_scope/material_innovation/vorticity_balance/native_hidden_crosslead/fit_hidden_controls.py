"""Matched terminal and denoising-stage order controls within each observed window."""

from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from crosslead_hidden import direction_matched, model_inputs
from data_band import MatchedWindows
from fit_band_state import STEPS
from fit_hidden import load, prediction, read_fields, signed_rows, train
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive, RECORD
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP

ROOT=Path(__file__).resolve().parent
SEED=42
VARIANTS=("terminal_hidden","stage_direction_mismatch")


def variants(fields, scales, seed):
    query,packet=model_inputs(fields,scales)["hidden_aligned"]
    final=packet[:,:,-1:]
    difference=packet[:,:,:3]-final
    generator=torch.Generator().manual_seed(seed)
    rotation=torch.randint(1,3,(len(packet),),generator=generator).to(packet.device)
    index=(torch.arange(3,device=packet.device)[None,:]+rotation[:,None]).remainder(3)
    shifted=difference.gather(2,index[:,None,:,None,None].expand_as(difference))
    replacement=direction_matched(shifted,difference)
    torch.testing.assert_close(replacement.norm(dim=1),difference.norm(dim=1),rtol=2e-6,atol=2e-7)
    error=float((replacement-difference).square().mean().sqrt())
    changed=torch.cat((final+replacement,final),dim=2)
    assert torch.equal(changed[:,:,-1:],final)
    return dict(terminal_hidden=(query,final.expand_as(packet)),stage_direction_mismatch=(query,changed)),error


def run():
    torch.backends.cuda.matmul.allow_tf32=False
    dataset=MatchedWindows()
    archive=HiddenArchive()
    current=ROOT/"fits/mixed_42"
    out=ROOT/"stage_controls"
    out.mkdir(exist_ok=True)
    previous=read_json(current/"receipt.json")
    settings=dict(code=sha_file(__file__),screen=sha_file(current/"receipt.json"),
                  captured=sha_file(RECORD/"receipt.json"),protocol=sha_file(ROOT/"STAGE_CONTROL_PROTOCOL.md"),
                  seed=SEED,variants=list(VARIANTS),clean_query_retained=True)
    path=out/"definition.json"
    if not path.exists():
        write(path,settings)
    assert read_json(path)==settings
    forecasts,utility,diagnostics,fits=[],[],[],{}
    for f,_ in enumerate(FOLDS):
        a,b,panels,pairs,*_=dataset.fold(f)
        m=len(a.data["rows"])
        use=matched_ids(pairs,m)
        indices=(use["measured"],[i-m for i in use["numerical"]])
        scale_path=current/f"{f}/scales.pt"
        assert sha_file(scale_path)==previous["scales"][str(f)]
        scales=tuple(tuple(v.cuda() for v in block)
                     for block in torch.load(scale_path,map_location="cpu",weights_only=True))
        order=read_json(current/f"{f}/hidden_aligned/order.json")
        assert len(order)==960 and max(i for row in order for i in row)<len(use["mixed"])
        source=[variants(read_fields(p,archive,index),scales,SEED+f*29+j)[0]
                for j,(p,index) in enumerate(zip((a,b),indices))]
        base=torch.cat((a.base()[indices[0]],b.base()[indices[1]]))
        truth=torch.cat((a.data["y"][indices[0]],b.data["y"][indices[1]]))
        held=[]
        for j,p in enumerate(panels):
            values,change=variants(read_fields(p,archive),scales,SEED+f*29+j+2)
            held.append((p,values))
            diagnostics.append(dict(fold=f,scope=p.scope,changed_stage_direction_rms=change))
        for arm in VARIANTS:
            key=f"{f}/{arm}"
            leaf=out/key
            leaf.mkdir(exist_ok=True,parents=True)
            fit=tuple(torch.cat((u,v)) for u,v in zip(source[0][arm],source[1][arm]))
            train(leaf,arm,fit,base,truth,order,SEED,sha_file(path),held,False)
            fits[key]=sha_file(leaf/"receipt.json")
            for step in STEPS:
                net=load(leaf,step)
                for p,values in held:
                    d,_,_=prediction(net,values[arm],arm)
                    anchor=p.base().cpu()
                    assert not d[:,:,0].any()
                    records(forecasts,p,f,arm,step,SEED,anchor+d)
                    signed_rows(utility,p,arm,"full_delta",f,SEED,step,anchor+d,d)
            print("same-window stage control",f,arm,flush=True)
    data=with_columns(pd.DataFrame(forecasts))
    cols=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not data.duplicated(cols+["lead"]).any() and data.groupby(cols).lead.nunique().eq(20).all()
    data.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(diagnostics).to_csv(out/"direction_parity.csv",index=False)
    save_receipt(out,"receipt.json",definition=sha_file(path),fits=fits,updates=len(fits)*STEPS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
