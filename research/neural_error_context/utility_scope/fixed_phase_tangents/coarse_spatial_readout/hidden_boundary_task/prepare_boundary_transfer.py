"""Reissue the frozen earlier mixed hidden reference without new backbone calls."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from crosslead_hidden import model_inputs
from data_band import MatchedWindows
from fit_hidden import FOLDS, ROOT, load, prediction, read_fields
from fit_horizon_state import save_receipt
from hidden_cache import HiddenArchive, tensor_keys
from prepare_nested_hidden import CACHE
from regime_data import HISTORY


HERE=Path(__file__).resolve().parent
OUT=HERE/"numerical_transfer"
PANELS=("original_endpoints","original_middle","broader_endpoints","broader_middle")


def run():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    dataset=MatchedWindows()
    captured=HiddenArchive()
    primary=ROOT/"fits"/"mixed_42"
    receipt=json.loads((primary/"receipt.json").read_text())
    earlier=primary/"physical_leads.csv.gz"
    assert sha_file(earlier)==receipt["products"]["physical_leads.csv.gz"]
    past=pd.read_csv(earlier,low_memory=False).query('scope in @PANELS and arm=="hidden_aligned" and checkpoint==960 and seed==42')
    products={}
    labels={}
    check=[]
    folds=[]
    for j,_ in enumerate(FOLDS):
        _,_,panels,*_=dataset.fold(j)
        scales=primary/str(j)/"scales.pt"
        assert sha_file(scales)==receipt["scales"][str(j)]
        values=tuple(tuple(t.cuda() for t in group) for group in torch.load(scales,map_location="cpu",weights_only=True))
        weights=primary/str(j)/"hidden_aligned"
        assert sha_file(weights/"receipt.json")==receipt["fits"][f"{j}/hidden_aligned"]
        net=load(weights,960)
        for p in panels:
            if p.scope not in PANELS:
                continue
            cues=model_inputs(read_fields(p,captured),values)["hidden_aligned"]
            delta,_,_=prediction(net,cues,"hidden_aligned")
            assert not delta[:,:,0].any()
            fields=p.data
            x=fields["x"].cpu()
            variant=f"{j}/{p.scope}"
            refs={k:v.cpu() for k,v in fields["refs"].items()
                  if isinstance(v,torch.Tensor) and v.shape==x.shape and k in ("native","simple_refit","simple","ordinary_ridge")}
            rows=fields["rows"]
            keys=["file","boundary","rate","group"]
            subset=rows[keys].copy()
            subset["origin"]=rows.origin.to_numpy() if "origin" in rows else rows.boundary.to_numpy()
            for col in ("actual_dt_s","source_equivalent_dt_s"):
                if col in rows:
                    subset[col]=pd.to_numeric(rows[col],errors="coerce").fillna(-1).to_numpy(float)
            strong=p.base().cpu()+delta
            direct=p.direct.cpu()
            fixed=p.base().cpu()
            record=dict(x=x,b=refs["native"],h=fields["refs"][HISTORY].cpu(),hidden=strong,
                        direct=direct,fixed=fixed,rows=subset.to_dict("records"),refs=refs,
                        observation_hash=tensor_keys(x))
            products[variant]=record
            labels[variant]=fields["y"].cpu()
            physical=(strong-labels[variant]).square().mean((1,3,4))
            meta=subset.loc[subset.index.repeat(20)].reset_index(drop=True)
            check.append(meta.assign(lead=np.tile(np.arange(1,21),len(x)),scope=p.scope,
                                     mse=physical.numpy().flatten(),fold=j))
            folds.append(dict(fold=j,scope=p.scope,windows=len(x),sources=sha_file(weights/"step960.pt")))
            print("Reissued numerical comparison reference",j,p.scope,len(x),flush=True)
    rows=pd.concat(check,ignore_index=True)
    keys=["file","boundary","rate","lead","fold","scope"]
    a=rows.merge(past,on=keys,validate="one_to_one")
    assert len(a)==len(rows)==len(past)
    np.testing.assert_allclose(a.mse_x,a.mse_y,atol=5e-9,rtol=6e-6)
    pred=CACHE/"boundary-previous-numerical-packets.pt"
    targ=CACHE/"boundary-previous-numerical-targets.pt"
    torch.save(products,pred)
    torch.save(labels,targ)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(folds).to_csv(OUT/"registration.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),protocol=sha_file(HERE/"TRANSFER_PROTOCOL.md"),
                 predecessor=sha_file(primary/"receipt.json"),packet_file=pred.name,packet_sha256=sha_file(pred),
                 targets_file=targ.name,targets_sha256=sha_file(targ),rows=len(rows),
                 maximum_existing_mse_delta=float((a.mse_x-a.mse_y).abs().max()),
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
