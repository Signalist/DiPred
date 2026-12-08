"""Compare source fitting and held loss under the identical fixed reference."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from density_model import predict
from fit_broad_coverage import load_supervision
from fit_horizon_state import save_receipt,verify
from fit_motion_readout import ARMS,OUT,ROOT,STEPS,prepare_motion,restore
from issue_motion_source import OUT as SOURCE,load as source_data
from prepare_broad_context import OUT as CONTEXT,load_context
from ridge_data import FOLDS
from score_components import checked
from score_external import GZIP
from train_prefix import configure

AUDIT = ROOT/"fit_gap"
COLUMNS = ["mse_reference","mse_candidate","twice_alignment","action_energy"]


@torch.inference_mode()
def run():
    fitted = OUT/"42"
    fit = verify(fitted)
    roster = checked(CONTEXT,"source_roster.csv")
    targets = load_supervision()
    source = []
    for fold,excluded in enumerate(FOLDS):
        x,ids = load_context(fold,"cuda")
        directions = source_data(fold,"cuda")
        meta = roster[roster.fold.eq(fold)].reset_index(drop=True)
        assert meta.source_row.to_list()==directions["ids"]==ids and set(meta.group).isdisjoint(excluded)
        data = prepare_motion(x,directions["train"])
        residual = (targets["y"][ids].to(x.anchor)-x.anchor).double()
        for arm in ARMS:
            path = fitted/str(fold)/arm
            assert sha_file(path/"receipt.json")==fit["products_by_fit"][f"{fold}/{arm}"]
            for step in STEPS:
                _,action = predict(restore(path,step),data,arm)
                a = action.double()
                terms = (residual.square(),(residual-a).square(),2*residual*a,a.square())
                values = torch.stack([v.mean((1,2,3,4)) for v in terms],dim=1).cpu().numpy()
                item = meta[["fold","file","boundary","rate","source_row"]].assign(arm=arm,checkpoint=step)
                item[COLUMNS] = values
                source.append(item)
    frame = pd.concat(source,ignore_index=True)
    held = checked(fitted,"action_leads.csv.gz").rename(columns={"reference_mse":"mse_reference",
                                                                  "corrected_mse":"mse_candidate"})
    held["checkpoint"] = STEPS[-1]
    keys = ["checkpoint","arm"]
    by_file = [t.groupby(keys+["file"])[COLUMNS].mean().groupby(level=keys).mean().assign(split=k).reset_index()
               for k,t in (("source",frame),("held",held))]
    scores = pd.concat(by_file,ignore_index=True)
    scores["gain_pct"] = 100*(1-scores.mse_candidate/scores.mse_reference)
    scores["cosine"] = scores.twice_alignment/(2*np.sqrt(scores.mse_reference*scores.action_energy))
    AUDIT.mkdir(exist_ok=True)
    frame.to_csv(AUDIT/"source_windows.csv.gz",index=False,compression=GZIP)
    scores.to_csv(AUDIT/"split_summary.csv",index=False)
    save_receipt(AUDIT,"receipt.json",code=sha_file(Path(__file__)),fit=sha_file(fitted/"receipt.json"),
                 source=sha_file(SOURCE/"receipt.json"),new_native_denoises=0,new_confirmation_opened=0)
    print(scores.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
