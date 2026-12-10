"""Reapply the published SimpleRes refit to cached native cylinder predictions."""

import pandas as pd
import torch

from acquire_poitiers import sha_file
from fit_horizon_state import add_rows,save_receipt
from fit_measured_scope import with_columns
from fit_signed_state import inputs
from issue_numeric_seed import ROOT
from probe_repeatability import PANEL_NAMES,load_panels
from revision_refs import compare_simple,OUT as MODEL
from ridge_data import FOLDS,fold_arrays
from score_components import checked
from score_external import GZIP

OUT=ROOT/"simple_numeric"
PREVIOUS=ROOT.parent/"observed_error_repeatability/probe"


@torch.inference_mode()
def run():
    panels,_,evidence=load_panels()
    rows=[]
    for name,source in zip(PANEL_NAMES,panels):
        x=source["x"].cuda().contiguous()
        b=source["b"].cuda()
        base=dict(x=x,native=b,simple_refit=b)
        compare_simple(base)
        for f,held in enumerate(FOLDS):
            _,ix=fold_arrays(source["rows"].to_dict("records"),held)
            assert ix
            actual=inputs(source,ix)
            add_rows(rows,actual,[("simple_refit",0,base["simple_refit"][ix]),("native",0,b[ix])],name,42,f)
    raw=with_columns(pd.DataFrame(rows))
    keys=["scope","file","boundary","rate","lead","arm"]
    assert not raw.duplicated(keys).any()
    targets=checked(PREVIOUS,"physical_leads.csv.gz").query("arm=='simple_refit' and checkpoint==0")
    matched=targets.merge(raw,on=keys,validate="one_to_one")
    assert len(matched)==len(targets)
    parity=(matched.mse_x-matched.mse_y).abs().max()
    assert parity<1e-8
    OUT.mkdir(exist_ok=True)
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),archive=evidence,model_cache=sha_file(MODEL/"cache.json"),
                 exact_previous_scope_rows=len(matched),max_previous_parity_mse=float(parity),
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
