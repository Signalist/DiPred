"""Score the additive model against equally trained support controls."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fit_additive_support import ALIGNED, ARM, HERE, METHODS, OUT as FIT
from fit_phase import GZIP, save
from kinematics_data import digest
from score_blend import KEYS,read
from score_mixed_piv import PIV, group_intervals, scope_folds
from score_split_state import book,comparisons

OUT=HERE/"support_scores"


def run(scope, fits, destination, methods):
    chunks, parents=[],{}
    for j in scope_folds(scope):
        p=fits/str(j)/scope
        raw=read(p,"physical_leads.csv.gz")
        old=read(ALIGNED/"42"/str(j)/scope,"physical_leads.csv.gz")
        ids=["input_sha256","checkpoint","lead"]
        original=old[old.arm.eq(ARM)]
        now=raw[raw.arm.eq(ARM)]
        proof=now.merge(original,on=ids,validate="one_to_one",suffixes=("","_old"))
        assert len(now)==len(proof)==len(original)
        np.testing.assert_allclose(proof.mse,proof.mse_old,rtol=2e-6,atol=2e-9)
        chunks.append(raw)
        parents[str(j)]=digest(p/"receipt.json")
    data=pd.concat(chunks,ignore_index=True)
    f=book(data,(42,))
    empty=pd.DataFrame(columns=KEYS)
    table=comparisons(f,empty,checks={ARM:methods})
    if scope in PIV:
        table=group_intervals(table,f,empty,data)
    out=destination/scope
    out.mkdir(exist_ok=True,parents=True)
    table.to_csv(out/"paired.csv",index=False)
    f.to_csv(out/"files.csv.gz",index=False,compression=GZIP)
    save(out,code=digest(Path(__file__)),scope=scope,seed=42,source=parents,
         matched_control_inputs=list(methods),new_native_denoises=0,new_confirmation_opened=0)
    print(scope,flush=True)
    print(table.query('rate=="pooled" and seed=="mean_seed" and checkpoint==1440 and metric=="mse"')[
        ["domain","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history",action="store_true")
    args=p.parse_args()
    if args.history:
        from fit_additive_history_query import ALT, OUT as HISTORY_FITS
        fits,destination,methods=HISTORY_FITS,HERE/"history_query_scores",(ALT,)
    else:
        fits,destination,methods=FIT,OUT,METHODS
    for name in ("source_released",*PIV):
        run(name,fits,destination,methods)
