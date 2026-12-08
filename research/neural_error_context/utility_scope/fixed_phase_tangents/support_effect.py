"""Measure same-weight sensitivity to the observed shift evidence at each forecast lead."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from calibration_data import held_archive, held_fold
from differential_data import Support
from fit_dynamic import setup
from fit_mixed_piv import base_meta
from fit_phase import GZIP, save, trusted
from piv_bridge import SPLITS, common, loaded_bridge
from refinement_net import build
from ridge_field_refinement import forecast
from stage_refinement_fields import filestamp, trusted_bank
from phase_basis import rms
from run_phase import SEEDS, locked
from train_phase_state import OUT, packet, predict


@torch.inference_mode()
def compare(seed,fold,name,rows,pack,model):
    k="signed_state"
    loc=OUT/str(seed)/str(fold)/k
    trusted(loc,f"step{model}.pt")
    w=torch.load(loc/f"step{model}.pt",map_location="cpu",weights_only=True)
    z=predict(k,pack,w)
    empty=predict("empty_state",pack,w)
    displaced=predict("shifted_state",pack,w)
    base=pack["base"].cpu()
    stat=dict(correction_rms=rms(z-base),empty_change_rms=rms(z-empty),
              misplaced_change_rms=rms(z-displaced))
    m=rows.loc[rows.index.repeat(20)].reset_index(drop=True)
    return m.assign(seed=seed,fold=fold,scope=name,lead=np.tile(np.arange(1,21),len(rows)),checkpoint=model,
                    **{k:v.reshape(-1).numpy() for k,v in stat.items()})


@torch.inference_mode()
def run():
    setup()
    torch.set_num_threads(4)
    cache=held_archive()
    helper=Support()
    bank,rec=trusted_bank("poitiers_inputs")
    prior,note=trusted_bank("poitiers_predictions")
    assert bank["rows"]==prior["rows"] and not note["read_future"]
    ratio=rec["scale"]
    rate=np.full(len(bank["rows"]),2)
    raw=common(pd.DataFrame(dict(rate=rate)),bank["raw"])
    parts=[]
    loc=OUT/"support_effect"
    loc.mkdir(exist_ok=True)
    for seed in SEEDS:
        for j in range(4):
            w,fact,scalar,_=locked(seed,j)
            scope,rows,p,_,r=held_fold(j,seed,cache)
            meta,*_=loaded_bridge(j)
            ids=np.flatnonzero(meta.panel.eq(scope)&meta.group.isin(SPLITS[j]))
            assert base_meta(meta.iloc[ids]).input_sha256.tolist()==rows.input_sha256.tolist()
            v=packet(p,cache[2]["x"][ids].cuda(),r["native"].cuda(),forecast(p,w)-p.mean,fact,scalar,helper)
            cols=["file","group","rate","origin","input_sha256"]
            parts.append(compare(seed,j,scope,rows[cols],v,180))
            if j==3:
                k=str(seed)
                q=build(raw["x"],raw["signed"],rate,raw["native"],bank["specialist"][k]*ratio,bank["additive"][k]*ratio)
                d=prior["fields"][f"{seed}/matched_ridge"].cuda()*ratio-q.mean
                v=packet(q,raw["x"].cuda(),raw["native"].cuda(),d,fact,scalar,helper,units=ratio)
                m=pd.DataFrame(bank["rows"])[["file","group","origin"]].assign(rate=2)
                parts.append(compare(seed,j,"poitiers",m,v,180))
    data=pd.concat(parts,ignore_index=True)
    data.to_csv(loc/"effects.csv.gz",index=False,compression=GZIP)
    values=("correction_rms","empty_change_rms","misplaced_change_rms")
    x=data.groupby(["scope","file","seed","lead"])[list(values)].mean()
    result=x.groupby(["scope","file","lead"]).mean().groupby(["scope","lead"]).mean().reset_index()
    result["empty_vs_action_pct"]=100*result.empty_change_rms/result.correction_rms.clip(lower=1e-14)
    result["misplaced_vs_action_pct"]=100*result.misplaced_change_rms/result.correction_rms.clip(lower=1e-14)
    result.to_csv(loc/"lead_effects.csv",index=False)
    save(loc,code=filestamp(Path(__file__)),reads_old_future=False,destination="same_weights_support_intervention",
         new_native_denoises=0,new_confirmation_opened=0)
    print(result.query("lead in [1,5,10,15,20]").round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
