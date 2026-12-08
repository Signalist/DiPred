"""Verify the single-issue recentered head and substitute its recurrent input with identical weights."""

from fit_driven import BASE, ROOT, evaluation_inputs
from fit_recentered import RUN, restore

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from driven_state import predict
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import HiddenArchive, tensor_keys
from issue_prospective_band import TIMES
from issue_recentered import RecenteredIssuer
from physical_fields import KEYS, SCOPES
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure
from verify_edges import dynamic_records

OUT = ROOT/"recentered_audit"
ORIGINAL = "driven_recurrent_recentered"
SWAP = "recurrent_weights_parallel_context"
CONTROL = "matched_parallel_recentered"


def online(panel, archived):
    i = np.flatnonzero(panel.data["rows"].rate.eq(1))[0]
    row = panel.data["rows"].iloc[i]
    x = panel.data["x"][i:i+1].contiguous()
    rate = int(row.rate)
    scope = panel.scope
    model = RecenteredIssuer(0,"piv" if scope==SCOPES[0] else "cfd","driven_recurrent",240)
    forecast = model.correct(x,rate,*model.single_issue(x,rate))
    engine = model.engine.spatial.engine
    assert engine.steps == TIMES and engine.reference.denoises == 4
    target = panel.data["y"][i:i+1].cpu()
    mse = (forecast-target).square().mean((1,3,4))[0].numpy()
    expected = archived[(archived.scope.eq(scope))&archived.arm.eq(ORIGINAL)&archived.checkpoint.eq(240)
                        &archived.file.eq(row.file)&archived.boundary.eq(row.boundary)&archived.rate.eq(rate)].sort_values("lead")
    assert expected.lead.tolist()==list(range(1,21))
    np.testing.assert_allclose(mse,expected.mse,rtol=3e-4,atol=1e-7)
    return dict(scope=scope,rate=rate,file=row.file,boundary=row.boundary,
                max_lead_mse_discrepancy=np.abs(mse-expected.mse.to_numpy()).max(),native_denoises=4,
                steps="/".join(map(str,TIMES)),input_sha256=tensor_keys(x)[0])


def run():
    OUT.mkdir(exist_ok=True)
    refs,_ = reference_receipts()
    coverage,basis,experts,short = map(verify,(COVERAGE,BASIS,EXPERTS,AUX))
    bank,archive = MatchedWindows(),HiddenArchive()
    coeff = weights()
    frozen_scores = checked(RUN,"physical_leads.csv.gz")
    actual,online_panels,fluct = [],[],[]
    for fold in range(len(FOLDS)):
        _,_,_,held = batches(bank,archive,fold,coverage,basis,experts)
        f = FrozenReference(fold,refs)
        auxiliary_net = auxiliary(fold,short)["forward"]
        rec,par = (restore(RUN/str(fold)/a,240) for a in ("driven_recurrent","matched_parallel"))
        for panel,item,p in held:
            if panel.scope not in SCOPES:
                continue
            expert = p if panel.scope==SCOPES[0] else f.replay(item)[1]
            view,_,_ = evaluation_inputs(panel,item,fold,expert,coeff,archive,auxiliary_net)
            table = {BASE:view.anchor,ORIGINAL:predict(rec,view,"driven_recurrent")[0],
                     CONTROL:predict(par,view,"matched_parallel")[0],SWAP:predict(rec,view,"matched_parallel")[0]}
            for arm,field in table.items():
                chk = 0 if arm==BASE else 240
                records(actual,panel,fold,arm,chk,42,field.cpu())
                rows = panel.data["rows"][KEYS[:-1]].assign(fold=fold)
                fluct.append(dynamic_records(arm,panel.scope,rows,field,panel.data["y"]))
            if fold==0:
                online_panels.append(panel)
    data = with_columns(pd.DataFrame(actual))
    anchor_parity(data,frozen_scores,BASE,BASE)
    replay = []
    keys = ["scope",*KEYS,"lead"]
    for arm in (ORIGINAL,CONTROL):
        fresh = data[data.arm.eq(arm)].set_index(keys).mse.sort_index()
        saved = frozen_scores[frozen_scores.arm.eq(arm)&frozen_scores.checkpoint.eq(240)].set_index(keys).mse.sort_index()
        pd.testing.assert_index_equal(fresh.index,saved.index)
        np.testing.assert_allclose(fresh,saved,rtol=3e-4,atol=1e-7)
        delta = (fresh-saved).abs()
        replay.append(dict(arm=arm,max_lead_abs_difference=delta.max(),
                           mean_lead_abs_difference=delta.mean(),max_relative=(delta/saved.clip(lower=1e-16)).max()))
    pd.DataFrame(replay).to_csv(OUT/"cached_replay.csv",index=False)
    data.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    comparisons = [(a,b) for a in (ORIGINAL,CONTROL,SWAP) for b in (BASE,SWAP) if a!=b]
    table = fit_scores(data,comparisons,(240,))
    table.to_csv(OUT/"paired.csv",index=False)
    pd.concat(fluct,ignore_index=True).to_csv(OUT/"fluctuation.csv",index=False)
    check = [online(panel,frozen_scores) for panel in online_panels]
    pd.DataFrame(check).to_csv(OUT/"online.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),issuer=sha_file(ROOT/"issue_recentered.py"),
                 parent=sha_file(RUN/"receipt.json"),intervention_after_training=True,
                 new_native_denoises=len(check)*4,new_confirmation_opened=0)
    print(table.query('rate==0 and view=="full" and metric in ["mse","dynamic"]')[
        ["scope","arm","reference","metric","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
