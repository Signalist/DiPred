"""Replay held fluctuation metrics and verify the physical one-issue entry point."""

from time import perf_counter

from fit_driven import BASE, OUT, ROOT, evaluation_inputs, restore

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from driven_state import ARMS, predict
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import HiddenArchive, tensor_keys
from issue_driven import DrivenIssuer
from issue_prospective_band import TIMES
from physical_fields import KEYS, SCOPES
from ridge_data import FOLDS
from score_components import checked
from train_prefix import configure
from verify_edges import dynamic_records

CHECK = ROOT / "verification"


@torch.inference_mode()
def time_head(model, data, arm):
    ids = torch.arange(1, device=data.anchor.device)
    for _ in range(3):
        model(data, ids, arm)
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(24):
        model(data, ids, arm)
    torch.cuda.synchronize()
    return 1000 * (perf_counter()-start) / 24


def deployed(panel, case, archived, scope, arm):
    i = np.flatnonzero(panel.data["rows"].rate.eq(1))[0]
    row = panel.data["rows"].iloc[i]
    cadence = int(row.rate)
    medium = "piv" if scope == SCOPES[0] else "cfd"
    model = DrivenIssuer(0,medium,arm,42,240,240)
    x = panel.data["x"][i:i+1].contiguous()
    torch.cuda.synchronize()
    start = perf_counter()
    flow, stages = model.single_issue(x, cadence)
    torch.cuda.synchronize()
    issued = perf_counter()
    found = model.correct(x, cadence, flow, stages)
    torch.cuda.synchronize()
    end = perf_counter()
    engine = model.engine.spatial.engine
    assert engine.steps == TIMES and engine.reference.denoises == 4
    chosen = archived[(archived.scope.eq(scope)) & archived.arm.eq(arm) & archived.checkpoint.eq(240)
                      & archived.file.eq(row.file) & archived.boundary.eq(row.boundary) & archived.rate.eq(cadence)]
    expected = chosen.sort_values("lead")
    assert expected.lead.tolist() == list(range(1,21))
    y = panel.data["y"][i:i+1].cpu()
    runtime_mse = (found-y).square().mean((1,3,4))[0].numpy()
    np.testing.assert_allclose(runtime_mse,expected.mse,rtol=3e-4,atol=1e-7)
    with torch.inference_mode():
        cached = model.state(case,torch.as_tensor([i],device=x.device),arm)[0].cpu()
    return dict(scope=scope,file=row.file,boundary=row.boundary,rate=cadence,fold=0,input_sha256=tensor_keys(x)[0],
                backbone_and_shared_ms=1000*(issued-start),correction_ms=1000*(end-issued),
                prediction_rms=(cached-found).square().mean().sqrt().item(), native_denoises=4,
                native_steps="/".join(map(str,TIMES)),max_frame_mse_difference=np.abs(runtime_mse-expected.mse).max())


def run():
    fit = OUT/"42_240"
    previous = checked(fit,"physical_leads.csv.gz")
    coverage, basis, experts, short = map(verify,(COVERAGE,BASIS,EXPERTS,AUX))
    refs, _ = reference_receipts()
    bank, archive = MatchedWindows(), HiddenArchive()
    coefficients = weights()
    fluct, timings, online = [], [], []
    for fold in range(len(FOLDS)):
        _,_,_,held = batches(bank,archive,fold,coverage,basis,experts)
        ref = FrozenReference(fold,refs)
        prefix = auxiliary(fold,short)["forward"]
        models = {arm: restore(fit/str(fold)/arm,240) for arm in ARMS}
        for panel, item, p in held:
            scope = panel.scope
            if scope not in SCOPES:
                continue
            expert = p if scope == SCOPES[0] else ref.replay(item)[1]
            data, refs_by_arm, _ = evaluation_inputs(panel,item,fold,expert,coefficients,archive,prefix)
            obs = panel.data["rows"][KEYS[:-1]].assign(fold=fold)
            y = panel.data["y"]
            points = {**refs_by_arm,BASE:data.anchor,"native":panel.data["refs"]["native"]}
            for arm, model in models.items():
                points[arm] = predict(model,data,arm)[0]
                timings.append(dict(scope=scope,arm=arm,fold=fold,head_ms=time_head(model,data,arm)))
            fluct.extend(dynamic_records(a,scope,obs,v,y) for a,v in points.items())
            if fold == 0:
                online.append(deployed(panel,data,previous,scope,ARMS[0]))
    CHECK.mkdir(exist_ok=True)
    values = pd.concat(fluct,ignore_index=True)
    assert values.groupby(["scope","arm"]).size().eq(64).all()
    values.to_csv(CHECK/"fluctuation.csv",index=False)
    pd.DataFrame(timings).to_csv(CHECK/"timing.csv",index=False)
    checks = pd.DataFrame(online)
    checks.to_csv(CHECK/"online.csv",index=False)
    save_receipt(CHECK,"receipt.json",code=sha_file(__file__),issuer=sha_file(ROOT/"issue_driven.py"),
                 fit=sha_file(fit/"receipt.json"),new_native_denoises=int(checks.native_denoises.sum()),
                 new_confirmation_opened=0)
    print(checks.to_string(index=False),flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
