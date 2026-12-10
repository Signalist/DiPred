"""Verify two existing real windows with one actual Native issue apiece."""

from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from fit_dictionary import BASIS, EXPERTS
from fit_horizon_state import save_receipt, verify
from fit_pairs import AUX, auxiliary
from fit_support_state import ROOT, STEPS
from frozen_reference import reference_receipts
from hidden_cache import HiddenArchive, tensor_keys
from issue_prospective_band import TIMES
from issue_support_state import StateIssuer
from physical_fields import KEYS, SCOPES, geometry
from regime_data import HISTORY
from score_components import checked
from state_examples import prepare_fold
from support_state import predict
from train_prefix import configure

OUT = ROOT / "single_issue"


def run():
    fold = 0
    bank, archive = MatchedWindows(), HiddenArchive()
    meta = geometry()[0]
    config = dict(basis=verify(BASIS), experts=verify(EXPERTS))
    short = auxiliary(fold, verify(AUX))["forward"]
    _, _, _, held, _ = prepare_fold(bank, archive, fold, config, reference_receipts()[0], short, meta)
    raw = checked(ROOT / "state_fits" / "42", "physical_leads.csv.gz")
    records = []
    for scope in SCOPES:
        panel, offline, _ = next(v for v in held if v[0].scope == scope)
        i = np.flatnonzero(panel.data["rows"].rate.eq(1))[0]
        row = panel.data["rows"].iloc[i:i+1].assign(fold=fold)[KEYS].merge(
            meta[scope], on=KEYS, validate="one_to_one").iloc[0]
        model = StateIssuer(fold, "signed_state", STEPS[-1], float(row.dx_m), float(row.dy_m),
                            scope == SCOPES[0])
        x = panel.data["x"][i:i+1].contiguous()
        torch.cuda.synchronize()
        started = perf_counter()
        legal, captured = model.single_issue(x, int(row.rate))
        torch.cuda.synchronize()
        issued = perf_counter()
        bound = model.bind(x, int(row.rate), legal, pd.DataFrame(dict(rate=[int(row.rate)])))
        online = model.prepare_state(bound, captured)
        field = predict(model.state, online, model.arm)[0].cpu()
        torch.cuda.synchronize()
        elapsed = perf_counter()
        direct_output = model.correct(x, int(row.rate), legal, captured)
        torch.testing.assert_close(field, direct_output, rtol=0, atol=0)
        engine = model.engine.spatial.engine
        assert engine.steps == TIMES and engine.reference.denoises == 4
        assert field.shape == x.shape and field.isfinite().all()
        expected = raw[(raw.scope.eq(scope)) & raw.arm.eq("signed_state")
                       & raw.checkpoint.eq(STEPS[-1]) & raw.file.eq(row.file)
                       & raw.boundary.eq(row.boundary) & raw.rate.eq(row.rate)].sort_values("lead")
        assert expected.lead.tolist() == list(range(1, 21))
        mse = (field - panel.data["y"][i:i+1].cpu()).square().mean((1, 3, 4))[0].numpy()
        largest = float(np.max(np.abs(mse - expected.mse.to_numpy())))
        with torch.inference_mode():
            cached = model.state(offline, torch.as_tensor([i], device=x.device), model.arm)[0].cpu()
        ref = panel.data["refs"]
        records.append(dict(scope=scope, file=row.file, boundary=row.boundary, rate=row.rate, fold=fold,
                            input_sha256=tensor_keys(x)[0], leads=20, native_denoises=4,
                            native_steps="/".join(map(str, TIMES)), max_lead_mse_delta=largest,
                            forecast_rms=(field-cached).square().mean().sqrt().item(),
                            native_rms=(ref["native"][i:i+1]-legal[0]).square().mean().sqrt().item(),
                            history_rms=(ref[HISTORY][i:i+1]-legal[1]).square().mean().sqrt().item(),
                            anchor_rms=(offline.anchor[i:i+1]-online.anchor).square().mean().sqrt().item(),
                            query_rms=(offline.query[i:i+1]-online.query).square().mean().sqrt().item(),
                            backbone_and_shared_ms=1000*(issued - started),
                            correction_chain_ms=1000*(elapsed - issued),
                            parity=bool(np.allclose(mse, expected.mse, rtol=3e-4, atol=1e-7))))
    OUT.mkdir(exist_ok=True)
    table = pd.DataFrame(records)
    table.to_csv(OUT / "online.csv", index=False)
    save_receipt(OUT, "receipt.json", code=sha_file(__file__), issuer=sha_file(ROOT / "issue_support_state.py"),
                 scored=sha_file(ROOT / "state_fits" / "42" / "receipt.json"), new_confirmation_opened=0,
                 new_native_denoises=int(table.native_denoises.sum()), parity=bool(table.parity.all()))
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
