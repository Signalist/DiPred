"""Check actual single-issue parity and measure the four trained state heads."""

from fit_exchange import ARMS, ROOT, STEPS, evaluation_inputs

from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from boundary_edges import Fold
from data_band import MatchedWindows
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import HiddenArchive, tensor_keys
from issue_exchange import ExchangeIssuer
from issue_prospective_band import TIMES
from physical_fields import SCOPES
from score_components import checked
from train_prefix import configure
from verify_driven import time_head

OUT = ROOT / "online_verification"


def run():
    step = STEPS[-1]
    folder = ROOT / "fits"
    archived = checked(folder, "physical_leads.csv.gz")
    fold = 0
    source, archive = MatchedWindows(), HiddenArchive()
    bank = Fold(fold, source.fold(fold))
    coverage, basis, experts, aux = [verify(p) for p in (COVERAGE, BASIS, EXPERTS, AUX)]
    _, _, _, panels = batches(bank, archive, fold, coverage, basis, experts)
    baseline, _ = reference_receipts()
    ref = FrozenReference(fold, baseline)
    short = auxiliary(fold, aux)["forward"]
    combination = weights()
    verified, timings = [], []
    for panel, ready, measured_expert in panels:
        scope = panel.scope
        if scope not in SCOPES:
            continue
        p = measured_expert if scope == SCOPES[0] else ref.replay(ready)[1]
        data, _, rows = evaluation_inputs(panel, ready, fold, p, combination, archive, short)
        medium = rows.medium.iloc[0]
        row = rows[rows.rate.eq(1)].iloc[0]
        i, rate = row.name, int(row.rate)
        x = panel.data["x"][i:i+1].contiguous()
        armed = ExchangeIssuer(fold, medium, ARMS[0], step)
        torch.cuda.synchronize()
        started = perf_counter()
        issued, stages = armed.single_issue(x, rate)
        torch.cuda.synchronize()
        after_native = perf_counter()
        result = armed.correct(x, rate, issued, stages)
        torch.cuda.synchronize()
        after_corrector = perf_counter()
        engine = armed.engine.spatial.engine
        assert engine.steps == TIMES and engine.reference.denoises == 4
        picked = archived[(archived.scope.eq(scope)) & archived.arm.eq(ARMS[0])
                          & archived.checkpoint.eq(step) & archived.rate.eq(rate)
                          & archived.file.eq(row.file) & archived.boundary.eq(row.boundary)].sort_values("lead")
        assert picked.lead.tolist() == list(range(1, 21))
        assert result.shape == x.shape and result.isfinite().all()
        truth = panel.data["y"][i:i+1].cpu()
        mse = (result - truth).square().mean((1, 3, 4))[0].numpy()
        np.testing.assert_allclose(mse, picked.mse, rtol=3e-4, atol=1e-7)
        with torch.inference_mode():
            cache = armed.state(data, torch.as_tensor([i], device=x.device), ARMS[0])[0].cpu()
        verified.append(dict(scope=scope, fold=fold, file=row.file, boundary=row.boundary,
                             rate=rate, input_sha256=tensor_keys(x)[0], leads=20,
                             native_denoises=engine.reference.denoises, native_steps="/".join(map(str, TIMES)),
                             backbone_and_shared_ms=1000*(after_native-started),
                             correction_chain_ms=1000*(after_corrector-after_native),
                             forecast_rms=(result-cache).square().mean().sqrt().item(),
                             max_lead_mse_difference=np.abs(mse-picked.mse).max()))
        for arm in ARMS:
            w = folder / str(fold) / arm / f"step{step}.pt"
            assert sha_file(w) == verify(w.parent)["products"][w.name]
            armed.state.load_state_dict(torch.load(w, weights_only=True, map_location="cpu"))
            timings.append(dict(scope=scope, fold=fold, arm=arm, head_ms=time_head(armed.state, data, arm)))
    assert len(verified) == len(SCOPES)
    OUT.mkdir(exist_ok=True)
    table = pd.DataFrame(verified)
    table.to_csv(OUT / "online.csv", index=False)
    pd.DataFrame(timings).to_csv(OUT / "timings.csv", index=False)
    save_receipt(OUT, "receipt.json", code=sha_file(__file__), fit=sha_file(folder / "receipt.json"),
                 issuer=sha_file(ROOT / "issue_exchange.py"), lead_parity=True,
                 new_native_denoises=int(table.native_denoises.sum()), new_confirmation_opened=0)
    print(table.to_string(index=False))


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
