"""Verify the real deployment path and archive fluctuation metrics for all held windows."""

from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from edge_state import ARMS, predict
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import BASE, OUT, ROOT, STEPS, evaluation_inputs, load
from fit_horizon_state import save_receipt, verify
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import HiddenArchive, tensor_keys
from issue_edges import EdgeIssuer
from issue_prospective_band import TIMES
from physical_fields import KEYS, SCOPES
from ridge_data import FOLDS
from score_components import checked
from train_prefix import configure

CHECK = ROOT / "verification"


def dynamic_records(arm, scope, rows, point, truth):
    p = point - point.mean(2, keepdim=True)
    y = truth - truth.mean(2, keepdim=True)
    dims = (1, 2, 3, 4)
    energy, target = p.square().mean(dims), y.square().mean(dims)
    dot = (p * y).mean(dims)
    return rows.assign(
        scope=scope, arm=arm, pred_fluctuation=energy.cpu().numpy(),
        true_fluctuation=target.cpu().numpy(),
        fluctuation_correlation=(dot / (energy * target).clamp_min(1e-18).sqrt()).cpu().numpy())


@torch.inference_mode()
def time_head(net, view, arm):
    i = torch.arange(1, device=view.anchor.device)
    for _ in range(4):
        net(view, i, arm)
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(20):
        net(view, i, arm)
    torch.cuda.synchronize()
    return (perf_counter() - start) * 50


def online(panel, case, score, scope, fold, arm):
    i = np.flatnonzero(panel.data["rows"].rate.eq(1))[0]
    row = panel.data["rows"].iloc[i]
    rate = int(row.rate)
    medium = "piv" if scope == SCOPES[0] else "cfd"
    head = EdgeIssuer(fold, medium, arm, 42, STEPS[-1])
    x = panel.data["x"][i:i+1].contiguous()
    torch.cuda.synchronize()
    t = perf_counter()
    legal, stage = head.single_issue(x, rate)
    torch.cuda.synchronize()
    a = perf_counter()
    point = head.correct(x, rate, legal, stage)
    torch.cuda.synchronize()
    b = perf_counter()
    engine = head.engine.spatial.engine
    assert engine.steps == TIMES and engine.reference.denoises == 4
    expected = score[(score.scope.eq(scope)) & score.arm.eq(arm) & score.checkpoint.eq(STEPS[-1])
                     & score.file.eq(row.file) & score.boundary.eq(row.boundary) & score.rate.eq(rate)].sort_values("lead")
    assert expected.lead.tolist() == list(range(1, 21))
    y = panel.data["y"][i:i+1].cpu()
    stats = (y - point).square().mean((1, 3, 4))[0].numpy()
    np.testing.assert_allclose(stats, expected.mse.to_numpy(), rtol=3e-4, atol=1e-7)
    with torch.inference_mode():
        cached = head.state(case, torch.as_tensor([i], device=x.device), arm)[0].cpu()
    error = (cached - point).square().mean().sqrt().item()
    return dict(scope=scope, file=row.file, boundary=row.boundary, rate=rate, fold=fold, input_sha256=tensor_keys(x)[0],
                native_denoises=engine.reference.denoises, step_order="/".join(map(str, TIMES)),
                backbone_and_shared_ms=1000 * (a - t), correction_chain_ms=1000 * (b - a),
                max_lead_mse_delta=np.abs(stats - expected.mse.to_numpy()).max(), prediction_rms=error)


def run():
    seeds = 42
    base = OUT / str(seeds)
    score = checked(base, "physical_leads.csv.gz")
    coverage, basis, expert_receipt, short = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    refs, _ = reference_receipts()
    bank, archive = MatchedWindows(), HiddenArchive()
    coeff = weights()
    fluctuation, timing, deployment = [], [], []
    for fold in range(len(FOLDS)):
        _, _, _, held = batches(bank, archive, fold, coverage, basis, expert_receipt)
        frozen = FrozenReference(fold, refs)
        models = {arm: load(base / str(fold) / arm, STEPS[-1]) for arm in ARMS}
        aux = auxiliary(fold, short)["forward"]
        for panel, item, p in held:
            scope = panel.scope
            if scope not in SCOPES:
                continue
            expert_point = p if scope == SCOPES[0] else frozen.replay(item)[1]
            view, fixed, _ = evaluation_inputs(panel, item, fold, expert_point, coeff, archive, aux)
            rows = panel.data["rows"][KEYS[:-1]].assign(fold=fold)
            truth = panel.data["y"]
            points = {**fixed, BASE: view.anchor, "native": panel.data["refs"]["native"]}
            for arm, net in models.items():
                points[arm] = predict(net, view, arm)[0]
                timing.append(dict(scope=scope, fold=fold, arm=arm, ms_per_cached_head=time_head(net, view, arm)))
            fluctuation.extend(dynamic_records(k, scope, rows, v, truth) for k, v in points.items())
            if fold == 0:
                deployment.append(online(panel, view, score, scope, fold, ARMS[0]))
    values = pd.concat(fluctuation, ignore_index=True)
    assert values.groupby(["scope", "arm"]).size().eq(64).all()
    CHECK.mkdir(exist_ok=True)
    values.to_csv(CHECK / "fluctuations.csv", index=False)
    pd.DataFrame(timing).to_csv(CHECK / "cost.csv", index=False)
    checks = pd.DataFrame(deployment)
    checks.to_csv(CHECK / "online.csv", index=False)
    save_receipt(CHECK, "receipt.json", code=sha_file(__file__), issuer=sha_file(ROOT / "issue_edges.py"),
                 run=sha_file(base / "receipt.json"), new_native_denoises=int(checks.native_denoises.sum()),
                 new_confirmation_opened=0)
    print(checks.to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
