"""Fit two lawfully sampled source windows to check accessible optimization capacity."""

import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from edge_state import EdgeState
from episode_model import UNIT
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import ROOT, capacity, training_inputs
from fit_horizon_state import save_receipt, verify
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from train_prefix import configure

OUT = ROOT / "small_fit"
ARMS = ("joint_latent", "physical_control")
UPDATES = 720


def train_small(source, truth, ids, arm, labels):
    torch.manual_seed(42)
    net = EdgeState().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.00065, weight_decay=.001)
    records = []
    for i in range(1, UPDATES + 1):
        proposed, delta, z, s = net(source, ids, arm)
        loss = (proposed - truth[ids]).square().mean((1, 2, 3, 4))
        opt.zero_grad(set_to_none=True)
        (loss.mean() / UNIT**2).backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), .8).item()
        local = net.stage[0].weight.grad.norm().item()
        observed = net.support_key.weight.grad.norm().item()
        opt.step()
        records.append(labels.assign(arm=arm, update=i-1, mse=loss.detach().cpu().numpy(),
                                     correction_energy=delta.detach().square().mean((1, 2, 3, 4)).cpu().numpy(),
                                     gradient=grad, latent_gradient=local, support_key_gradient=observed,
                                     state_variance=z.detach().var().item(), observed_variance=s.detach().var().item()))
    with torch.inference_mode():
        p, d, z, s = net(source, ids, arm)
        records.append(labels.assign(arm=arm, update=UPDATES,
                                     mse=(p-truth[ids]).square().mean((1, 2, 3, 4)).cpu().numpy(),
                                     correction_energy=d.square().mean((1, 2, 3, 4)).cpu().numpy(),
                                     gradient=None, latent_gradient=None, support_key_gradient=None,
                                     state_variance=z.var().item(), observed_variance=s.var().item()))
    return pd.concat(records, ignore_index=True)


def run():
    bank, archive, fold = MatchedWindows(), HiddenArchive(), 0
    refs, identities = reference_receipts()
    coverage, stats, experts, short = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    features, y, _, _ = batches(bank, archive, fold, coverage, stats, experts, held=False)
    base = FrozenReference(fold, refs)
    _, numerical = base.replay(features)
    aux = auxiliary(fold, short)["forward"]
    source, rows = training_inputs(bank, fold, archive, features, y, numerical, weights(), aux)
    meta = rows.groupby(["file", "rate", "boundary"]).medium.nunique()
    matched = sorted(meta[meta.eq(2)].index)
    assert matched
    # Select from the known source roster without looking at any residual.
    name, rate, boundary = matched[len(matched)//2]
    lookup = rows[rows.file.eq(name) & rows.rate.eq(rate) & rows.boundary.eq(boundary)]
    assert set(lookup.medium) == {"piv", "cfd"} and len(lookup) == 2
    n = lookup.index.to_numpy()
    ids = torch.as_tensor(n, device=y.device)
    label = lookup.assign(**{k: v[n] for k, v in capacity(source, y).items()})
    output = pd.concat([train_small(source, y, ids, arm, label) for arm in ARMS], ignore_index=True)
    output["accessible_fraction"] = (output.reference_mse - output.mse) / output.projected_gain
    assert output.accessible_fraction.max() <= 1.0002
    OUT.mkdir(exist_ok=True)
    output.to_csv(OUT / "steps.csv", index=False)
    picked = output[output["update"].isin((0, 120, 240, 480, 720))]
    picked.to_csv(OUT / "summary.csv", index=False)
    save_receipt(OUT, "receipt.json", code=sha_file(__file__), architecture=sha_file(ROOT / "edge_state.py"),
                 cache=sha_file(RECORD / "receipt.json"), anchor=identities, fold=fold, source_examples=2,
                 new_native_denoises=0, updates=UPDATES * len(ARMS), new_confirmation_opened=0)
    print(picked[["arm", "medium", "update", "mse", "accessible_fraction"]].round(6).to_string(index=False))


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
