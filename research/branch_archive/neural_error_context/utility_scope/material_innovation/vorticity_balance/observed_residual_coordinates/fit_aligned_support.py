"""Reissue legally observed prefix errors into a common end-of-window coordinate."""

from dataclasses import replace

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from episode_model import coarse
from fit_episode import strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt
from fit_joint_risk import DUAL_RUN, HISTORY_FITS, NATIVE_FITS, ORDER
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from fit_residual_coordinates import DEPENDENCY, ROOT as PARENT, coefficients, get_bundle, restore, train
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from prepare_prefix_direction import CUTS
from residual_coordinates import issue
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from state_transport import optical_displacement, sampling_grid, warp
from train_prefix import configure

ROOT = PARENT / "aligned_support"
ARMS = ("support_forward", "support_reverse", "support_wrong_age", "support_motion")
STEPS = (240, 480)


@torch.no_grad()
def transform(bundle, displacement, mode):
    elapsed = [9-c-offset for offset in (0, 1) for c in CUTS]
    assert elapsed == [5, 3, 1, 4, 2, 0]
    if mode == "support_wrong_age":
        elapsed = list(reversed(elapsed))
    if mode == "support_reverse":
        elapsed = [-k for k in elapsed]
    original = bundle.motion if mode == "support_motion" else bundle.support
    stack = torch.stack([warp(e, sampling_grid(k * displacement)) if k else e
                         for e, k in zip(original.unbind(1), elapsed)], dim=1)
    origin = original.square().mean((2, 3, 4), keepdim=True).sqrt()
    target = stack.square().mean((2, 3, 4), keepdim=True).sqrt()
    moving = torch.tensor([k != 0 for k in elapsed], device=stack.device).view(1, -1, 1, 1, 1)
    updated = torch.where((target > 1e-8) & moving, stack * (origin / target.clamp_min(1e-8)), original)
    torch.testing.assert_close(updated.square().mean((2, 3, 4)).sqrt(),
                               origin.flatten(2)[:, :, 0], rtol=3e-5, atol=2e-6)
    if mode in ("support_forward", "support_motion"):
        torch.testing.assert_close(updated[:, -1], original[:, -1], rtol=0, atol=0)
    return replace(bundle, support=updated)


def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    out = ROOT / "42_480"
    out.mkdir(exist_ok=True, parents=True)
    definition = out / "definition.json"
    upstream = (ORDER, DEPENDENCY, DUAL_RUN, NATIVE_FITS, HISTORY_FITS, PARENT / "state_transport/42_480")
    names = ("fit_aligned_support.py", "ALIGNED_SUPPORT.md", "residual_coordinates.py",
             "fit_residual_coordinates.py", "state_transport.py")
    identity = dict(source=bank.provenance, native=sha_file(RECORD / "receipt.json"),
                    dependencies={str(k.relative_to(PARENT.parent)): sha_file(k / "receipt.json") for k in upstream},
                    code={k: sha_file(PARENT / k) for k in names}, arms=list(ARMS), seed=42, steps=480)
    if not definition.exists():
        write(definition, identity)
    assert read_json(definition) == identity
    rows, terms, solved = [], [], {}
    for fold in range(len(FOLDS)):
        a, _, selected, matches, _, cutoff, *_ = bank.fold(fold)
        base, proxy = strategy("measured", fold, 42, cutoff)
        models = [load(v / str(fold) / "pair_mse", 960) for v in (NATIVE_FITS, HISTORY_FITS)]
        inv, _ = coefficients(fold)
        ids = matched_ids(matches, len(a.data["rows"]))["measured"]
        train_bundle = get_bundle(a, ids, archive, base, proxy, models, inv, fold)
        estimated = optical_displacement(coarse(train_bundle.common))
        y = a.data["y"][ids]
        order = read_json(ORDER / str(fold) / "direct_moment" / "order.json")
        assert len(order) == 480
        seen = set(tensor_keys(a.data["x"][ids]))
        held = []
        for p in selected:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            h = get_bundle(p, slice(None), archive, base, proxy, models, inv)
            held.append((p, h, optical_displacement(coarse(h.common))))
            records(rows, p, fold, "source_inverse", 0, 42, h.anchor.cpu())
        for arm in ARMS:
            path = out / str(fold) / arm
            d = transform(train_bundle, estimated, arm)
            check = [(p, transform(h, v, arm)) for p, h, v in held]
            train(path, d, y, order, check, "observed_coords", 42, sha_file(definition), False)
            solved[f"{fold}/{arm}"] = sha_file(path / "receipt.json")
            for step in STEPS:
                model = restore(path, step)
                for p, h in check:
                    r = issue(model, h, "observed_coords")
                    field = h.anchor + r
                    records(rows, p, fold, arm, step, 42, field.cpu())
                    if step == 480:
                        signed_rows(terms, p, arm, "source_inverse", fold, 42, step, field.cpu(), r.cpu())
            print(f"Fold {fold} {arm}: finished fitting aligned observed support.", flush=True)
    q = with_columns(pd.DataFrame(rows))
    key = ["scope", "file", "boundary", "rate", "arm", "checkpoint", "seed"]
    assert not q.duplicated(key + ["lead"]).any() and q.groupby(key).lead.nunique().eq(20).all()
    q.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(terms).to_csv(out / "signed_utility.csv.gz", index=False, compression=GZIP)
    save_receipt(out, "receipt.json", definition=sha_file(definition), fits=solved, updates=480*len(solved),
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
