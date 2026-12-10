"""Test exact observed-to-issued lag cues while retaining the original edge readout."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from edge_state import predict
from episode_model import UNIT, coarse
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import OUT, ROOT, STEPS, evaluation_inputs, fit, load, training_inputs
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import BASE, weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import HiddenArchive, tensor_keys
from medium_matching import matched_ids
from physical_fields import KEYS, SCOPES
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

BOUNDARY = ROOT / "observed_boundary"
VARIANTS = ("joint_latent", "physical_control")


@dataclass
class Fold:
    index: int
    data: tuple

    def fold(self, n):
        assert self.index == n
        return self.data


@torch.no_grad()
def observed_query(data, x):
    assert len(x) == len(data)
    past, center = coarse(x)[:, :, -4:], coarse(data.anchor)
    timeline = torch.cat((past, center), dim=2)
    actual = torch.cat((center, center - timeline[:, :, 3:23], center - timeline[:, :, :20]), dim=1)
    query = data.query.clone()
    adjusted = (actual / UNIT).asinh()
    torch.testing.assert_close(adjusted[:, 2:4, 1:], query[:, 2:4, 1:], rtol=0, atol=0)
    torch.testing.assert_close(adjusted[:, 4:6, 4:], query[:, 4:6, 4:], rtol=0, atol=0)
    assert torch.count_nonzero(query[:, 2:6, :1]) == 0
    assert (adjusted[:, 2:4, 0].abs().amax((1, 2, 3)) > 1e-5).all()
    query[:, :6] = adjusted
    return replace(data, query=query)


def run():
    BOUNDARY.mkdir(exist_ok=True)
    main = OUT / "42"
    original = checked(main, "physical_leads.csv.gz")
    ordering = checked(main, "draws.csv.gz")
    archive, bank = HiddenArchive(), MatchedWindows()
    coverage, basis, experts, aux = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    refs, hashes = reference_receipts()
    combo = weights()
    note = dict(train=sha_file(ROOT / "fit_edges.py"), code=sha_file(__file__),
                protocol=sha_file(ROOT / "BOUNDARY_PROTOCOL.md"), training=sha_file(main / "receipt.json"),
                data=bank.provenance, baseline=hashes, arms=list(VARIANTS), seed=42)
    setup = BOUNDARY / "definition.json"
    write(setup, note)
    identity = sha_file(setup)
    raw, hashes = [], {}
    for fold in range(len(FOLDS)):
        view = Fold(fold, bank.fold(fold))
        prior, target, order, held = batches(view, archive, fold, coverage, basis, experts)
        reader = FrozenReference(fold, refs)
        short = auxiliary(fold, aux)["forward"]
        _, numerical = reader.replay(prior)
        source, meta = training_inputs(view, fold, archive, prior, target, numerical, combo, short)
        a, b, _, match, *_ = view.data
        indices = matched_ids(match, len(a.data["rows"]))
        x = torch.cat((a.data["x"][indices["measured"]],
                       b.data["x"][[j - len(a.data["rows"]) for j in indices["numerical"]]]))
        assert tensor_keys(x) == meta.input_sha256.tolist()
        source = observed_query(source, x)
        registered = ordering[ordering.fold.eq(fold)].slot.to_numpy()
        np.testing.assert_array_equal(np.asarray(order[:STEPS[-1]]).flatten(), registered)
        targets = []
        for panel, item, predicted in held:
            if panel.scope not in SCOPES:
                continue
            point = predicted if panel.scope == SCOPES[0] else reader.replay(item)[1]
            batch, legal, _ = evaluation_inputs(panel, item, fold, point, combo, archive, short)
            targets.append((panel, observed_query(batch, panel.data["x"]), legal))
            records(raw, panel, fold, BASE, 0, 42, batch.anchor.cpu())
        for arm in VARIANTS:
            path = BOUNDARY / str(fold) / arm
            fit(path, source, target, order[:STEPS[-1]], targets, arm, 42, identity)
            hashes[f"{fold}/{arm}"] = sha_file(path / "receipt.json")
            for step in STEPS:
                model = load(path, step)
                for panel, packed, _ in targets:
                    estimate = predict(model, packed, arm)[0]
                    records(raw, panel, fold, arm+"_observed", step, 42, estimate.cpu())
        print(f"Fold {fold}: two matched observed-boundary retrains complete.", flush=True)
    physical = with_columns(pd.DataFrame(raw))
    anchor_parity(physical, original, BASE, BASE)
    data = pd.concat((physical, original[original.arm.isin(VARIANTS)]), ignore_index=True)
    pairs = [(a + "_observed", b) for a in VARIANTS for b in (BASE, a)]
    pairs.append((VARIANTS[0]+"_observed", VARIANTS[1]+"_observed"))
    score = fit_scores(data, pairs, STEPS)
    physical.to_csv(BOUNDARY / "physical_leads.csv.gz", index=False, compression=GZIP)
    score.to_csv(BOUNDARY / "paired.csv", index=False)
    save_receipt(BOUNDARY, "receipt.json", definition=identity, models=hashes,
                 updates=len(hashes)*STEPS[-1], new_native_denoises=0, new_confirmation_opened=0)
    print(score.query('view=="full" and checkpoint==240 and rate==0 and metric in ["first","mse","early5"]')[
        ["scope", "arm", "reference", "metric", "effect_pct", "group_lo", "group_hi"]
    ].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
