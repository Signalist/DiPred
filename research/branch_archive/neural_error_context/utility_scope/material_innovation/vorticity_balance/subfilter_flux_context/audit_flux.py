"""Measure available direction changes and same-weight response on held real windows."""

from fit_flux import ARMS, ROOT, STEPS, evaluation_inputs

import pandas as pd
import torch

from acquire_poitiers import sha_file
from boundary_edges import Fold
from data_band import MatchedWindows
from driven_state import predict
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from flux_context import FluxHead, prepare
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import HiddenArchive
from physical_fields import KEYS, SCOPES
from physical_scores import fit_scores
from regime_data import HISTORY
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "audit"
REFERENCE = "same_weights_observed_flux"


def contrasts(data):
    obs, mom, pred = data.observed, data.resolved, data.native[:, 1:]
    return {"time_mismatch": (obs["actual"], obs["swapped"]),
            "resolved_direction": (obs["actual"], obs["resolved"]),
            "history_query": (pred, data.history_direction),
            "backtest_motion": (mom["actual"], mom["motion"])}


def examine(panel, raw, details, model, case, meta, fold):
    primary, correction = predict(model, case, ARMS[0])
    records(raw, panel, fold, REFERENCE, 0, 42, primary.cpu())
    axes = (1, 2, 3, 4)
    for name, fields in contrasts(case).items():
        target, control = (x.double() for x in fields)
        power = target.square().mean(axes)
        assert (power > 0).all()
        cosine = (target * control).mean(axes) / (power * control.square().mean(axes)).sqrt()
        mismatched, _ = predict(model, case, name)
        tag = f"same_weights_{name}"
        records(raw, panel, fold, tag, 1, 42, mismatched.cpu())
        details.append(meta[KEYS].assign(
            fold=fold, scope=panel.scope, variant=name, feature_cosine=cosine.cpu().numpy(),
            physical_feature_power=power.cpu().numpy(),
            velocity_change_power=(primary-mismatched).square().mean(axes).cpu().numpy(),
            correction_power=correction.square().mean(axes).cpu().numpy(),
        ))


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    fit = ROOT / "fits"
    old = checked(fit, "physical_leads.csv.gz")
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, experts, aux = [verify(p) for p in (COVERAGE, BASIS, EXPERTS, AUX)]
    baseline, _ = reference_receipts()
    combination = weights()
    raw, changes = [], []
    for fold in range(len(FOLDS)):
        source = Fold(fold, bank.fold(fold))
        _, _, _, panels = batches(source, archive, fold, coverage, basis, experts)
        reference = FrozenReference(fold, baseline)
        short = auxiliary(fold, aux)["forward"]
        folder = fit / str(fold) / ARMS[0]
        path = folder / f"step{STEPS[-1]}.pt"
        assert sha_file(path) == verify(folder)["products"][path.name]
        model = FluxHead().cuda().eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        for panel, packet, expert in panels:
            if panel.scope not in SCOPES:
                continue
            p = expert if panel.scope == SCOPES[0] else reference.replay(packet)[1]
            base, _, meta = evaluation_inputs(panel, packet, fold, p, combination, archive, short)
            x = panel.data["x"]
            available = panel.data["refs"]
            case = prepare(base, x, available["native"], available[HISTORY],
                           x.new_tensor(meta.rate.to_numpy()), short)
            examine(panel, raw, changes, model, case, meta, fold)
    metrics = with_columns(pd.DataFrame(raw))
    anchor_parity(metrics, old[old.checkpoint.eq(STEPS[-1])], REFERENCE, ARMS[0])
    comparison = [(f"same_weights_{name}", REFERENCE) for name in ARMS[1:]]
    paired = fit_scores(metrics, comparison, (1,))
    fields = pd.concat(changes, ignore_index=True)
    key = ["scope", "rate", "variant"]
    cols = ["feature_cosine", "physical_feature_power", "velocity_change_power", "correction_power"]
    by_file = fields.groupby([*key, "file"])[cols].mean().groupby(level=key).mean().reset_index()
    by_file["velocity_change_over_correction_power"] = by_file.velocity_change_power / by_file.correction_power
    paired.to_csv(OUT / "paired.csv", index=False)
    by_file.to_csv(OUT / "feature_summary.csv", index=False)
    fields.to_csv(OUT / "feature_windows.csv.gz", index=False, compression=GZIP)
    metrics.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    save_receipt(OUT, "receipt.json", code=sha_file(__file__), fit=sha_file(fit / "receipt.json"),
                 replay_verified=True, same_weights=True, new_native_denoises=0, new_confirmation_opened=0)
    print(by_file[key+["feature_cosine", "velocity_change_over_correction_power"]].round(6).to_string(index=False))


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
