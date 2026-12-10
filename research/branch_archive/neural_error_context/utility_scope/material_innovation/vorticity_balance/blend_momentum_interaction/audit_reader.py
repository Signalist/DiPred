"""Distinguish coefficient alignment, amplitude and use of observed sign."""

from fit_reader import ARMS, ROOT, STEPS, development_cases

import pandas as pd
import torch

from acquire_poitiers import sha_file
from boundary_edges import Fold
from data_band import MatchedWindows
from driven_state import predict
from episode_model import coarse
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import OUT as EDGE
from fit_horizon_state import save_receipt, verify
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import HiddenArchive
from momentum_reader import MomentumReader
from physical_fields import KEYS, geometry
from probe_flux_direction import block
from ridge_data import FOLDS
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "reader_alignment"


def report(panel, data, model, fold):
    primary = predict(model, data, ARMS[0])[0].double()
    original = data.anchor.double()
    actual = (panel.data["y"].double()-original)
    action = primary-original
    shaped = block(coarse(actual))
    projection = (shaped[:, None]*data.directions.double()).sum(-1).square().sum((1,2,3,4))
    features = (1,2,3,4)
    # Coarse velocity has the same block-level mean objective; sum over coarse entries.
    z = coarse(action)
    e = coarse(actual)
    alignment = (z*e).sum(features)
    power = z.square().sum(features)
    ratio = power / projection.clamp_min(1e-12)
    cosine = alignment / (power*projection).clamp_min(1e-18).sqrt()
    best_scalar = alignment.clamp_min(0) / power.clamp_min(1e-12)
    achievable = projection * (32*64/(8*16))
    reference_loss = actual.square().sum(features)
    row = panel.data["rows"][KEYS[:-1]].reset_index(drop=True)
    scores = dict(
        direction_cosine=cosine.cpu().numpy(),
        fitted_power_over_oracle_power=ratio.cpu().numpy(),
        chosen_action_gain=(100*(2*alignment-power) * 16/reference_loss).cpu().numpy(),
        best_scalar_gain=(100*best_scalar.square()*power * 16/reference_loss).cpu().numpy(),
        best_scalar=best_scalar.cpu().numpy(),
        oracle_gain=(100*achievable/reference_loss).cpu().numpy(),
    )
    for arm in ARMS[1:]:
        alternate = predict(model,data,arm)[0].double()
        changed = (alternate - primary).square().sum(features) / action.square().sum(features).clamp_min(1e-12)
        real_difference = (panel.data["y"].double()-alternate).square().sum(features)-(
            panel.data["y"].double()-primary).square().sum(features)
        scores[f"{arm}_change_over_action_power"] = changed.cpu().numpy()
        scores[f"{arm}_mse_increase_over_blend_pct"] = (100*real_difference/reference_loss).cpu().numpy()
    return row.assign(scope=panel.scope,fold=fold,**scores)


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    train = ROOT/"reader_fit"
    grid,_,_ = geometry()
    bank,archive = MatchedWindows(),HiddenArchive()
    refs,_ = reference_receipts()
    combo = weights()
    specs = tuple(verify(a) for a in (COVERAGE,BASIS,EXPERTS,AUX))
    roster = checked(EDGE/"42","roster.csv.gz").query('split=="source"')
    evidence = []
    for fold in range(len(FOLDS)):
        state = Fold(fold,bank.fold(fold))
        _,_,_,panels = batches(state,archive,fold,*specs[:3])
        frozen = FrozenReference(fold,refs)
        short = auxiliary(fold,specs[3])["forward"]
        path = train/str(fold)/ARMS[0]
        weights_ = path/f"step{STEPS[-1]}.pt"
        assert sha_file(weights_) == verify(path)["products"][weights_.name]
        net = MomentumReader().cuda().eval()
        net.load_state_dict(torch.load(weights_,map_location="cpu",weights_only=True))
        cases = development_cases(panels,frozen,fold,archive,(combo,short),grid,roster[roster.fold.eq(fold)],[])
        for panel,ready in cases:
            evidence.append(report(panel,ready,net,fold))
    physical = pd.concat(evidence,ignore_index=True)
    physical.to_csv(OUT/"by_window.csv.gz",index=False,compression=GZIP)
    summary = physical.drop(columns=["group","boundary","fold"]).groupby(["scope","rate","file"]).mean()
    table = summary.groupby(level=["scope","rate"]).mean().reset_index()
    table.to_csv(OUT/"summary.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),fit=sha_file(train/"receipt.json"),
                 same_weights=True,amplitude_calibration_diagnostic=True,new_native_denoises=0,
                 new_confirmation_opened=0)
    print(table.round(6).to_string(index=False))


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
