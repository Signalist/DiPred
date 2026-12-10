"""Compare predicted and hindsight phase coefficients without changing any issued model."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_pairs import AUX, auxiliary
from fit_phase_error import OUT as FITS, ROOT, load
from hidden_cache import HiddenArchive
from intersection import patches
from phase_direction_model import ARMS, predict, prepare
from ridge_data import FOLDS
from score_external import GZIP
from train_prefix import configure

OUT = ROOT/"coefficient_diagnostic"


@torch.inference_mode()
def characterize(item, p, y, phase, arm):
    direction = item.rotated if arm == "phase_rotated" else item.direction
    radius = item.norm.squeeze(-1)
    keep = radius > 1e-8
    full_phase = (patches(phase).double()*direction).sum(-1)
    target = (patches(y-p).double()*direction).sum(-1)
    safe = radius.clamp_min(1e-8)
    estimated = torch.where(keep, full_phase/safe, 0)
    desired = torch.where(keep, target/safe, 0)
    assert estimated.abs().amax() <= .500001
    bounded = desired.clamp(-.5, .5)
    w = radius.square()
    local = (
        w, w*estimated.square(), w*bounded.square(), w*estimated*bounded,
        w*(estimated-bounded).square(), w*(estimated.abs()>=.45),
        w*(desired.abs()>=.45), w*(estimated.sign()==bounded.sign()),
        w*(estimated>.05), w*(estimated<-.05),
    )
    return torch.stack([v.sum(1) for v in local], dim=-1).cpu().numpy()


def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    schedule, basis, experts, auxiliaries = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    source = FITS/"42"
    results = verify(source)
    OUT.mkdir(exist_ok=True)
    fields = ("energy_weight", "learned_squares", "oracle_squares", "dot", "coefficient_error",
              "learned_saturated", "oracle_saturated", "sign_agreement", "positive", "negative")
    raw = []
    for fold in range(len(FOLDS)):
        _, _, _, items = batches(bank, archive, fold, schedule, basis, experts)
        prefix = auxiliary(fold, auxiliaries)
        models = {}
        for arm in ARMS[:3]:
            path = source/str(fold)/arm
            assert sha_file(path/"receipt.json") == results["fits"][f"{fold}/{arm}"]
            models[arm] = load(path, 480)
        for panel, data, p in items:
            info = prepare(data, p, panel.data["x"], prefix)
            for arm, model in models.items():
                _, _, local = predict(model, info, arm)
                weights = characterize(info, p, panel.data["y"], local, arm)
                roster = panel.data["rows"][["group", "file", "rate", "boundary"]]
                facts = roster.loc[roster.index.repeat(20)].reset_index(drop=True)
                facts[list(fields)] = weights.reshape(-1, len(fields))
                facts["lead"] = np.tile(np.arange(1, 21), len(roster))
                raw.append(facts.assign(scope=panel.scope, fold=fold, arm=arm))
        print(f"fold {fold} coefficient check complete", flush=True)
    details = pd.concat(raw, ignore_index=True)
    details.to_csv(OUT/"per_window.csv.gz", index=False, compression=GZIP)
    group = ["scope", "rate", "arm"]
    tables = []
    for name, frame in (("full", details), ("first", details[details.lead.eq(1)]),
                        ("late5", details[details.lead.ge(16)])):
        summed = frame.groupby(group+["file"])[list(fields)].sum()
        weights = summed.energy_weight
        scaled = summed.assign(
            estimated_rms=(summed.learned_squares/weights)**.5,
            oracle_rms=(summed.oracle_squares/weights)**.5,
            agreement=summed.sign_agreement/weights,
            learned_bound=summed.learned_saturated/weights,
            oracle_bound=summed.oracle_saturated/weights,
            coefficient_cosine=summed["dot"]/(summed.learned_squares*summed.oracle_squares)**.5,
        )
        tables.append(scaled.groupby(level=group).mean().assign(region=name))
    report = pd.concat(tables).reset_index()
    report.to_csv(OUT/"summary.csv", index=False)
    save_receipt(OUT, "receipt.json", code=sha_file(Path(__file__)), fits=sha_file(source/"receipt.json"),
                 truth_assisted_diagnostic=True, new_native_denoises=0, new_confirmation_opened=0)
    print(report.query("scope=='measured_original' and region=='full'")[
        ["rate", "arm", "estimated_rms", "oracle_rms", "agreement", "learned_bound", "oracle_bound",
         "coefficient_cosine"]].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
