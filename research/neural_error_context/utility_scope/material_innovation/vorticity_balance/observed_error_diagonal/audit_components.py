"""Separate forecast-span improvement and true-target amplitude headroom offline."""

from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file
from audit_free_increments import diagnostics
from data_band import MatchedWindows
from diagonal_model import ARMS, predict, prepare
from fit_diagonal_correction import AUX, ROOT, SHELF, aux, load
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_predictor_span import project
from fit_source_risk import OUT as RISK
from hidden_cache import HiddenArchive
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "component_diagnostics"


def scale(error, vector, axes):
    inner = (error*vector).sum(axes, keepdim=True)
    strength = vector.square().sum(axes, keepdim=True)
    return (inner/strength.clamp_min(1e-14)).clamp(0, 2)


def measure(source, p, y, delta, d1, d2):
    double = lambda a: a.double()
    r, v = double(y-p), double(delta)
    free = project(v, double(d1), double(d2))
    inside = v-free
    axes, per_frame = (1, 2, 3, 4), (1, 3, 4)
    power = lambda z: z.square().mean(axes)
    torch.testing.assert_close(power(free)+power(inside), power(v), rtol=3e-5, atol=1e-9)
    center = v.mean(2, keepdim=True)
    drift = v-center
    drift_error = r-r.mean(2, keepdim=True)
    fields = {
        f"{source}_full": v,
        f"{source}_span": inside,
        f"{source}_orthogonal": free,
        f"{source}_oracle_window": v*scale(r, v, axes),
        f"{source}_oracle_frame": v*scale(r, v, per_frame),
        f"{source}_oracle_dyn_mean": center*scale(r, center.expand_as(r), axes)+drift*scale(drift_error, drift, axes),
    }
    return {name: value.to(delta) for name, value in fields.items()}


@torch.inference_mode()
def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, study, experts, auxiliary = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    raw, terms = [], []
    OUT.mkdir(exist_ok=True)
    original = SHELF / "42"
    stores = (original, RISK)
    histories = [verify(x) for x in stores]
    for fold in range(len(FOLDS)):
        _, _, _, held = batches(bank, archive, fold, coverage, study, experts)
        model = aux(fold, auxiliary)
        arms = []
        for j, label in ((0, "mixed_signed"), (0, "mixed_disagreement"), (1, "fractional"), (1, "measured")):
            arm = ARMS[3] if label == "mixed_disagreement" else ARMS[0]
            saved = arm if j == 0 else f"{label}_{arm}"
            key = f"{fold}/{saved}"
            loc = stores[j] / key
            assert sha_file(loc / "receipt.json") == histories[j]["fits"][key]
            arms.append((arm, label, load(loc, 480)))
        for panel, item, p in held:
            packet = prepare(item, model)
            y = panel.data["y"]
            data = item.base.fine.data
            d1, d2 = data.direction, data.native-data.centers[:, 1]
            records(raw, panel, fold, "issued", 0, 42, p.cpu())
            for mode, label, predictor in arms:
                _, d = predict(predictor, packet, mode)
                parts = measure(label, p, y, d, d1, d2)
                for name, component in parts.items():
                    records(raw, panel, fold, name, 480, 42, (p+component).cpu())
                    diagnostics(terms, panel, name, fold, y-p, component)
    curve = with_columns(pd.DataFrame(raw))
    curve.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    energy = pd.concat(terms, ignore_index=True)
    energy.to_csv(OUT / "signed_leads.csv.gz", index=False, compression=GZIP)
    cols = ["reference_mse", "twice_alignment", "action_energy", "corrected_mse"]
    energy.groupby(["scope", "rate", "arm", "file"])[cols].mean().groupby(level=[0, 1, 2]).mean().to_csv(
        OUT / "signed_utility.csv")
    pairs = [(m, "issued") for m in sorted(set(curve.arm)-{"issued"})]
    paired = fit_scores(curve, pairs, [480])
    paired.to_csv(OUT / "paired.csv", index=False)
    save_receipt(OUT, "receipt.json", code=sha_file(Path(__file__)), protocol=sha_file(ROOT / "ATTRIBUTION.md"),
                 sources={str(x.relative_to(ROOT)): sha_file(x / "receipt.json") for x in stores},
                 truth_assisted=True, new_native_denoises=0, new_confirmation_opened=0)
    display = paired.query("view=='full' and rate==0 and metric=='mse'")
    print(display[["scope", "arm", "effect_pct", "group_lo", "group_hi"]].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
