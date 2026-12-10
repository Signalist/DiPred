"""Replay frozen residual heads on the older used Poitiers experiment without new native sampling."""

from types import SimpleNamespace

import pandas as pd
from PIL import Image
import torch

from acquire_poitiers import CACHE, sha_file
from analyze_alignment import render
from fit_coverage import records
from fit_horizon_state import OUT as HORIZON, ROOT, fixed_forecast, predict, restore, save_receipt
from fit_initial_seed import OUT as SEED_MODELS, prediction as predict_first, restore as restore_first
from fit_innovation_state import OUT as INNOV, predict as predict_innov, restore as restore_innov
from fit_measured_scope import SEEDS, format_inputs, with_columns
from fit_middle_coverage import OUT as SOURCE_DIRECT
import fit_operator
from frame_reference import predict as predict_coeff
from horizon_state import features
from initial_seed import features as seed_features
from innovation_state import features as innovation_features
from matched_reference import OUT as REF, fixed_pairs
from poitiers_panel import VELOCITY_RATIO
from regime_data import HISTORY
from replay_activity import build_features
from replay_poitiers import ARCHIVE, FOLD
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "poitiers"
NAMES = {"native": "Native DiPred", "simple_refit": "SimpleRes", "ordinary_ridge": "Ordinary ridge",
         "fixed_motion": "Frozen direct", "seed_only": "First correction", "physical_seed": "Physical lead state",
         "joint_by_rate_lead": "Source joint fit", "integrate_signed": "Signed error differences"}


def model(root, fold, arm, read):
    rel = f"{fold}/{arm}"
    folder = root / rel
    assert sha_file(folder / "receipt.json") == read_json(root / "receipt.json")["fits"][rel]
    return read(folder, 480)


@torch.inference_mode()
def run():
    configure()
    OUT.mkdir(exist_ok=True)
    issued, register = ARCHIVE / "issue.json", ARCHIVE / "registration.json"
    issue = read_json(issued)
    tag = sha_file(register)[:20]
    forecast_cache = CACHE / f"{tag}-issued.pt"
    assert sha_file(forecast_cache) == issue["issued_tensor"] and not issue["labels_read"]
    raw = torch.load(forecast_cache, map_location="cpu", weights_only=False)
    assert "y" not in raw
    known, rates = build_features(raw)
    x = raw["x"].cuda().contiguous()
    known["refs"] = {
        "native": raw["shared"]["native"].cuda() * VELOCITY_RATIO,
        HISTORY: torch.stack([raw["predictions"][str(s)]["strict_full"] for s in SEEDS]).mean(0).cuda() * VELOCITY_RATIO,
    }
    direct_net = model(SOURCE_DIRECT, FOLD, "mixed_direct_motion", fit_operator.restore)
    direct = fit_operator.predict(direct_net, format_inputs(known, "motion"), list(range(len(x))), "solve_aligned").cuda()
    first_net = model(SEED_MODELS / "42", FOLD, "seed_signed", restore_first)
    first = predict_first(first_net, seed_features(known, x, direct, 27890 + FOLD), "seed_signed").cuda()
    point = fixed_forecast(direct, first).cpu()
    h_input = features(known, x, first, direct, rates)
    i_input = innovation_features(known, x, first, direct, rates, 5344 + FOLD)
    entries = [(42, name, raw["shared"][name]) for name in ("native", "simple_refit", "ordinary_ridge")]
    entries += [(42, "fixed_motion", direct.cpu() / VELOCITY_RATIO), (42, "seed_only", point / VELOCITY_RATIO)]
    for seed in SEEDS:
        for arm in ("physical_seed", "index_seed"):
            net = model(HORIZON / str(seed), FOLD, arm, restore)
            path = point + predict(net, h_input, arm)
            entries.append((seed, arm, path / VELOCITY_RATIO))
    for arm in ("integrate_signed", "parallel_signed", "integrate_misaligned", "integrate_motion"):
        net = model(INNOV, FOLD, arm, restore_innov)
        entries.append((42, arm, (point + predict_innov(net, i_input, arm)) / VELOCITY_RATIO))
    p = REF / "weights.json"
    assert sha_file(p) == read_json(REF / "receipt.json")["products"][p.name]
    fitted = next(row["coeff"] for row in read_json(p) if row["fold"] == FOLD and row["arm"] == "joint_by_rate_lead")
    joint = direct + predict_coeff(fixed_pairs(h_input[0], first), direct.new_tensor(fitted), rates)
    joint[:, :, 0] = point[:, :, 0].cuda()
    entries.append((42, "joint_by_rate_lead", joint.cpu() / VELOCITY_RATIO))

    # Only after every prediction is available, read the already-used separate truth archive.
    label_receipt = ARCHIVE / "target.json"
    known_future = read_json(label_receipt)
    label_file = CACHE / f"{tag}-labels.pt"
    assert known_future["labels"] == sha_file(label_file) and known_future["issue"] == sha_file(issued)
    assert all(not mark["excluded_content"] for mark in known_future["target_ledger"])
    y = torch.load(label_file, map_location="cpu", weights_only=True)
    target = SimpleNamespace(rows=raw["rows"], target=y["y"], mask=y["mask"])
    rows = [dict(row, scope="poitiers_previously_used") for seed, arm, v in entries
            for row in records(target, v, "poitiers_measured", arm, 0, seed)]
    data = with_columns(pd.DataFrame(rows))
    assert data.groupby(["file", "origin", "arm", "seed"]).lead.nunique().eq(20).all()
    data.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    table, absolute = [], []
    pairs = [(a, b) for a in ("physical_seed", "index_seed", "integrate_signed", "joint_by_rate_lead")
             for b in ("native", "simple_refit", "ordinary_ridge", "fixed_motion", "seed_only", "joint_by_rate_lead",
                       "parallel_signed") if a != b]
    for metric in ("mse", "first", "early5", "late5", "dynamic", "lag1", "lag4", "mean_field"):
        p = data.groupby(["group", "file", "arm"])[metric].mean().unstack("arm")
        absolute.extend(dict(metric=metric, arm=key, mse=value) for key, value in p.mean().items())
        for a, b in pairs:
            table.append(dict(arm=a, reference=b, metric=metric, **boot(p[[a, b]], gain)))
    result = pd.DataFrame(table)
    result.to_csv(OUT / "paired.csv", index=False)
    pd.DataFrame(absolute).to_csv(OUT / "absolute.csv", index=False)
    q = data[data.arm.isin(NAMES)].groupby(["file", "arm", "lead"]).mse.mean()
    curves = q.groupby(level=["arm", "lead"]).mean().unstack("arm")
    assert curves.index.tolist() == list(range(1, 21))
    curves.to_csv(OUT / "curves.csv")
    render(curves, NAMES, OUT / "poitiers")
    assert all(Image.open(p).size == (1500, 600) for p in OUT.glob("*.png"))
    save_receipt(OUT, "receipt.json", code=sha_file(__file__), issued=sha_file(issued), targets=sha_file(label_receipt),
                 windows=len(raw["rows"]), original_files=len({r["file"] for r in raw["rows"]}), new_native_denoises=0,
                 model_dt_s=.04, actual_dt_s=.10, new_confirmation_opened=0, score_source="prior-used Poitiers")


if __name__ == "__main__":
    run()
