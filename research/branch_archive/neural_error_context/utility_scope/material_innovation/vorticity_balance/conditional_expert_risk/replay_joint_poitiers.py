"""Run frozen conditional-risk scoring on Poitiers development originals."""

from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import CACHE, sha_file, write
from analyze_alignment import render
from expert_risk import ARMS, predict
from fit_coverage import records
from fit_horizon_state import save_receipt
from fit_joint_risk import DUAL, ROOT
from fit_measured_scope import with_columns
from issue_joint_risk import JointRiskIssuer
from issue_source_anchors import reference_batch
from poitiers_panel import VELOCITY_RATIO
from replay_hidden_poitiers import ARCHIVE, OUT as HIDDEN, capture, get_observed
from replay_stress_poitiers import REFS
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_components import checked
from score_external import GZIP
from train_prefix import configure


@torch.inference_mode()
def issue(raw, tag, identity, archive, out):
    engine = JointRiskIssuer(0, 42, "joint_signed", 960)
    x = raw["x"].cuda().contiguous()
    b = raw["shared"]["native"].to(x) * VELOCITY_RATIO
    h = torch.stack([p["strict_full"] for p in raw["predictions"].values()]).mean(0).to(x) * VELOCITY_RATIO
    u = raw["shared"]["strong_state_history"].to(x) * VELOCITY_RATIO
    c = torch.cat([
        reference_batch(q, 2, a, z, v, [engine.pure])[0][:, 0]
        for q, a, z, v in zip(x.split(8), b.split(8), h.split(8), u.split(8))
    ]).to(x)
    fields = tuple(archive[k].to(x) for k in ("clean", "hidden"))
    panel = engine.bind(x, 2, (b, h, c), pd.DataFrame(raw["rows"]).assign(rate=2))
    pack = engine.pack(panel, fields)
    result = dict(source_lead_blend=pack.anchor.cpu(), source_inverse=engine.alternative(panel, pack),
                  zero_covariance_at_issue=engine.remove_covariance(pack))
    for method in ARMS:
        engine.select(method, 960)
        result[method] = predict(engine.model, pack, method)[0].cpu()
    predictions = {k: v / VELOCITY_RATIO for k, v in result.items()}
    cache = CACHE / f"{tag}-conditional-expert-risk-42.pt"
    pending = cache.with_suffix(".partial")
    torch.save(predictions, pending)
    pending.replace(cache)
    write(out / "issue.json", dict(code=sha_file(__file__), source=identity, forecaster=engine.forecast_weights,
                                   tensor=sha_file(cache), prediction_cache=cache.name, fold=0, seed=42,
                                   windows=len(x), actual_dt_s=.10, equivalent_source_dt_s=.04,
                                   future_labels_read=0))
    return predictions


def run():
    raw, tag, identity = get_observed()
    assert (HIDDEN / "capture.json").is_file()
    archived = capture(raw, tag, identity)
    out = ROOT / "facility/poitiers"
    out.mkdir(exist_ok=True, parents=True)
    prediction = issue(raw, tag, identity, archived, out)
    asset = ARCHIVE / "target.json"
    license = read_json(asset)
    label = CACHE / f"{tag}-labels.pt"
    assert sha_file(label) == license["labels"] and license["issue"] == identity
    assert not any(tag["excluded_content"] for tag in license["target_ledger"])
    y = torch.load(label, map_location="cpu", weights_only=True)
    frame = SimpleNamespace(rows=raw["rows"], target=y["y"], mask=y["mask"])
    items = [dict(r, scope="poitiers_previously_used") for k, f in prediction.items()
             for r in records(frame, f, "poitiers_measured", k, 0, 42)]
    prior = checked(DUAL / "facility" / "poitiers", "physical_leads.csv.gz")
    alternate = (*REFS, "history_neural", "native_neural", "average", "signed_mix", "pair_aligned")
    data = pd.concat((with_columns(pd.DataFrame(items)), prior[prior.arm.isin(alternate)]), ignore_index=True)
    dims = ["file", "origin", "arm", "seed"]
    assert not data.duplicated(dims + ["lead"]).any() and data.groupby(dims).lead.nunique().eq(20).all()
    data.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    pairs = []
    for metric in ("mse", "first", "early5", "late5", "mean_field", "dynamic", "lag1", "lag4"):
        table = data.groupby(["group", "file", "arm"])[metric].mean().unstack()
        for p in ("joint_signed", "source_inverse", "zero_covariance_at_issue"):
            for b in sorted(set(table) - {p}):
                pairs.append(dict(arm=p, reference=b, metric=metric, **boot(table[[p, b]], gain)))
    values = pd.DataFrame(pairs)
    values.to_csv(out / "paired.csv", index=False)
    names = dict(native="Native DiPred", simple_refit="SimpleRes", average="Equal expert average",
                 joint_signed="Conditional moments", source_inverse="Source inverse MSE",
                 zero_covariance_at_issue="Covariance removed", joint_by_rate_lead="Strong learned combination")
    display = data[data.arm.isin(names)].groupby(["file", "arm", "lead"]).mse.mean()
    curve = display.groupby(level=[1, 2]).mean().unstack("arm")
    assert curve.index.tolist() == list(range(1, 21))
    render(curve, names, out / "poitiers")
    curve.to_csv(out / "curves.csv")
    save_receipt(out, "receipt.json", code=sha_file(__file__), targets=sha_file(asset),
                 cached_native=sha_file(HIDDEN / "capture.json"), old_reference=sha_file(DUAL / "facility" / "poitiers"
                                                                                       / "receipt.json"),
                 new_native_denoises=0, new_confirmation_opened=0)
    print(values.query("arm=='joint_signed' and metric=='mse'")[["reference", "effect_pct", "file_lo", "file_hi"]]
          .round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
