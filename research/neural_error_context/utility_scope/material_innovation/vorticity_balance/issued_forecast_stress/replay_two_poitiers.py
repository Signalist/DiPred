"""Score frozen two-expert predictions on the previously used Poitiers facility."""

from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import CACHE, sha_file, write
from analyze_alignment import render
from episode_model import build_inputs
from fit_coverage import records
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_pair_state import ROOT as PRIOR, observed_motion
from fit_two_forecasts import ROOT, ARMS, restore
from fit_zero_native_pair import strict_inputs
from issue_pair_state import PairIssuer
from issue_source_anchors import reference_batch
from poitiers_panel import VELOCITY_RATIO
from replay_hidden_poitiers import ARCHIVE, OUT as HIDDEN, capture, get_observed
from replay_stress_poitiers import REFS
from response_reliability import ResponseInputs
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_components import checked
from score_external import GZIP
from train_prefix import configure
from two_forecast_operator import predict_two, profile_for_two


@torch.inference_mode()
def issue(raw, key, source, frame, out):
    bundle = ROOT / "42_960"
    models = read_json(bundle / "receipt.json")
    engine = PairIssuer(0, 42, "measured", "pair_mse", 960)
    x = raw["x"].cuda().contiguous()
    native = raw["shared"]["native"].to(x) * VELOCITY_RATIO
    history = torch.stack([p["strict_full"] for p in raw["predictions"].values()]).mean(0).to(x) * VELOCITY_RATIO
    direct = raw["shared"]["strong_state_history"].to(x) * VELOCITY_RATIO
    center = torch.cat([
        reference_batch(q, 2, b, h, v, [engine.pure])[0][:, 0]
        for q, b, h, v in zip(x.split(8), native.split(8), history.split(8), direct.split(8))
    ]).to(x)
    packet = tuple(frame[k].to(x) for k in ("clean", "hidden"))
    p = engine.bind(x, 2, (native, history, center), pd.DataFrame(raw["rows"]).assign(rate=2))
    selected = engine.field(p, packet).to(x)
    rates = x.new_full((len(x),), 2)
    features = strict_inputs(x, history, rates, engine.proxy)
    pure = PRIOR / "strict_zero_native" / "0" / "pair_mse"
    from fit_forecast_stress import direct as predict_direct
    from fit_pair_state import load

    history_point = predict_direct(load(pure, 960), features)
    real = ResponseInputs.from_episode(build_inputs(x, rates, selected, native, history_point, packet[0], engine.proxy))
    z = profile_for_two(real, x, rates, selected, history_point, native)
    k = checked(bundle, "source_lead_weights.csv").query("fold==0 and rate==2").sort_values("lead")
    assert k.lead.tolist() == list(range(1, 21))
    w = x.new_tensor(k.weight.to_numpy()).clamp(0, 1)[None, None, :, None, None]
    fields = dict(native_neural=selected, history_neural=history_point, average=z.anchor,
                  source_lead_blend=selected + w * (history_point - selected))
    learned = {}
    for method in ARMS:
        location = bundle / "0" / method
        assert sha_file(location / "receipt.json") == models["fits"][f"0/{method}"]
        net = restore(location, 960)
        learned[method] = sha_file(location / "step960.pt")
        features = observed_motion(p, slice(None), z) if method == "motion_mix" else z
        fields[method] = predict_two(net, features, history_point - selected, method)[0]
    data = {key: val.cpu() / VELOCITY_RATIO for key, val in fields.items()}
    cache = CACHE / f"{key}-two-neural-forecasts-42.pt"
    temporary = cache.with_suffix(".partial")
    torch.save(data, temporary)
    temporary.replace(cache)
    write(out / "issue.json", dict(code=sha_file(__file__), source=source, weights=learned,
                                   history_expert=sha_file(pure / "step960.pt"),
                                   native_expert=engine.forecast_weights, tensor=sha_file(cache),
                                   forecast_cache=cache.name, windows=len(x), actual_dt_s=.10,
                                   source_equivalent_dt_s=.04, future_labels_read=0, fold=0, seed=42))
    return data


def run():
    raw, key, source = get_observed()
    assert (HIDDEN / "capture.json").is_file()
    packet = capture(raw, key, source)
    out = ROOT / "facility" / "poitiers"
    out.mkdir(exist_ok=True, parents=True)
    fields = issue(raw, key, source, packet, out)
    target = ARCHIVE / "target.json"
    proof = read_json(target)
    label = CACHE / f"{key}-labels.pt"
    assert sha_file(label) == proof["labels"] and proof["issue"] == source
    assert not any(row["excluded_content"] for row in proof["target_ledger"])
    y = torch.load(label, map_location="cpu", weights_only=True)
    panel = SimpleNamespace(rows=raw["rows"], target=y["y"], mask=y["mask"])
    raw_leads = [dict(row, scope="poitiers_previously_used") for k, f in fields.items()
                 for row in records(panel, f, "poitiers_measured", k, 0, 42)]
    refs = checked(PRIOR / "facility" / "measured", "physical_leads.csv.gz")
    data = pd.concat((with_columns(pd.DataFrame(raw_leads)), refs[refs.arm.isin((*REFS, "pair_aligned"))]),
                     ignore_index=True)
    keys = ["file", "origin", "arm", "seed"]
    assert not data.duplicated(keys + ["lead"]).any() and data.groupby(keys).lead.nunique().eq(20).all()
    data.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    scores = []
    for metric in ("mse", "first", "early5", "late5", "dynamic", "mean_field", "lag1", "lag4"):
        v = data.groupby(["group", "file", "arm"])[metric].mean().unstack()
        for a in ("average", "source_lead_blend", *ARMS):
            for b in sorted(set(v) - {a}):
                scores.append(dict(arm=a, reference=b, metric=metric, **boot(v[[a, b]], gain)))
    results = pd.DataFrame(scores)
    results.to_csv(out / "paired.csv", index=False)
    names = dict(native="Native DiPred", simple_refit="SimpleRes", native_neural="Native-informed point",
                 history_neural="History-only point", average="Equal blend", source_lead_blend="Source-fitted blend",
                 signed_mix="Conditional local and orthogonal", joint_by_rate_lead="Strong learned combination")
    shown = data[data.arm.isin(names)].groupby(["file", "arm", "lead"]).mse.mean()
    curves = shown.groupby(level=[1, 2]).mean().unstack("arm")
    assert curves.index.tolist() == list(range(1, 21))
    render(curves, names, out / "poitiers")
    curves.to_csv(out / "curves.csv")
    save_receipt(out, "receipt.json", code=sha_file(__file__), target=sha_file(target),
                 cached_native=sha_file(HIDDEN / "capture.json"), new_native_denoises=0, new_confirmation_opened=0)
    print(results.query("metric=='mse' and arm in ['signed_mix', 'source_lead_blend']")[
        ["arm", "reference", "effect_pct", "file_lo", "file_hi"]
    ].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
