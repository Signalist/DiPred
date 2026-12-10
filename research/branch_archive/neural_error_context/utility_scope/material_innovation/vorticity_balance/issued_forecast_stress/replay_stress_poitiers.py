"""Test frozen forecast responses on the already-used Poitiers PIV facility."""

from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import CACHE, sha_file, write
from analyze_alignment import render
from fit_coverage import records
from fit_forecast_stress import ARMS, ROOT
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_pair_state import ROOT as PRIOR, load
from issue_forecast_stress import StressIssuer
from issue_source_anchors import reference_batch
from poitiers_panel import VELOCITY_RATIO
from replay_hidden_poitiers import ARCHIVE, OUT as HIDDEN, capture, get_observed
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_components import checked
from score_external import GZIP
from train_prefix import configure

REFS = ("native", "simple_refit", "fixed_motion", "ordinary_ridge", "joint_by_rate_lead", "recurrent_seed_960")


@torch.inference_mode()
def issue(raw, tag, identity, frame, out):
    location = ROOT / "fits" / "measured_42_960"
    fitted = read_json(location / "receipt.json")
    engine = StressIssuer(0, 42, "measured", "matched", 960)
    x = raw["x"].cuda().contiguous()
    b = raw["shared"]["native"].to(x) * VELOCITY_RATIO
    h = torch.stack([m["strict_full"] for m in raw["predictions"].values()]).mean(0).to(x) * VELOCITY_RATIO
    u = raw["shared"]["strong_state_history"].to(x) * VELOCITY_RATIO
    c = torch.cat([
        reference_batch(q, 2, v, w, z, [engine.pure])[0][:, 0]
        for q, v, w, z in zip(x.split(8), b.split(8), h.split(8), u.split(8))
    ]).to(x)
    panel = engine.bind(x, 2, (b, h, c), pd.DataFrame(raw["rows"]).assign(rate=2))
    packet = tuple(frame[key].to(x) for key in ("clean", "hidden"))
    profiles = engine.profile(panel, packet)
    fields = {"frozen_direct": profiles.anchor.cpu() / VELOCITY_RATIO}
    for arm in ARMS:
        path = location / "0" / arm
        assert sha_file(path / "receipt.json") == fitted["fits"][f"0/{arm}"]
        engine.response = load(path, 960)
        engine.forecast_weights[arm] = sha_file(path / "step960.pt")
        fields[arm] = engine.respond(panel, profiles, arm) / VELOCITY_RATIO
        if arm == "matched":
            fields["matched_query_replaced"] = engine.respond(panel, profiles, "matched_query_replaced") / VELOCITY_RATIO

    cache = CACHE / f"{tag}-issued-forecast-stress-42.pt"
    temp = cache.with_suffix(".partial")
    torch.save(fields, temp)
    temp.replace(cache)
    write(out / "issue.json", dict(code=sha_file(__file__), source=identity, model=engine.forecast_weights,
                                   weights=sha_file(location / "receipt.json"), tensor=sha_file(cache),
                                   forecast_cache=cache.name, windows=len(x), actual_dt_s=.10,
                                   source_equivalent_dt_s=.04, fold=0, seed=42, future_labels_read=0))
    return fields


def run():
    raw, tag, identity = get_observed()
    assert (HIDDEN / "capture.json").is_file()
    hidden = capture(raw, tag, identity)
    out = ROOT / "facility" / "poitiers"
    out.mkdir(exist_ok=True, parents=True)
    fields = issue(raw, tag, identity, hidden, out)
    target = ARCHIVE / "target.json"
    proof = read_json(target)
    labels = CACHE / f"{tag}-labels.pt"
    assert sha_file(labels) == proof["labels"] and proof["issue"] == identity
    assert not any(r["excluded_content"] for r in proof["target_ledger"])
    truth = torch.load(labels, map_location="cpu", weights_only=True)
    actual = SimpleNamespace(rows=raw["rows"], target=truth["y"], mask=truth["mask"])
    rows = [dict(r, scope="poitiers_previously_used") for name, y in fields.items()
            for r in records(actual, y, "poitiers_measured", name, 0, 42)]
    prior = checked(PRIOR / "facility" / "measured", "physical_leads.csv.gz")
    reference = prior[prior.arm.isin((*REFS, "pair_aligned"))]
    data = pd.concat((with_columns(pd.DataFrame(rows)), reference), ignore_index=True)
    key = ["seed", "file", "origin", "arm"]
    assert not data.duplicated(key + ["lead"]).any() and data.groupby(key).lead.nunique().eq(20).all()
    data.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    scores = []
    for metric in ("mse", "first", "early5", "late5", "dynamic", "mean_field", "lag1", "lag4"):
        a = data.groupby(["group", "file", "arm"])[metric].mean().unstack()
        for k in ("clean", "matched", "shifted"):
            for ref in sorted(set(a) - {k}):
                scores.append(dict(arm=k, reference=ref, metric=metric, **boot(a[[k, ref]], gain)))
    result = pd.DataFrame(scores)
    result.to_csv(out / "paired.csv", index=False)
    labels = dict(native="Native", simple_refit="SimpleRes", frozen_direct="Fixed strong direct",
                  matched="Paired-clock fit", clean="Clean fit", shifted="Equal-energy spatial control",
                  joint_by_rate_lead="Strong learned combination")
    display = data[data.arm.isin(labels)].groupby(["file", "arm", "lead"]).mse.mean()
    table = display.groupby(level=[1, 2]).mean().unstack("arm")
    assert table.index.tolist() == list(range(1, 21))
    render(table, labels, out / "poitiers")
    table.to_csv(out / "curves.csv")
    save_receipt(out, "receipt.json", code=sha_file(__file__), targets=sha_file(target),
                 cached_native=sha_file(HIDDEN / "capture.json"), new_native_denoises=0, new_confirmation_opened=0)
    print(result.query("arm=='matched' and metric=='mse'")[["reference", "effect_pct", "file_lo", "file_hi"]]
          .round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
