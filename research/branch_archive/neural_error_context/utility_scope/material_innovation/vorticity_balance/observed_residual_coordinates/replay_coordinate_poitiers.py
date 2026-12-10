"""Use frozen coordinate models on the previously used Poitiers facility."""

from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import CACHE, sha_file, write
from analyze_alignment import render
from fit_coverage import records
from fit_horizon_state import save_receipt
from fit_joint_risk import ROOT as PRIOR
from fit_measured_scope import with_columns
from fit_residual_coordinates import ROOT
from issue_observed_coordinates import MODES, ObservedCoordinateIssuer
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
def issue(raw, tag, identity, frame, out):
    engine = ObservedCoordinateIssuer(0, 42, "coordinate", "observed_coords", 960, 960)
    x = raw["x"].cuda().contiguous()
    b = raw["shared"]["native"].to(x) * VELOCITY_RATIO
    h = torch.stack([p["strict_full"] for p in raw["predictions"].values()]).mean(0).to(x) * VELOCITY_RATIO
    u = raw["shared"]["strong_state_history"].to(x) * VELOCITY_RATIO
    c = torch.cat([
        reference_batch(q, 2, a, z, v, [engine.pure])[0][:, 0]
        for q, a, z, v in zip(x.split(8), b.split(8), h.split(8), u.split(8))
    ]).to(x)
    packet = tuple(frame[k].to(x) for k in ("clean", "hidden"))
    panel = engine.bind(x, 2, (b, h, c), pd.DataFrame(raw["rows"]).assign(rate=2))
    prepared = engine.prepare_bundle(panel, packet)
    result = dict(source_inverse=prepared.anchor.cpu())
    for family, choices in MODES.items():
        budget = 960 if family == "coordinate" else 480
        for arm in choices:
            engine.select(family, arm, budget, budget)
            result[arm] = (prepared.anchor + engine.respond(prepared)).cpu()
    fields = {k: v / VELOCITY_RATIO for k, v in result.items()}
    store = CACHE / f"{tag}-observed-residual-coordinates-42.pt"
    pending = store.with_suffix(".partial")
    torch.save(fields, pending)
    pending.replace(store)
    write(out / "issue.json", dict(code=sha_file(__file__), source=identity, forecaster=engine.forecast_weights,
                                   forecast_cache=store.name, tensor=sha_file(store), windows=len(x),
                                   actual_dt_s=.10, source_equivalent_dt_s=.04, future_labels_read=0,
                                   fold=0, seed=42))
    return fields


def run():
    raw, tag, identity = get_observed()
    assert (HIDDEN / "capture.json").is_file()
    archived = capture(raw, tag, identity)
    out = ROOT / "facility/poitiers"
    out.mkdir(exist_ok=True, parents=True)
    fields = issue(raw, tag, identity, archived, out)
    target = ARCHIVE / "target.json"
    proof = read_json(target)
    labels = CACHE / f"{tag}-labels.pt"
    assert sha_file(labels) == proof["labels"] and proof["issue"] == identity
    assert not any(r["excluded_content"] for r in proof["target_ledger"])
    gt = torch.load(labels, map_location="cpu", weights_only=True)
    panel = SimpleNamespace(rows=raw["rows"], target=gt["y"], mask=gt["mask"])
    leads = [dict(r, scope="poitiers_previously_used") for k, p in fields.items()
             for r in records(panel, p, "poitiers_measured", k, 0, 42)]
    before = checked(PRIOR / "facility/poitiers", "physical_leads.csv.gz")
    baselines = (*REFS, "average", "source_lead_blend", "joint_signed", "native_neural", "history_neural", "pair_aligned")
    data = pd.concat((with_columns(pd.DataFrame(leads)), before[before.arm.isin(baselines)]), ignore_index=True)
    ids = ["file", "origin", "seed", "arm"]
    assert not data.duplicated(ids+["lead"]).any() and data.groupby(ids).lead.nunique().eq(20).all()
    data.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    comparisons = []
    for metric in ("mse", "first", "early5", "late5", "mean_field", "dynamic", "lag1", "lag4"):
        q = data.groupby(["group", "file", "arm"])[metric].mean().unstack()
        for a in ("observed_coords", "forward_state", "observed_orbit"):
            for b in sorted(set(q) - {a}):
                comparisons.append(dict(arm=a, reference=b, metric=metric, **boot(q[[a,b]], gain)))
    table = pd.DataFrame(comparisons)
    table.to_csv(out / "paired.csv", index=False)
    names = dict(native="Native DiPred", simple_refit="SimpleRes", source_inverse="Frozen inverse MSE",
                 observed_coords="Observed coordinates", forward_state="State transport",
                 observed_orbit="Coordinate average", joint_by_rate_lead="Strong learned combination")
    frame = data[data.arm.isin(names)].groupby(["file", "arm", "lead"]).mse.mean()
    curves = frame.groupby(level=[1, 2]).mean().unstack("arm")
    assert curves.index.tolist() == list(range(1, 21))
    render(curves, names, out / "poitiers")
    curves.to_csv(out / "curves.csv")
    save_receipt(out, "receipt.json", code=sha_file(__file__), dataset=sha_file(target),
                 cached_native=sha_file(HIDDEN / "capture.json"), new_native_denoises=0, new_confirmation_opened=0)
    tests = table.query("metric=='mse' and reference in ['source_inverse','joint_by_rate_lead','world_coords','world_orbit','fixed_state']")
    print(tests[["arm", "reference", "effect_pct", "file_lo", "file_hi"]].round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
