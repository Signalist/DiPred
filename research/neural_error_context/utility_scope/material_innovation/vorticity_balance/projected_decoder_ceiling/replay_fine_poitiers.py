"""Issue frozen grid variants before replaying the previously used Poitiers labels."""

from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import CACHE, sha_file, write
from analyze_alignment import render
from fine_query import ARMS
from fit_coverage import records
from fit_horizon_state import save_receipt
from fit_joint_risk import ROOT as PRIOR
from fit_measured_scope import with_columns
from issue_fine_query import FineQueryIssuer, ROOT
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
    engine = FineQueryIssuer(0, ("inverse_span", *ARMS))
    x = raw["x"].cuda().contiguous()
    b = raw["shared"]["native"].to(x) * VELOCITY_RATIO
    h = torch.stack([p["strict_full"] for p in raw["predictions"].values()]).mean(0).to(x) * VELOCITY_RATIO
    u = raw["shared"]["strong_state_history"].to(x) * VELOCITY_RATIO
    c = torch.cat([reference_batch(part, 2, native, history, strong, [engine.pure])[0][:,0]
                   for part,native,history,strong in zip(x.split(8),b.split(8),h.split(8),u.split(8))]).to(x)
    packet = tuple(archive[k].to(x) for k in ("clean","hidden"))
    panel = engine.bind(x, 2, (b,h,c), pd.DataFrame(raw["rows"]).assign(rate=2))
    prepared = engine.prepare_fields(panel, packet)
    fields = dict(source_inverse=prepared.centers[:,0].cpu(), **engine.fields(prepared))
    physical = {key:value/VELOCITY_RATIO for key,value in fields.items()}
    cache = CACHE / f"{tag}-fine-decoder-42.pt"
    pending = cache.with_suffix(".partial")
    torch.save(physical, pending)
    pending.replace(cache)
    write(out/"issue.json", dict(code=sha_file(__file__), source=identity, forecaster=engine.forecast_weights,
                                 forecast_cache=cache.name, tensor=sha_file(cache), windows=len(x),
                                 actual_dt_s=.10, source_equivalent_dt_s=.04, future_labels_read=0,
                                 fold=0, seed=42))
    return physical


def run():
    raw, tag, identity = get_observed()
    assert (HIDDEN/"capture.json").is_file()
    observed = capture(raw, tag, identity)
    out = ROOT/"facility"/"poitiers"
    out.mkdir(exist_ok=True, parents=True)
    fields = issue(raw, tag, identity, observed, out)
    target = ARCHIVE/"target.json"
    proof = read_json(target)
    labels = CACHE/f"{tag}-labels.pt"
    assert sha_file(labels) == proof["labels"] and proof["issue"] == identity
    assert not any(row["excluded_content"] for row in proof["target_ledger"])
    truth = torch.load(labels, map_location="cpu", weights_only=True)
    panel = SimpleNamespace(rows=raw["rows"], target=truth["y"], mask=truth["mask"])
    scored = [dict(row, scope="poitiers_previously_used") for arm,p in fields.items()
              for row in records(panel,p,"poitiers_measured",arm,0,42)]
    earlier = PRIOR/"facility"/"poitiers"
    before = checked(earlier,"physical_leads.csv.gz")
    refs = (*REFS, "average", "source_lead_blend", "joint_signed", "native_neural", "history_neural", "pair_aligned")
    data = pd.concat((with_columns(pd.DataFrame(scored)), before[before.arm.isin(refs)]), ignore_index=True)
    keys = ["file","origin","seed","arm"]
    assert not data.duplicated(keys+["lead"]).any() and data.groupby(keys).lead.nunique().eq(20).all()
    data.to_csv(out/"physical_leads.csv.gz", index=False, compression=GZIP)
    comparisons = []
    for metric in ("mse","first","early5","late5","mean_field","dynamic","lag1","lag4"):
        q = data.groupby(["group","file","arm"])[metric].mean().unstack()
        for a in ARMS:
            for b in sorted(set(q)-{a}):
                comparisons.append(dict(arm=a, reference=b, metric=metric, **boot(q[[a,b]],gain)))
    summary = pd.DataFrame(comparisons)
    summary.to_csv(out/"paired.csv", index=False)
    names = dict(native="Native DiPred", simple_refit="SimpleRes", source_inverse="Frozen inverse MSE",
                 inverse_span="Original grid", fine_actual="Fine grid with fine query",
                 fine_interpolated="Fine grid with coarse query", fine_coarse_native="Fine grid with coarse Native",
                 joint_by_rate_lead="Strong learned combination")
    curve = data[data.arm.isin(names)].groupby(["file","arm","lead"]).mse.mean().groupby(level=[1,2]).mean().unstack(0)
    assert curve.index.tolist() == list(range(1,21))
    render(curve,names,out/"poitiers")
    curve.to_csv(out/"curves.csv")
    save_receipt(out,"receipt.json",code=sha_file(__file__),dataset=sha_file(target),
                 cached_native=sha_file(HIDDEN/"capture.json"), baseline=sha_file(earlier/"receipt.json"),
                 new_native_denoises=0,new_confirmation_opened=0)
    display = summary[summary.arm.eq("fine_actual") & summary.metric.eq("mse") & summary.reference.isin(names)]
    print(display[["reference","effect_pct","file_lo","file_hi"]].round(6).to_string(index=False),flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
