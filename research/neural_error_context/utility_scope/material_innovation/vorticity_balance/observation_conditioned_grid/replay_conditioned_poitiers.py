"""Replay the recorded old facility after issuing all frozen forecasts."""

from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import CACHE, sha_file, write
from analyze_alignment import render
from fit_conditioned import PREVIOUS, ROOT
from fit_coverage import records
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from issue_conditioned import ContextIssuer, LEGAL
from issue_source_anchors import reference_batch
from poitiers_panel import VELOCITY_RATIO
from replay_hidden_poitiers import ARCHIVE, OUT as HIDDEN, capture, get_observed
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_components import checked
from score_external import GZIP
from train_prefix import configure


@torch.inference_mode()
def issue(raw, tag, identity, archive, out):
    engine = ContextIssuer(0,LEGAL)
    x = raw["x"].cuda().contiguous()
    b = raw["shared"]["native"].to(x)*VELOCITY_RATIO
    h = torch.stack([p["strict_full"] for p in raw["predictions"].values()]).mean(0).to(x)*VELOCITY_RATIO
    u = raw["shared"]["strong_state_history"].to(x)*VELOCITY_RATIO
    c = torch.cat([reference_batch(xx,2,bb,hh,uu,[engine.pure])[0][:,0]
                   for xx,bb,hh,uu in zip(x.split(8),b.split(8),h.split(8),u.split(8))]).to(x)
    packet = tuple(archive[k].to(x) for k in ("clean","hidden"))
    panel = engine.bind(x,2,(b,h,c),pd.DataFrame(raw["rows"]).assign(rate=2))
    code = engine.prepare_fields(panel,packet)
    fields = engine.fields_and_context(code)
    fields["matched_source_inverse"] = code.centers[:,0].cpu()
    physical = {arm:value/VELOCITY_RATIO for arm,value in fields.items()}
    path = CACHE/f"{tag}-conditioned-residuals-42.pt"
    pending = path.with_suffix(".partial")
    torch.save(physical,pending)
    pending.replace(path)
    write(out/"issue.json",dict(code=sha_file(__file__),source=identity,forecaster=engine.forecast_weights,
                                tensor=sha_file(path),forecast_cache=path.name,windows=len(x),
                                actual_dt_s=.10,source_equivalent_dt_s=.04,future_labels_read=0,fold=0,seed=42))
    return physical


def run():
    raw,tag,identity = get_observed()
    assert (HIDDEN/"capture.json").is_file()
    data = capture(raw,tag,identity)
    out = ROOT/"facility"/"poitiers"
    out.mkdir(exist_ok=True,parents=True)
    issued = issue(raw,tag,identity,data,out)
    target = ARCHIVE/"target.json"
    proof = read_json(target)
    labels = CACHE/f"{tag}-labels.pt"
    assert sha_file(labels) == proof["labels"] and proof["issue"] == identity
    assert not any(row["excluded_content"] for row in proof["target_ledger"])
    truth = torch.load(labels,map_location="cpu",weights_only=True)
    panel = SimpleNamespace(rows=raw["rows"],target=truth["y"],mask=truth["mask"])
    scores = [dict(r,scope="poitiers_previously_used") for name,field in issued.items()
              for r in records(panel,field,"poitiers_measured",name,0,42)]
    earlier = PREVIOUS/"facility"/"poitiers"
    refs = checked(earlier,"physical_leads.csv.gz")
    names = ("source_inverse","native","simple_refit","fine_actual","inverse_span","joint_by_rate_lead",
             "native_neural","history_neural","source_lead_blend")
    merged = pd.concat((with_columns(pd.DataFrame(scores)),refs[refs.arm.isin(names)]),ignore_index=True)
    keys = ["file","origin","seed","arm"]
    assert not merged.duplicated(keys+["lead"]).any() and merged.groupby(keys).lead.nunique().eq(20).all()
    anchor = merged[merged.arm.isin(("source_inverse","matched_source_inverse"))]
    expected = anchor.groupby(["file","origin","lead","arm"]).mse.mean().unstack()
    torch.testing.assert_close(torch.tensor(expected.source_inverse),torch.tensor(expected.matched_source_inverse),
                               rtol=1e-5,atol=1e-8)
    merged = merged[~merged.arm.eq("matched_source_inverse")]
    merged.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pairs = []
    for metric in ("mse","first","early5","late5","mean_field","dynamic","lag1","lag4"):
        v = merged.groupby(["group","file","arm"])[metric].mean().unstack()
        for a in LEGAL:
            for b in sorted(set(v)-{a}):
                pairs.append(dict(arm=a,reference=b,metric=metric,**boot(v[[a,b]],gain)))
    result = pd.DataFrame(pairs)
    result.to_csv(out/"paired.csv",index=False)
    plot = dict(native="Native DiPred",simple_refit="SimpleRes",source_inverse="Frozen inverse MSE",
                fine_actual="Fine query (measured source)",conditioned="Observation conditioned",
                conditioned_fractional="Relative-risk training",expert_aligned="Learned residual experts",
                expert_frozen="Frozen residual experts",joint_by_rate_lead="Strong learned combination")
    line = merged[merged.arm.isin(plot)].groupby(["file","arm","lead"]).mse.mean().groupby(level=[1,2]).mean().unstack(0)
    assert line.index.tolist()==list(range(1,21))
    render(line,plot,out/"poitiers")
    line.to_csv(out/"curves.csv")
    save_receipt(out,"receipt.json",code=sha_file(__file__),dataset=sha_file(target),
                 cached_native=sha_file(HIDDEN/"capture.json"),baselines=sha_file(earlier/"receipt.json"),
                 new_native_denoises=0,new_confirmation_opened=0)
    focus = result.query("metric=='mse' and reference in ['source_inverse','joint_by_rate_lead','fine_actual']")
    print(focus[["arm","reference","effect_pct","file_lo","file_hi"]].round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
