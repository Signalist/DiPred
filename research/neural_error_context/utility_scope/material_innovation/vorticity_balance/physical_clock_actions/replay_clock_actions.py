"""Score two clock conventions on the already used physical facility with sealed issuance."""

from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import CACHE,sha_file,write
from analyze_alignment import render
from diagnose_poitiers_routing import legal_inputs
from fit_clock import CONDITIONED,ROOT
from fit_coverage import records
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from issue_clock_action import ClockActionIssuer,LEGAL
from poitiers_panel import VELOCITY_RATIO
from replay_hidden_poitiers import ARCHIVE,OUT as HIDDEN,capture,get_observed
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_components import checked
from score_external import GZIP
from train_prefix import configure


@torch.inference_mode()
def issue(raw,tag,identity,source,out):
    engine = ClockActionIssuer(0,LEGAL,.10)
    data = legal_inputs(raw,source,engine)
    u = engine.all_fields(data,diagnostic=True,old_time=engine.held_clock(0))
    result = {arm:field/VELOCITY_RATIO for arm,field in u.items()}
    path = CACHE/f"{tag}-physical-action-clock-42.pt"
    pending = path.with_suffix(".partial")
    torch.save(result,pending)
    pending.replace(path)
    write(out/"issue.json",dict(source=identity,code=sha_file(__file__),tensor=sha_file(path),
                                forecast_cache=path.name,models=engine.forecast_weights,
                                actual_dt_s=.10,native_reference_dt_s=.04,future_labels_read=0,
                                windows=len(data),fold=0,seed=42))
    return result


def run():
    raw,tag,identity = get_observed()
    assert (HIDDEN/"capture.json").is_file()
    source = capture(raw,tag,identity)
    out = ROOT/"facility"/"poitiers"
    out.mkdir(exist_ok=True,parents=True)
    predicted = issue(raw,tag,identity,source,out)
    target = ARCHIVE/"target.json"
    proof = read_json(target)
    labels = CACHE/f"{tag}-labels.pt"
    assert sha_file(labels)==proof["labels"] and proof["issue"]==identity
    assert not any(row["excluded_content"] for row in proof["target_ledger"])
    actual = torch.load(labels,map_location="cpu",weights_only=True)
    panel = SimpleNamespace(rows=raw["rows"],target=actual["y"],mask=actual["mask"])
    rows = [dict(r,scope="poitiers_previously_used") for arm,u in predicted.items()
            for r in records(panel,u,"poitiers_measured",arm,0,42)]
    earlier = CONDITIONED/"facility"/"poitiers"
    compare = checked(earlier,"physical_leads.csv.gz")
    keep = ("native","simple_refit","joint_by_rate_lead","fine_actual","expert_frozen","history_neural")
    tab = pd.concat((with_columns(pd.DataFrame(rows)),compare[compare.arm.isin(keep)]),ignore_index=True)
    key = ["file","origin","arm","seed"]
    assert not tab.duplicated(key+["lead"]).any() and tab.groupby(key).lead.nunique().eq(20).all()
    tab.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    bands = dict(all=tab,within_source_time=tab[tab.lead.le(8)],after_source_time=tab[tab.lead.gt(8)])
    report = []
    for band,x in bands.items():
        metrics = ("mse","first","early5","late5","mean_field","dynamic","lag1","lag4") if band=="all" else ("mse",)
        for metric in metrics:
            y = x.groupby(["group","file","arm"])[metric].mean().unstack()
            for a in predicted:
                if a=="frozen":
                    continue
                for b in ("frozen","issued","joint_by_rate_lead"):
                    if a!=b:
                        report.append(dict(region=band,metric=metric,arm=a,reference=b,**boot(y[[a,b]],gain)))
    summary = pd.DataFrame(report)
    summary.to_csv(out/"paired.csv",index=False)
    palette = dict(native="Native DiPred",simple_refit="SimpleRes",frozen="Frozen inverse MSE",
                   issued="Previously issued correction",intrinsic_clock="Intrinsic clock",
                   aligned_gain="Observed alignment gain",frozen_lead_gain="Source lead gains",
                   joint_by_rate_lead="Strong learned combination")
    lead = tab[tab.arm.isin(palette)].groupby(["file","arm","lead"]).mse.mean().groupby(level=[1,2]).mean().unstack(0)
    assert lead.index.tolist()==list(range(1,21))
    render(lead,palette,out/"poitiers")
    lead.to_csv(out/"curves.csv")
    save_receipt(out,"receipt.json",code=sha_file(__file__),labels=sha_file(target),
                 cached_native=sha_file(HIDDEN/"capture.json"),baselines=sha_file(earlier/"receipt.json"),
                 new_native_denoises=0,new_confirmation_opened=0)
    print(summary.query("metric=='mse' and reference=='frozen'")[["region","arm","effect_pct","file_lo","file_hi"]]
          .round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
