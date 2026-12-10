"""Replay the source-fold-zero ensemble on the previously used Poitiers archive."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from PIL import Image
import torch

from acquire_poitiers import CACHE, sha_file, write
from analyze_alignment import render
from fit_coverage import records
from fit_direction_readout import ROOT
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import Panel
from fit_nested_ensemble import ARMS, OUT, cues, freeze_experts, infer, net_at
from issue_numeric_seed import bind
from issue_observed_response import Packet, ResponseIssuer
from issue_source_anchors import reference_batch
from poitiers_panel import VELOCITY_RATIO
from regime_data import HISTORY
from replay_hidden_poitiers import ARCHIVE, OUT as RELEASED, capture, get_observed
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_components import checked
from score_external import GZIP
from train_prefix import configure

FIXED_FOLD = 0
STEP = 480
LABELS = {"native":"Native DiPred","simple_refit":"SimpleRes","fixed_motion":"Frozen strong direct",
          "recurrent_seed_960":"Old measured recurrence","ensemble_signed":"Nested signed ensemble",
          "ensemble_raw":"Nested raw ensemble","ensemble_no_hidden":"Nested no-hidden ensemble",
          "ensemble_anchor":"Same source-fold anchor","ensemble_measured_expert":"Fixed measured terminal"}
STORED = ("native","simple_refit","fixed_motion","ordinary_ridge","joint_by_rate_lead","recurrent_seed_960")


@torch.no_grad()
def issue(seed, x, fields, raw):
    stats = ResponseIssuer(FIXED_FOLD,seed,STEP,STEP,"ensemble_signed","measured")
    b = raw["shared"]["native"].to(x)*VELOCITY_RATIO
    h = torch.stack([v["strict_full"] for v in raw["predictions"].values()]).mean(0).to(x)*VELOCITY_RATIO
    u = raw["shared"]["strong_state_history"].to(x)*VELOCITY_RATIO
    c = torch.cat([reference_batch(a,2,p,q,r,[stats.pure])[0][:,0]
                   for a,p,q,r in zip(x.split(2),b.split(2),h.split(2),u.split(2))]).to(x)
    rate = x.new_full((len(x),),2)
    previous,d,z = stats.prepare(x,rate,b,h,c)
    meta = pd.DataFrame(raw["rows"]).assign(rate=2)
    p = Panel("poitiers_previously_used",bind(x,h,b,d,None,meta,previous["features"][:2]),d,z)
    v = freeze_experts(p,Packet(x,fields),[item[:2] for item in stats.bundle])
    features = cues(p,stats.prefix,v)
    outputs, weights = {},{}
    base = p.base()
    m,mh,n,nh = v.unbind(1)
    for arm,point in (("ensemble_anchor",base),("ensemble_measured_expert",base+m+mh),
                      ("ensemble_numerical_expert",base+n+nh)):
        outputs[arm] = point.cpu()/VELOCITY_RATIO
    package = OUT/f"{seed}_{STEP}"
    coeff = base.new_tensor(read_json(package/"receipt.json")["source_coefficients"][str(FIXED_FOLD)])
    point = base+torch.einsum("k,nkcthw->ncthw",coeff,v)
    outputs["ensemble_source_linear"] = point.cpu()/VELOCITY_RATIO
    for arm in ARMS:
        path = package/f"{FIXED_FOLD}/{arm}"
        assert sha_file(path/"receipt.json")==read_json(package/"receipt.json")["fits"][f"{FIXED_FOLD}/{arm}"]
        head = net_at(path,STEP)
        point = base+infer(head,features,arm)
        assert torch.equal(point[:,:,0],base[:,:,0])
        outputs[arm] = point.cpu()/VELOCITY_RATIO
        weights[arm] = sha_file(path/f"step{STEP}.pt")
    return outputs,dict(shared=stats.forecast_weights,heads=weights)


def run(seeds):
    torch.backends.cuda.matmul.allow_tf32=False
    raw, tag, original = get_observed()
    x = raw["x"].cuda().contiguous()
    presaved = RELEASED/"capture.json"
    assert presaved.exists()
    slots = capture(raw,tag,original)
    fields = tuple(slots[k].to(x) for k in ("clean","hidden"))
    emitted,weights = {},{}
    for seed in seeds:
        predicted, models = issue(seed,x,fields,raw)
        emitted[seed] = predicted
        weights[str(seed)] = models
    target_dir = ROOT/"poitiers"/"_".join(map(str,seeds))
    target_dir.mkdir(exist_ok=True,parents=True)
    archive = CACHE/f"{tag}-prefix-direction-ensemble-{'_'.join(map(str,seeds))}.pt"
    pending = archive.with_suffix(".partial")
    torch.save(emitted,pending)
    pending.replace(archive)
    write(target_dir/"issue.json",dict(fold=FIXED_FOLD,checkpoint=STEP,upstream=original,target_reads=0,
                                      observed_capture=sha_file(presaved),forecasts=sha_file(archive),archive=archive.name,
                                      weights=weights,actual_dt_s=.10,equivalent_source_dt_s=.04,already_used=True))
    note = ARCHIVE/"target.json"
    pairing = read_json(note)
    labels = CACHE/f"{tag}-labels.pt"
    assert pairing["labels"]==sha_file(labels) and pairing["issue"]==original
    assert not any(r["excluded_content"] for r in pairing["target_ledger"])
    result = torch.load(labels,map_location="cpu",weights_only=True)
    actual = SimpleNamespace(rows=raw["rows"],target=result["y"],mask=result["mask"])
    rows = []
    for seed, forecasters in emitted.items():
        for arm, prediction in forecasters.items():
            rows.extend(dict(row,scope="poitiers_previously_used")
                        for row in records(actual,prediction,"poitiers_measured",arm,0,seed))
    new = with_columns(pd.DataFrame(rows))
    old = checked(RELEASED,"physical_leads.csv.gz").query("arm in @STORED")
    data = pd.concat((new,old),ignore_index=True)
    key = ["file","origin","arm","seed"]
    assert not data.duplicated(key+["lead"]).any() and data.groupby(key).lead.nunique().eq(20).all()
    data.to_csv(target_dir/"physical_leads.csv.gz",index=False,compression=GZIP)
    stats = []
    for metric in ("mse","dynamic","lag1","lag4","mean_field","first","early5","late5"):
        grouped = data.groupby(["group","file","arm","seed"])[metric].mean().groupby(level=[0,1,2]).mean().unstack("arm")
        for ref in [a for a in grouped.columns if a!="ensemble_signed"]:
            stats.append(dict(metric=metric,arm="ensemble_signed",reference=ref,**boot(grouped[["ensemble_signed",ref]],gain)))
    scores = pd.DataFrame(stats)
    scores.to_csv(target_dir/"paired.csv",index=False)
    q = data[data.arm.isin(LABELS)].groupby(["file","arm","lead","seed"]).mse.mean().groupby(level=[0,1,2]).mean()
    point = q.groupby(level=["lead","arm"]).mean().unstack("arm")
    assert len(point)==20
    render(point,LABELS,target_dir/"poitiers")
    assert all(Image.open(f).size==(1500,600) for f in target_dir.glob("*.png"))
    point.to_csv(target_dir/"curves.csv")
    save_receipt(target_dir,"receipt.json",code=sha_file(__file__),labels=sha_file(note),
                 source_fold=FIXED_FOLD,previous_reference_fold=3,new_native_denoises=0,new_confirmation_opened=0)
    print(scores.query("metric=='mse'").round(6).to_string(index=False),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=[42])
    options = parser.parse_args()
    configure()
    run(options.seeds)
