"""Replay frozen pair-state weights on previously scored Poitiers windows."""
import argparse
from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import CACHE,sha_file,write
from analyze_alignment import render
from fit_coverage import records
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_pair_state import ROOT, MODES,load
from issue_pair_state import PairIssuer
from issue_source_anchors import reference_batch
from poitiers_panel import VELOCITY_RATIO
from replay_hidden_poitiers import ARCHIVE,OUT as PREVIOUS,capture,get_observed
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_components import checked
from score_external import GZIP
from train_prefix import configure

REFS=("native","simple_refit","fixed_motion","ordinary_ridge","joint_by_rate_lead","recurrent_seed_960")


@torch.inference_mode()
def issue(raw, key, proof, frame, role, out):
    system=PairIssuer(0,42,role,"pair_aligned",960)
    x=raw["x"].cuda().contiguous()
    b=raw["shared"]["native"].to(x)*VELOCITY_RATIO
    h=torch.stack([p["strict_full"] for p in raw["predictions"].values()]).mean(0).to(x)*VELOCITY_RATIO
    u=raw["shared"]["strong_state_history"].to(x)*VELOCITY_RATIO
    c=torch.cat([reference_batch(a,2,v,w,z,[system.pure])[0][:,0]
                 for a,v,w,z in zip(x.split(8),b.split(8),h.split(8),u.split(8))]).to(x)
    rows=pd.DataFrame(raw["rows"]).assign(rate=2)
    legal=system.bind(x,2,(b,h,c),rows)
    packet=tuple(frame[k].to(x) for k in ("clean","hidden"))
    location=ROOT/"fits"/f"{role}_42"
    fitted=read_json(location/"receipt.json")
    weights,data={},{}
    for arm in MODES:
        home=location/"0"/arm
        assert sha_file(home/"receipt.json")==fitted["fits"][f"0/{arm}"]
        system.arm=arm
        system.net=load(home,960)
        weights[arm]=sha_file(home/"step960.pt")
        data[arm]=system.field(legal,packet)/VELOCITY_RATIO
    target=CACHE/f"{key}-paired-neural-state-{role}-42.pt"
    temp=target.with_suffix(".partial")
    torch.save(data,temp)
    temp.replace(target)
    write(out/"issue.json",dict(source=proof,code=sha_file(__file__),fit=sha_file(location/"receipt.json"),
                                weights=weights,fold=0,seed=42,prediction_cache=target.name,tensor=sha_file(target),
                                future_labels_read=0,windows=len(x),actual_dt_s=.10,equivalent_source_dt_s=.04))
    return data


def run(role):
    torch.backends.cuda.matmul.allow_tf32=False
    raw,key,identity=get_observed()
    assert (PREVIOUS/"capture.json").is_file()
    frame=capture(raw,key,identity)
    out=ROOT/"facility"/role
    out.mkdir(exist_ok=True,parents=True)
    predictions=issue(raw,key,identity,frame,role,out)
    target=ARCHIVE/"target.json"
    proof=read_json(target)
    labels=CACHE/f"{key}-labels.pt"
    assert sha_file(labels)==proof["labels"] and proof["issue"]==identity
    assert not any(r["excluded_content"] for r in proof["target_ledger"])
    truth=torch.load(labels,map_location="cpu",weights_only=True)
    frame=SimpleNamespace(rows=raw["rows"],target=truth["y"],mask=truth["mask"])
    current=[dict(x,scope="poitiers_previously_used") for k,v in predictions.items()
             for x in records(frame,v,"poitiers_measured",k,0,42)]
    scope=pd.concat((with_columns(pd.DataFrame(current)),
                     checked(PREVIOUS,"physical_leads.csv.gz").query("arm in @REFS")),ignore_index=True)
    keys=["seed","file","origin","arm"]
    assert not scope.duplicated(keys+["lead"]).any() and scope.groupby(keys).lead.nunique().eq(20).all()
    scope.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    results=[]
    for metric in ("mse","first","early5","late5","dynamic","mean_field","lag1","lag4"):
        a=scope.groupby(["group","file","arm","seed"])[metric].mean().groupby(level=[0,1,2]).mean().unstack()
        for r in sorted(set(a)-{"pair_aligned"}):
            results.append(dict(arm="pair_aligned",reference=r,metric=metric,**boot(a[["pair_aligned",r]],gain)))
    table=pd.DataFrame(results)
    table.to_csv(out/"paired.csv",index=False)
    names=dict(native="Native",simple_refit="SimpleRes",joint_by_rate_lead="Strong learned combination",
               ordinary_ridge="Ordinary ridge",pair_aligned="True pair supervision",pair_mse="Matched point MSE",
               pair_wrong="Mismatched pair supervision")
    values=scope[scope.arm.isin(names)]
    curve=values.groupby(["file","arm","lead","seed"]).mse.mean().groupby(level=[0,1,2]).mean()
    curve=curve.groupby(level=[1,2]).mean().unstack("arm")
    assert curve.index.tolist()==list(range(1,21))
    render(curve,names,out/"poitiers")
    curve.to_csv(out/"curves.csv")
    save_receipt(out,"receipt.json",code=sha_file(__file__),target=sha_file(target),role=role,
                 cached_native=sha_file(PREVIOUS/"capture.json"),new_native_denoises=0,new_confirmation_opened=0)
    print(table.query("metric=='mse'")[["reference","effect_pct","file_lo","file_hi"]]
          .round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument("--role",choices=("measured","mixed"),default="measured")
    a=c.parse_args()
    configure()
    run(a.role)
