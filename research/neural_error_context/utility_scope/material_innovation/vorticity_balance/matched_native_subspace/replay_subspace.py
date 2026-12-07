"""Use frozen subspace heads on the already scored Poitiers issuance."""
import argparse
from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import CACHE,sha_file,write
from analyze_alignment import render
from fit_coverage import records
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_output_coordinates import ARMS as OUTPUT
from fit_pair_state import ROOT as PRIOR
from fit_subspace_input import MODES as INPUT,ROOT
from issue_source_anchors import reference_batch
from issue_subspace import SubspaceIssuer
from poitiers_panel import VELOCITY_RATIO
from replay_hidden_poitiers import ARCHIVE,OUT as PREVIOUS,capture,get_observed
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_components import checked
from score_external import GZIP
from train_prefix import configure

REFS=("native","simple_refit","fixed_motion","ordinary_ridge","joint_by_rate_lead","recurrent_seed_960")


@torch.inference_mode()
def issue(kind,role,raw,tag,identity,frame,out):
    arms=INPUT if kind=="input" else OUTPUT
    engine=SubspaceIssuer(0,role,kind,arms[0])
    x=raw["x"].cuda().contiguous()
    b=raw["shared"]["native"].to(x)*VELOCITY_RATIO
    h=torch.stack([p["strict_full"] for p in raw["predictions"].values()]).mean(0).to(x)*VELOCITY_RATIO
    u=raw["shared"]["strong_state_history"].to(x)*VELOCITY_RATIO
    c=torch.cat([reference_batch(v,2,q,h0,w,[engine.pure])[0][:,0]
                 for v,q,h0,w in zip(x.split(8),b.split(8),h.split(8),u.split(8))]).to(x)
    rows=pd.DataFrame(raw["rows"]).assign(rate=2)
    meta=engine.bind(x,2,(b,h,c),rows)
    packet=tuple(frame[k].to(x) for k in ("clean","hidden"))
    outputs={}
    for arm in arms:
        engine.select(0,arm)
        result,center=engine.issue_field(meta,packet)
        outputs[arm]=result/VELOCITY_RATIO
        base=center/VELOCITY_RATIO
        if "input_anchor" in outputs:
            torch.testing.assert_close(outputs["input_anchor"],base,rtol=0,atol=0)
        else:
            outputs["input_anchor"]=base
    path=CACHE/f"{tag}-matched-subspace-{kind}-{role}-42.pt"
    temporary=path.with_suffix(".partial")
    torch.save(outputs,temporary)
    temporary.replace(path)
    write(out/"issue.json",dict(code=sha_file(__file__),source=identity,model=engine.forecast_weights,
                                tensor=sha_file(path),forecast_cache=path.name,seed=42,fold=0,
                                windows=len(x),future_labels_read=0,native_denoises=0,
                                actual_dt_s=.10,source_equivalent_dt_s=.04))
    return outputs


def run(kind,role):
    torch.backends.cuda.matmul.allow_tf32=False
    raw,tag,binding=get_observed()
    assert (PREVIOUS/"capture.json").is_file()
    cached=capture(raw,tag,binding)
    out=ROOT/"facility"/f"{kind}_{role}"
    out.mkdir(exist_ok=True,parents=True)
    values=issue(kind,role,raw,tag,binding,cached,out)
    registration=ARCHIVE/"target.json"
    proof=read_json(registration)
    labels=CACHE/f"{tag}-labels.pt"
    assert proof["issue"]==binding and sha_file(labels)==proof["labels"]
    assert not any(row["excluded_content"] for row in proof["target_ledger"])
    target=torch.load(labels,map_location="cpu",weights_only=True)
    panel=SimpleNamespace(rows=raw["rows"],target=target["y"],mask=target["mask"])
    now=[dict(x,scope="poitiers_previously_used") for k,p in values.items()
         for x in records(panel,p,"poitiers_measured",k,0,42)]
    raw=pd.concat((with_columns(pd.DataFrame(now)),checked(PREVIOUS,"physical_leads.csv.gz").query("arm in @REFS"),
                   checked(PRIOR/"facility"/role,"physical_leads.csv.gz").query("arm in ('pair_aligned','pair_mse')")),
                  ignore_index=True)
    keys=["seed","file","origin","arm"]
    assert not raw.duplicated(keys+["lead"]).any() and raw.groupby(keys).lead.nunique().eq(20).all()
    raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    metrics=[]
    for metric in ("mse","first","early5","late5","dynamic","mean_field","lag1","lag4"):
        data=raw.groupby(["group","file","arm","seed"])[metric].mean().groupby(level=[0,1,2]).mean().unstack()
        for arm in values:
            for other in sorted(set(data.columns)-{arm}):
                metrics.append(dict(arm=arm,reference=other,metric=metric,**boot(data[[arm,other]],gain)))
    s=pd.DataFrame(metrics)
    s.to_csv(out/"paired.csv",index=False)
    calls=dict(native="Native",simple_refit="SimpleRes",joint_by_rate_lead="Strong learning combination",
               input_anchor="Frozen point",pair_mse="Previously trained point head",pair_aligned="Pair-trained head")
    calls.update({"outside":"Native complement","mean_only":"Native window mean"} if kind=="input" else
                 {"unrestricted":"Unrestricted head","structured":"Observation partition","shifted":"Shifted partition"})
    p=raw[raw.arm.isin(calls)].groupby(["file","arm","lead","seed"]).mse.mean().groupby(level=[0,1,2]).mean()
    curve=p.groupby(level=[1,2]).mean().unstack("arm")
    assert curve.index.tolist()==list(range(1,21))
    render(curve,calls,out/"poitiers")
    curve.to_csv(out/"curves.csv")
    save_receipt(out,"receipt.json",code=sha_file(__file__),labels=sha_file(registration),
                 frozen_native=sha_file(PREVIOUS/"capture.json"),role=role,family=kind,
                 new_native_denoises=0,new_confirmation_opened=0)
    print(s.query("metric=='mse' and reference in ('joint_by_rate_lead','input_anchor','pair_mse')")
          [["arm","reference","effect_pct","file_lo","file_hi"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--family",choices=("input","structured"),default="structured")
    cli.add_argument("--role",choices=("measured","mixed"),default="measured")
    a=cli.parse_args()
    if a.family=="structured" and a.role=="mixed":
        cli.error("No trained mixed structured decoder.")
    configure()
    run(a.family,a.role)
