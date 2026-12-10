"""Replay the frozen transport controls on old Poitiers observations."""
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import CACHE,sha_file,write
from analyze_alignment import render
from capture_output_components import ROOT,TerminalCapture
from fit_complement import predict
from fit_complement_native import lawful
from fit_coverage import records
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import Panel
from fit_motion_patch import ARMS,OUT,MotionInputs,TransportPatch,infer,motion
from fit_patch import load
from fit_row_controls import OUTPUT,ARMS as ROW,RowInput
from issue_numeric_seed import bind
from issue_patch import Issuer
from issue_source_anchors import reference_batch
from patch_readout import make_input
from poitiers_panel import VELOCITY_RATIO
from replay_hidden_poitiers import ARCHIVE,OUT as EARLIER,get_observed
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_components import checked
from score_external import GZIP
from train_prefix import configure

TARGET=ROOT/"facility"
FOLD=0
LATE=480
BASELINES=("native","simple_refit","fixed_motion","ordinary_ridge","joint_by_rate_lead","recurrent_seed_960")
PLOT={"native":"Native DiPred","simple_refit":"SimpleRes","fixed_motion":"Frozen strong direct",
      "facility_anchor":"Same-fold frozen remainder","row_transport":"Output-row transport","null_transport":"Null-space transport",
      "row_static":"Output-row stationary","row_reverse":"Output-row reversed","null_static":"Null-space stationary"}


@torch.inference_mode()
def acquire(x,b):
    capture=TerminalCapture()
    original=capture.native
    stage=[]
    def visible(_,__,value):
        field=value.unflatten(1,(2,20))*original.std+original.mean
        stage.append(F.avg_pool3d(field,(1,4,4)).half())
    hook=capture.network.out.register_forward_hook(visible)
    whole=[]; rows=[]; agreement=[]
    try:
        for k,ref in zip(x.split(8),b.split(8)):
            stage.clear()
            native,parts,rms=capture(k)
            assert len(stage)==4
            error=(native-ref).flatten(1).square().mean(1).sqrt()
            assert error.max()<2e-4
            whole.append((*[v.half() for v in parts],torch.stack(stage,dim=1)))
            rows.extend(rms.cpu().tolist())
            agreement.extend(error.cpu().tolist())
    finally:
        hook.remove()
    row,null,center,stages=(torch.cat(q).to(x) for q in zip(*whole))
    return dict(row=row,null=null,center=center),stages,rows,agreement


@torch.no_grad()
def issue(raw,source_hash,key):
    issuer=Issuer(FOLD,42,"transport","row_transport","mixed",480,LATE)
    x=raw["x"].cuda().contiguous()
    b=raw["shared"]["native"].to(x)*VELOCITY_RATIO
    h=torch.stack([u["strict_full"] for u in raw["predictions"].values()]).mean(0).to(x)*VELOCITY_RATIO
    u=raw["shared"]["strong_state_history"].to(x)*VELOCITY_RATIO
    capture,stages,proj,drift=acquire(x,b)
    print("actual registered Poitiers projections",len(x),max(drift),flush=True)
    c=torch.cat([reference_batch(v,2,s,k,j,[issuer.pure])[0][:,0]
                 for v,s,k,j in zip(x.split(8),b.split(8),h.split(8),u.split(8))]).to(x)
    clocks=x.new_full((len(x),),2)
    prepared,d,z=issuer.prepare(x,clocks,b,h,c)
    meta=pd.DataFrame(raw["rows"]).assign(rate=2)
    p=Panel("poitiers_previously_used",bind(x,h,b,d,None,meta,prepared["features"][:2]),d,z)
    fixed=p.base()+predict(issuer.remainder,lawful(p,issuer.cutoff,issuer.helper,"complement_native"),"high_history").to(x)
    features=make_input(x,clocks,p.base(),fixed,b,stages,capture,issuer.coordinates,issuer.prefix)
    response=motion(issuer.motion,p,slice(None))
    normal=MotionInputs(features,response)
    row=RowInput(features,response)
    weights=issuer.forecast_weights.copy()
    forecasts={"facility_anchor":fixed.cpu()/VELOCITY_RATIO}
    for arm in (*ARMS,*ROW):
        where=OUT/"42_480" if arm in ARMS else OUTPUT/"42"
        model=where/f"{FOLD}/{arm}"
        assert sha_file(model/"receipt.json")==read_json(where/"receipt.json")["fits"][f"{FOLD}/{arm}"]
        state=load(model,LATE,TransportPatch)
        d=infer(state,normal if arm in ARMS else row,arm)
        forecasts[arm]=(fixed+d).cpu()/VELOCITY_RATIO
        weights[arm]=sha_file(model/f"step{LATE}.pt")
    T=TARGET
    T.mkdir(exist_ok=True)
    cache=CACHE/f"{key}-output-patch-transport-issued.pt"
    temp=cache.with_suffix(".partial")
    torch.save(forecasts,temp)
    temp.replace(cache)
    meta.assign(row_error=[v[0] for v in proj],native_arithmetic=[v[1] for v in proj],
                native_parity_rms_m_s=drift).to_csv(T/"issued_windows.csv",index=False)
    write(T/"issue.json",dict(source=source_hash,code=sha_file(__file__),seed=42,fold=FOLD,weights=weights,
                            issued_tensor=sha_file(cache),identity=cache.name,target_reads=0,native_steps=[99,66,33,0],
                            replayed_native_denoises=len(x)*4,actual_dt_s=.1,effective_source_dt_s=.04))
    return forecasts


def run():
    torch.backends.cuda.matmul.allow_tf32=False
    raw,tag,orig=get_observed()
    pred=issue(raw,orig,tag)
    token=ARCHIVE/"target.json"
    note=read_json(token)
    p=CACHE/f"{tag}-labels.pt"
    assert sha_file(p)==note["labels"] and note["issue"]==orig
    assert not any(v["excluded_content"] for v in note["target_ledger"])
    target=torch.load(p,map_location="cpu",weights_only=True)
    view=SimpleNamespace(rows=raw["rows"],target=target["y"],mask=target["mask"])
    q=[dict(r,scope="poitiers_previously_used") for a,values in pred.items()
       for r in records(view,values,"poitiers_measured",a,0,42)]
    previous=checked(EARLIER,"physical_leads.csv.gz").query("arm in @BASELINES")
    scored=pd.concat((with_columns(pd.DataFrame(q)),previous),ignore_index=True)
    node=["file","origin","seed","arm"]
    assert not scored.duplicated(node+["lead"]).any() and scored.groupby(node).lead.nunique().eq(20).all()
    scored.to_csv(TARGET/"physical_leads.csv.gz",index=False,compression=GZIP)
    comparisons=[]
    for m in ("mse","dynamic","lag1","lag4","mean_field","first","early5","late5"):
        table=scored.groupby(["group","file","arm","seed"])[m].mean().groupby(level=[0,1,2]).mean().unstack()
        for arm in ("row_transport","null_transport"):
            for base in [col for col in table if col!=arm]:
                comparisons.append(dict(metric=m,arm=arm,reference=base,**boot(table[[arm,base]],gain)))
    report=pd.DataFrame(comparisons)
    report.to_csv(TARGET/"paired.csv",index=False)
    point=scored[scored.arm.isin(PLOT)].groupby(["file","arm","lead","seed"]).mse.mean().groupby(level=[0,1,2]).mean()
    curve=point.groupby(level=["lead","arm"]).mean().unstack("arm")
    render(curve,PLOT,TARGET/"poitiers")
    curve.to_csv(TARGET/"curves.csv")
    save_receipt(TARGET,"receipt.json",code=sha_file(__file__),target=sha_file(token),source_fold=FOLD,previous_reference_fold=3,
                 replayed_native_denoises=4*len(raw["rows"]),already_used_facility=True,new_confirmation_opened=0)
    print(report.query("metric=='mse'").round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    configure()
    run()
