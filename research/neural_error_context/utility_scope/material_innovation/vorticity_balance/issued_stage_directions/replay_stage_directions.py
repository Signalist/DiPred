"""Transfer frozen stage-direction candidates to the previously scored Poitiers windows."""
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
from PIL import Image
import torch

from acquire_poitiers import CACHE,sha_file,write
from analyze_alignment import render
from coordinate_stage import reindex
from fit_coverage import records
from fit_episode import infer
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_projection import predict as project
from fit_stage import ROOT,predict,restore
from issue_source_anchors import reference_batch
from issue_stage_directions import StageIssuer
from poitiers_panel import VELOCITY_RATIO
from projected_stage import ProjectedDirection
from replay_hidden_poitiers import ARCHIVE,OUT as PREVIOUS,capture,get_observed
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_components import checked
from score_external import GZIP
from train_prefix import configure
from transport_stage import TransportDirection

OUT=ROOT/"facility"
ROLES=("mixed","measured")
OLD=("native","simple_refit","fixed_motion","ordinary_ridge","joint_by_rate_lead","recurrent_seed_960")
NAMES=dict(native="Native",simple_refit="SimpleRes",joint_by_rate_lead="Strong learned combination",
           mixed_anchor="Mixed frozen point",mixed_stage_updates="Mixed stage directions",
           measured_anchor="Measured frozen point",measured_stage_updates="Measured stage directions",
           mixed_transported_stage="Mixed directional transport",mixed_history_modes="Mixed history directions")


def load_arm(where,cls):
    f=where/"step480.pt"
    assert sha_file(f)==read_json(where/"receipt.json")["products"][f.name]
    m=cls().cuda().eval()
    m.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return m


@torch.no_grad()
def issue(raw,key,identity,slots):
    x=raw["x"].cuda().contiguous()
    b=raw["shared"]["native"].to(x)*VELOCITY_RATIO
    h=torch.stack([q["strict_full"] for q in raw["predictions"].values()]).mean(0).to(x)*VELOCITY_RATIO
    u=raw["shared"]["strong_state_history"].to(x)*VELOCITY_RATIO
    engines={role:StageIssuer(0,role,"stage_updates") for role in ROLES}
    c=torch.cat([reference_batch(v,2,t,w,z,[engines["mixed"].pure])[0][:,0]
                 for v,t,w,z in zip(x.split(8),b.split(8),h.split(8),u.split(8))]).to(x)
    rows=pd.DataFrame(raw["rows"]).assign(rate=2)
    p=engines["mixed"].bind(x,2,(b,h,c),rows)
    packet=tuple(slots[q].to(x) for q in ("clean","hidden"))
    weights,outputs={},{}
    for role,engine in engines.items():
        v=engine.inputs(p,packet)
        base=v.anchor.cpu()
        outputs[f"{role}_anchor"]=base/VELOCITY_RATIO
        outputs[f"{role}_direct_moment"]=(base+infer(engine.net,v.episode,"direct_moment").cpu())/VELOCITY_RATIO
        weights[role]=engine.forecast_weights.copy()
        modes=("stage_updates","terminal_modes","history_modes","stage_reversed","stage_free")
        for arm in modes:
            head=engine.head if arm=="stage_updates" else restore(ROOT/"fits"/f"{role}_42"/"0"/arm,480)
            outputs[f"{role}_{arm}"]=(base+predict(head,v,arm)[0])/VELOCITY_RATIO
        a,_=reindex(v)
        arm="coordinate_history"
        outputs[f"{role}_{arm}"]=(base+predict(restore(ROOT/"coordinate"/f"{role}_42"/"0"/arm,480),a,arm)[0])/VELOCITY_RATIO
        for group,cls,predictor,names in (
            ("projected",ProjectedDirection,project,("projected_signed","projected_wrong","projected_absolute")),
            ("transport",TransportDirection,predict,("transported_stage","transported_wrong","transported_parallel","transported_history")),
        ):
            folder=ROOT/group/f"{role}_42"
            proof=read_json(folder/"receipt.json")
            for arm in names:
                where=folder/"0"/arm
                assert sha_file(where/"receipt.json")==proof["fits"][f"0/{arm}"]
                supplied=v
                if group=="transport":
                    bank="history_modes" if arm=="transported_history" else "stage_updates"
                    supplied=replace(v,banks={arm:v.banks[bank]})
                outputs[f"{role}_{arm}"]=(base+predictor(load_arm(where,cls),supplied,arm)[0])/VELOCITY_RATIO
                weights[role][arm]=sha_file(where/"step480.pt")
        for group,names in (("fits",modes),("coordinate",("coordinate_history",))):
            folder=ROOT/group/f"{role}_42"
            proof=read_json(folder/"receipt.json")
            for arm in names:
                where=folder/"0"/arm
                assert sha_file(where/"receipt.json")==proof["fits"][f"0/{arm}"]
                weights[role][arm]=sha_file(where/"step480.pt")
    target=CACHE/f"{key}-issued-stage-directions-poitiers-42.pt"
    temp=target.with_suffix(".partial")
    torch.save(outputs,temp)
    temp.replace(target)
    write(OUT/"issue.json",dict(code=sha_file(__file__),source=identity,model_weights=weights,fold=0,seed=42,
                               prediction_cache=target.name,tensor=sha_file(target),future_labels_read=0,
                               windows=len(x),actual_dt_s=.10,equivalent_source_dt_s=.04))
    return outputs


def run():
    torch.backends.cuda.matmul.allow_tf32=False
    raw,key,identity=get_observed()
    assert (PREVIOUS/"capture.json").is_file()
    frozen=capture(raw,key,identity)
    OUT.mkdir(exist_ok=True)
    emitted=issue(raw,key,identity,frozen)
    target=ARCHIVE/"target.json"
    note=read_json(target)
    path=CACHE/f"{key}-labels.pt"
    assert sha_file(path)==note["labels"] and note["issue"]==identity
    assert not any(v["excluded_content"] for v in note["target_ledger"])
    truth=torch.load(path,map_location="cpu",weights_only=True)
    p=SimpleNamespace(rows=raw["rows"],target=truth["y"],mask=truth["mask"])
    new=[dict(q,scope="poitiers_previously_used") for a,h in emitted.items()
         for q in records(p,h,"poitiers_measured",a,0,42)]
    old=checked(PREVIOUS,"physical_leads.csv.gz").query("arm in @OLD")
    results=pd.concat([with_columns(pd.DataFrame(new)),old],ignore_index=True)
    distinct=["seed","file","origin","arm"]
    assert not results.duplicated(distinct+["lead"]).any() and results.groupby(distinct).lead.nunique().eq(20).all()
    results.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    data=[]
    for metric in ("mse","dynamic","lag1","lag4","mean_field","first","early5","late5"):
        r=results.groupby(["group","file","arm","seed"])[metric].mean().groupby(level=[0,1,2]).mean().unstack()
        for name in ("stage_updates","history_modes","coordinate_history","projected_signed","transported_stage"):
            for arm in (f"{v}_{name}" for v in ROLES):
                for control in (v for v in r if v!=arm):
                    data.append(dict(arm=arm,reference=control,metric=metric,**boot(r[[arm,control]],gain)))
    table=pd.DataFrame(data)
    table.to_csv(OUT/"paired.csv",index=False)
    term=results[results.arm.isin(NAMES)].groupby(["file","arm","lead","seed"]).mse.mean()
    curve=term.groupby(level=[0,1,2]).mean().groupby(level=[1,2]).mean().unstack("arm")
    assert curve.index.tolist()==list(range(1,21))
    render(curve,NAMES,OUT/"poitiers")
    assert all(Image.open(x).size==(1500,600) for x in OUT.glob("*.png"))
    curve.to_csv(OUT/"curves.csv")
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),cached_native=sha_file(PREVIOUS/"capture.json"),
                 target=sha_file(target),source_fold=0,seed=42,new_native_denoises=0,new_confirmation_opened=0)
    print(table.query("metric=='mse' and arm in ('mixed_stage_updates','measured_stage_updates') and reference in @OLD")
               [["arm","reference","effect_pct","file_lo","file_hi"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    configure()
    run()
