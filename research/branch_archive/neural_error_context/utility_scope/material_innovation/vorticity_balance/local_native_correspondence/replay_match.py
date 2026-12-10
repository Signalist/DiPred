"""Score fixed source heads on the previously opened Poitiers flow."""
from types import SimpleNamespace

import pandas as pd
from PIL import Image
import torch

from acquire_poitiers import CACHE,sha_file,write
from analyze_alignment import render
from balanced_match import MODES as BALANCED
from fit_balance import restore as load_balance
from fit_coverage import records
from fit_episode import infer
from fit_horizon_state import save_receipt
from fit_match import ROOT,load,predict
from fit_measured_scope import with_columns
from issue_match import MatchIssuer
from issue_source_anchors import reference_batch
from local_match import ARMS
from poitiers_panel import VELOCITY_RATIO
from replay_hidden_poitiers import ARCHIVE,OUT as ISSUED,capture,get_observed
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_components import checked
from score_external import GZIP
from signed_match import MODES as SIGNED,SignedMatcher
from train_prefix import configure

OUT=ROOT/"facility"
ROLES=("mixed","measured")
OLD=("native","simple_refit","fixed_motion","ordinary_ridge","joint_by_rate_lead","recurrent_seed_960")
PLOT=dict(native="Native",simple_refit="SimpleRes",joint_by_rate_lead="Strong learned combination",
          mixed_match_anchor="Mixed frozen anchor",mixed_patch_match="Mixed local match",
          measured_match_anchor="Measured frozen anchor",measured_patch_match="Measured local match")


def restore_signed(where,step):
    path=where/f"step{step}.pt"
    assert sha_file(path)==read_json(where/"receipt.json")["products"][path.name]
    net=SignedMatcher().cuda().eval()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net


@torch.no_grad()
def issue(raw,tag,identity,captured):
    x=raw["x"].cuda().contiguous()
    b=raw["shared"]["native"].to(x)*VELOCITY_RATIO
    h=torch.stack([t["strict_full"] for t in raw["predictions"].values()]).mean(0).to(x)*VELOCITY_RATIO
    u=raw["shared"]["strong_state_history"].to(x)*VELOCITY_RATIO
    workers={role:MatchIssuer(0,role,"patch_match") for role in ROLES}
    c=torch.cat([reference_batch(a,2,k,l,v,[workers["mixed"].pure])[0][:,0]
                 for a,k,l,v in zip(x.split(8),b.split(8),h.split(8),u.split(8))]).to(x)
    rows=pd.DataFrame(raw["rows"]).assign(rate=2)
    p=workers["mixed"].bind(x,2,(b,h,c),rows)
    packet=tuple(captured[key].to(x) for key in ("clean","hidden"))
    forecasts,weights={},{}
    for role,engine in workers.items():
        data=engine.inputs(p,packet)
        base=data.anchor.cpu()
        forecasts[f"{role}_match_anchor"]=base/VELOCITY_RATIO
        forecasts[f"{role}_direct_moment"]=(base+infer(engine.net,data.episode,"direct_moment").cpu())/VELOCITY_RATIO
        weights[role]=engine.forecast_weights.copy()
        for family,modes,loader in (("fits",ARMS,load),("balance",BALANCED,load_balance),("signed",SIGNED,restore_signed)):
            folder=ROOT/family/f"{role}_42"
            for arm in modes:
                path=folder/"0"/arm
                assert sha_file(path/"receipt.json")==read_json(folder/"receipt.json")["fits"][f"0/{arm}"]
                net=engine.matcher if arm=="patch_match" else loader(path,480)
                forecasts[f"{role}_{arm}"]=(base+predict(net,data,arm)[0])/VELOCITY_RATIO
                weights[role][arm]=sha_file(path/"step480.pt")
    location=CACHE/f"{tag}-local-native-correspondence-42-f0-issued.pt"
    temp=location.with_suffix(".partial")
    torch.save(forecasts,temp)
    temp.replace(location)
    write(OUT/"issue.json",dict(code=sha_file(__file__),archived_native=identity,tensor=sha_file(location),
                               cache=location.name,weights=weights,fold=0,seed=42,windows=len(x),actual_dt_s=.10,
                               equivalent_source_dt_s=.04,future_labels_read=0))
    return forecasts


def run():
    torch.backends.cuda.matmul.allow_tf32=False
    raw,tag,identity=get_observed()
    assert (ISSUED/"capture.json").exists()  # The requested replay must reuse exactly this trajectory.
    captured=capture(raw,tag,identity)
    OUT.mkdir(exist_ok=True)
    fixed=issue(raw,tag,identity,captured)
    target=ARCHIVE/"target.json"
    spec=read_json(target)
    path=CACHE/f"{tag}-labels.pt"
    assert sha_file(path)==spec["labels"] and spec["issue"]==identity
    assert not any(r["excluded_content"] for r in spec["target_ledger"])
    truth=torch.load(path,map_location="cpu",weights_only=True)
    view=SimpleNamespace(rows=raw["rows"],target=truth["y"],mask=truth["mask"])
    result=[dict(r,scope="poitiers_previously_used") for a,p in fixed.items()
            for r in records(view,p,"poitiers_measured",a,0,42)]
    former=checked(ISSUED,"physical_leads.csv.gz").query("arm in @OLD")
    new=with_columns(pd.DataFrame(result))
    data=pd.concat((new,former),ignore_index=True)
    key=["file","origin","arm","seed"]
    assert not data.duplicated(key+["lead"]).any() and data.groupby(key).lead.nunique().eq(20).all()
    data.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    rows=[]
    for metric in ("mse","dynamic","lag1","lag4","mean_field","first","early5","late5"):
        by=data.groupby(["group","file","arm","seed"])[metric].mean().groupby(level=[0,1,2]).mean().unstack()
        nominees=("patch_match","balanced_aligned","signed_patch")
        for main in (f"{r}_{x}" for r in ROLES for x in nominees):
            for against in (k for k in by if k!=main):
                rows.append(dict(arm=main,reference=against,metric=metric,**boot(by[[main,against]],gain)))
    report=pd.DataFrame(rows)
    report.to_csv(OUT/"paired.csv",index=False)
    lead=data[data.arm.isin(PLOT)].groupby(["file","arm","lead","seed"]).mse.mean().groupby(level=[0,1,2]).mean()
    curve=lead.groupby(level=[1,2]).mean().unstack("arm")
    assert curve.index.tolist()==list(range(1,21))
    render(curve,PLOT,OUT/"poitiers")
    assert all(Image.open(p).size==(1500,600) for p in OUT.glob("*.png"))
    curve.to_csv(OUT/"curves.csv")
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),cached_native=sha_file(ISSUED/"capture.json"),
                 previous_development=True,target=sha_file(target),new_native_denoises=0,new_confirmation_opened=0)
    print(report.query("metric=='mse' and arm in ('measured_patch_match','mixed_patch_match')")
                [["arm","reference","effect_pct","file_lo","file_hi"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    configure()
    run()
