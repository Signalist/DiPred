"""Use the existing Poitiers source fold for honest cross-facility clock evaluation."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from PIL import Image
import torch

from acquire_poitiers import CACHE as EXTERNAL_CACHE,sha_file,write
from analyze_alignment import render
from crosslead_hidden import fields_for
from fit_band_state import STEPS
from fit_coverage import records
from fit_hidden import load,prediction
from fit_horizon_state import open_cache,save_receipt
from fit_initial_seed import OUT as FIRST,prediction as first_point,restore as load_first
from fit_measured_scope import SEEDS,format_inputs,with_columns
from fit_medium_transfer import Panel,measured_panel
from fit_middle_coverage import OUT as DIRECT
import fit_operator
from fit_poitiers_hidden_source import OUT as PRIOR_FITTED,packed,supplement
from fit_signed_state import inputs
from hidden_cache import HiddenArchive
from initial_inputs import KEYS,fields,fold,sources
from initial_seed import features as first_features
from poitiers_panel import VELOCITY_RATIO
from regime_data import HISTORY
from replay_activity import build_features
from replay_hidden_poitiers import ARCHIVE,FOLD,capture,get_observed
from replay_horizon_external import model
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_components import checked
from score_external import GZIP
from terminal_inputs import packets,terminal
from train_clock import ARMS,fit,frame_parity
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
FITS=ROOT/"clock_external_fit"
OUT=ROOT/"clock_poitiers"
PREVIOUS=ROOT.parent/"native_hidden_crosslead"


def terminal_fields(report,scales):
    q,p=packets(report,scales)
    return q,terminal(p)


def train_source():
    archive=HiddenArchive()
    p,groups,middle,lineage=sources()
    bank=fields((*p.values(),middle))
    _,_,fit_source,panel,legal,ix,scope=fold(p,groups[FOLD],middle,FOLD)
    current=open_cache()["folds"][FOLD]
    assert current["train_rows"]==fit_source["rows"][KEYS].to_dict("records")
    d,w,z,u=(current[k].cuda() for k in ("primary_train","primary_outer","seed_train","seed_outer"))
    source=measured_panel(fit_source,bank,d,z,current["train_rows"])
    held=measured_panel(legal,bank,w,u,current["outer_rows"],inputs(panel,ix),scope)
    more=supplement(archive,(source,held))
    fitted,hold=(packed(p,archive,more) for p in (source,held))
    frame_parity(source)
    frame_parity(held)
    y=source.data["y"]
    base=source.base()
    all_receipts={}
    for seed in SEEDS:
        root=PRIOR_FITTED/str(seed)
        prior=read_json(root/"receipt.json")
        std=root/"scales.pt"
        assert sha_file(std)==prior["scales"]
        scales=tuple(tuple(v.cuda() for v in t) for t in torch.load(std,map_location="cpu",weights_only=True))
        train_input=terminal_fields(fitted,scales)
        test_input=terminal_fields(hold,scales)
        order=read_json(root/"hidden_aligned/order.json")
        assert len(order)==960
        rows=source.data["rows"]
        for batch in order:
            a,b=rows.iloc[batch[::2]],rows.iloc[batch[1::2]]
            assert a[["file","boundary"]].reset_index(drop=True).equals(b[["file","boundary"]].reset_index(drop=True))
            assert a.rate.eq(1).all() and b.rate.eq(2).all()
        wrong=[[1,2,3,0] for _ in order]
        directory=FITS/str(seed)
        directory.mkdir(exist_ok=True,parents=True)
        definition=directory/"definition.json"
        setup=dict(code=sha_file(__file__),registered_source=lineage,prior=sha_file(root/"receipt.json"),
                   role="same measured fold as prior Poitiers comparisons",steps=list(STEPS),seed=seed,
                   source_auxiliary=sha_file(PRIOR_FITTED/"captured.json"))
        if not definition.exists():
            write(definition,setup)
        assert read_json(definition)==setup
        arms={}
        for arm in ARMS:
            path=directory/arm
            path.mkdir(exist_ok=True)
            fit(path,arm,train_input,base,y,order,wrong,seed,sha_file(definition),[(held,test_input)])
            arms[arm]=sha_file(path/"receipt.json")
            print("Poitiers source clock head",seed,arm,flush=True)
        save_receipt(directory,"receipt.json",definition=sha_file(definition),fits=arms,updates=len(arms)*960,
                     new_native_denoises=0,new_confirmation_opened=0)
        all_receipts[str(seed)]=sha_file(directory/"receipt.json")
    return all_receipts


@torch.inference_mode()
def issue(raw,features,old_sha,tag):
    p,_=build_features(raw)
    x=raw["x"].cuda().contiguous()
    h=torch.stack([raw["predictions"][str(s)]["strict_full"] for s in SEEDS]).mean(0).cuda()*VELOCITY_RATIO
    p["refs"]={"native":raw["shared"]["native"].cuda()*VELOCITY_RATIO,HISTORY:h}
    old=model(DIRECT,FOLD,"mixed_direct_motion",fit_operator.restore)
    d=fit_operator.predict(old,format_inputs(p,"motion"),list(range(len(x))),"solve_aligned").cuda()
    first=model(FIRST/"42",FOLD,"seed_signed",load_first)
    z=first_point(first,first_features(p,x,d,27890+FOLD),"seed_signed").cuda()
    p.update(x=x,rows=pd.DataFrame(raw["rows"]).assign(rate=2))
    panel=Panel("poitiers",p,d,z)
    values=fields_for(panel,tuple(features[k].to(x) for k in ("clean","hidden")))
    baseline=panel.base().cpu()
    outputs,weights={},{}
    for seed in SEEDS:
        root=PRIOR_FITTED/str(seed)
        std=root/"scales.pt"
        assert sha_file(std)==read_json(root/"receipt.json")["scales"]
        norms=tuple(tuple(v.cuda() for v in t) for t in torch.load(std,map_location="cpu",weights_only=True))
        q=terminal_fields(values,norms)
        fit=FITS/str(seed)
        for arm in ARMS:
            path=fit/arm
            assert sha_file(path/"receipt.json")==read_json(fit/"receipt.json")["fits"][arm]
            for step in STEPS:
                result=baseline+prediction(load(path,step),q,arm)[0]
                assert torch.equal(result[:,:,0],baseline[:,:,0])
                outputs[(seed,arm,step)]=result/VELOCITY_RATIO
                weights[f"{seed}/{arm}/{step}"]=sha_file(path/f"step{step}.pt")
    path=EXTERNAL_CACHE/f"{tag}-clock-contrast-issued.pt"
    tmp=path.with_suffix(".partial")
    torch.save(outputs,tmp)
    tmp.replace(path)
    OUT.mkdir(exist_ok=True)
    write(OUT/"issue.json",dict(issued_predictions=sha_file(path),cache=path.name,weights=weights,
                               original_issuance=old_sha,target_values_read=0,facility_previously_scored=True))
    return outputs


def score(raw,tag,original,forecast,training):
    label=ARCHIVE/"target.json"
    proof=read_json(label)
    path=EXTERNAL_CACHE/f"{tag}-labels.pt"
    assert sha_file(path)==proof["labels"] and proof["issue"]==original
    assert all(not record["excluded_content"] for record in proof["target_ledger"])
    raw_y=torch.load(path,map_location="cpu",weights_only=True)
    t=SimpleNamespace(rows=raw["rows"],target=raw_y["y"],mask=raw_y["mask"])
    output=[]
    for (seed,arm,step),value in forecast.items():
        named=f"{arm}_{step}"
        output.extend(dict(s,scope="poitiers_previously_used") for s in records(t,value,"poitiers_measured",named,0,seed))
    a=with_columns(pd.DataFrame(output))
    old_path=PREVIOUS/"poitiers"
    refs=("strong_fixed","fixed_motion","native","simple_refit","recurrent_seed_960",
          "hidden_aligned_960","ordinary_ridge","joint_by_rate_lead")
    b=checked(old_path,"physical_leads.csv.gz").query("arm in @refs")
    data=pd.concat((a,b),ignore_index=True)
    keys=["file","origin","arm","seed","lead"]
    assert not data.duplicated(keys).any() and data.groupby(keys[:-1]).lead.nunique().eq(20).all()
    data.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    report=[]
    for m in ("mse","dynamic","lag1","lag4","first","early5","late5","mean_field"):
        scores=data.groupby(["group","file","arm","seed"])[m].mean().groupby(level=[0,1,2]).mean().unstack("arm")
        for ref in (*b.arm.unique(),"clock_ordinary_960","clock_wrong_960","clock_matched_480"):
            report.append(dict(metric=m,arm="clock_matched_960",reference=ref,
                               **boot(scores[["clock_matched_960",ref]],gain)))
    pd.DataFrame(report).to_csv(OUT/"paired.csv",index=False)
    names={"native":"Native DiPred","simple_refit":"SimpleRes","fixed_motion":"Frozen strong direct",
           "hidden_aligned_960":"Previous recurrent readout","clock_ordinary_960":"Ordinary MSE",
           "clock_matched_960":"Physical-clock contrast","clock_wrong_960":"Mismatched-clock contrast"}
    curve=data[data.arm.isin(names)].groupby(["file","lead","arm","seed"]).mse.mean().groupby(level=[0,1,2]).mean()
    points=curve.groupby(level=["lead","arm"]).mean().unstack("arm")
    render(points,names,OUT/"poitiers")
    points.to_csv(OUT/"curves.csv")
    assert all(Image.open(x).size==(1500,600) for x in OUT.glob("*.png"))
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),source_weights=training,
                 previous_score=sha_file(old_path/"receipt.json"),labels=sha_file(label),
                 forecasts_issued_before_truth=True,new_native_denoises=0,new_confirmation_opened=0)
    print(pd.DataFrame(report).query("metric=='mse'").round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    configure()
    originals=train_source()
    raw,tag,original=get_observed()
    assert (PREVIOUS/"poitiers/capture.json").exists()
    result=issue(raw,capture(raw,tag,original),original,tag)
    score(raw,tag,original,result,originals)
