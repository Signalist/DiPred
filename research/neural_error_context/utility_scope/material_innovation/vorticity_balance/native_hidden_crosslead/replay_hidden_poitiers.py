"""Evaluate frozen hidden heads on the previously scored Poitiers facility."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from PIL import Image
import torch

from acquire_poitiers import CACHE,sha_file,write
from analyze_alignment import render
from crosslead_hidden import fields_for,model_inputs
from fit_coverage import records
from fit_hidden import load,prediction
from fit_horizon_state import save_receipt
from fit_initial_seed import OUT as FIRST,prediction as first_point,restore as load_first
from fit_measured_scope import SEEDS,format_inputs,with_columns
from fit_medium_transfer import Panel,ROOT as PREVIOUS
from fit_middle_coverage import OUT as DIRECT
import fit_operator
from hidden_cache import Capture
from initial_seed import features as first_features
from poitiers_panel import VELOCITY_RATIO
from regime_data import HISTORY
from replay_activity import build_features
from replay_horizon_external import model
from replay_poitiers import ARCHIVE,FOLD
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"poitiers"
ARMS=("hidden_aligned","clean_fields","hidden_parallel")
STEPS=(480,960)
OLD=("native","simple_refit","ordinary_ridge","fixed_motion","seed_only",
     "joint_by_rate_lead","recurrent_seed_960","parallel_seed_960","immediate_query_960")


def get_observed():
    registration=ARCHIVE/"registration.json"
    issuance=ARCHIVE/"issue.json"
    identity=read_json(issuance)
    tag=sha_file(registration)[:20]
    path=CACHE/f"{tag}-issued.pt"
    assert sha_file(path)==identity["issued_tensor"] and not identity["labels_read"]
    raw=torch.load(path,map_location="cpu",weights_only=False)
    assert "y" not in raw
    return raw,tag,sha_file(issuance)


@torch.inference_mode()
def capture(raw,tag,identity):
    OUT.mkdir(exist_ok=True)
    prior=OUT/"capture.json"
    path=CACHE/f"{tag}-hidden-single-native.pt"
    if prior.exists():
        proof=read_json(prior)
        assert proof["prior_issuance"]==identity and proof["features"]==sha_file(path)
        assert proof["capture_code"]==sha_file(Path(__file__).with_name("hidden_cache.py"))
        return torch.load(path,map_location="cpu",weights_only=True)
    audited=Capture()
    expected=raw["shared"]["native"].cuda()*VELOCITY_RATIO
    x=raw["x"].cuda().contiguous()
    forecast=[audited(batch) for batch in x.split(8)]
    native,clean,hidden=(torch.cat(t) for t in zip(*forecast))
    detail=(native-expected).square().mean((1,2,3,4)).sqrt().cpu()
    assert detail.max()<2e-4,detail.max()
    slots=dict(clean=clean.cpu().half(),hidden=hidden.cpu().half())
    p=path.with_suffix(".partial")
    torch.save(slots,p)
    p.replace(path)
    rows=[dict(file=r["file"],origin=r["origin"],native_parity_rms_m_s=d)
          for r,d in zip(raw["rows"],detail.tolist())]
    pd.DataFrame(rows).to_csv(OUT/"native_parity.csv",index=False)
    write(prior,dict(prior_issuance=identity,features=sha_file(path),cache=path.name,
                     capture_code=sha_file(Path(__file__).with_name("hidden_cache.py")),native_calls=4*len(x),
                     labels_read=0,windows=len(x)))
    print("Poitiers single trajectory captured",len(x),float(detail.max()),flush=True)
    return slots


@torch.inference_mode()
def issue(raw, slots, issue_sha, tag, seeds):
    parts,_=build_features(raw)
    x=raw["x"].cuda().contiguous()
    h=torch.stack([raw["predictions"][str(s)]["strict_full"] for s in SEEDS]).mean(0).cuda()*VELOCITY_RATIO
    parts["refs"]={"native":raw["shared"]["native"].cuda()*VELOCITY_RATIO,HISTORY:h}
    p=model(DIRECT,FOLD,"mixed_direct_motion",fit_operator.restore)
    d=fit_operator.predict(p,format_inputs(parts,"motion"),list(range(len(x))),"solve_aligned").cuda()
    first=model(FIRST/"42",FOLD,"seed_signed",load_first)
    z=first_point(first,first_features(parts,x,d,27890+FOLD),"seed_signed").cuda()
    parts["x"]=x
    parts["rows"]=pd.DataFrame(raw["rows"]).assign(rate=2)
    view=Panel("poitiers_previously_used",parts,d,z)
    input_fields=fields_for(view,tuple(slots[k].to(x) for k in ("clean","hidden")))
    anchor=view.base().cpu()
    items,results={},{}
    for s in seeds:
        loc=ROOT/f"external_source/{s}"
        note=read_json(loc/"receipt.json")
        scale=loc/"scales.pt"
        assert sha_file(scale)==note["scales"]
        norms=tuple(tuple(v.cuda() for v in packet) for packet in torch.load(scale,map_location="cpu",weights_only=True))
        args=model_inputs(input_fields,norms)
        for arm in ARMS:
            path=loc/arm
            assert sha_file(path/"receipt.json")==note["fits"][arm]
            for step in STEPS:
                forecast=anchor+prediction(load(path,step),args[arm],arm)[0]
                assert torch.equal(forecast[:,:,:1],anchor[:,:,:1])
                results[(s,f"{arm}_{step}")]=forecast/VELOCITY_RATIO
                items[f"{s}/{arm}/{step}"]=sha_file(path/f"step{step}.pt")
    path=CACHE/f"{tag}-hidden-issued-{'_'.join(map(str,seeds))}.pt"
    temp=path.with_suffix(".partial")
    torch.save(results,temp)
    temp.replace(path)
    write(OUT/"issuance.json",dict(code=sha_file(__file__),original_issuance=issue_sha,forecasts=sha_file(path),
          captured=sha_file(OUT/"capture.json"), weights=items,target_values_read=0,fold=FOLD,
          actual_dt_s=.10,model_equivalent_dt_s=.04,train_role="measured",seeds=list(seeds)))
    return results


def score(raw, issued, tag, original):
    label=ARCHIVE/"target.json"
    proof=read_json(label)
    path=CACHE/f"{tag}-labels.pt"
    assert proof["labels"]==sha_file(path) and proof["issue"]==original
    assert all(not x["excluded_content"] for x in proof["target_ledger"])
    u=torch.load(path,map_location="cpu",weights_only=True)
    target=SimpleNamespace(rows=raw["rows"],target=u["y"],mask=u["mask"])
    rows=[]
    for (s,arm),p in issued.items():
        rows.extend(dict(r,scope="poitiers_previously_used") for r in records(target,p,"poitiers_measured",arm,0,s))
    utilities=[]
    mask=target.mask.unsqueeze(1)
    spatial=(1,3,4)
    area=2*target.mask.sum((2,3))
    assert (area>0).all()
    for (seed,arm),forecast in issued.items():
        if arm not in ("hidden_aligned_960","hidden_parallel_960"):
            continue
        reference=issued[seed,"clean_fields_960"]
        error=(target.target-reference)*mask
        change=(forecast-reference)*mask
        base_mse=error.square().sum(spatial)/area
        alignment=(2*error*change).sum(spatial)/area
        energy=change.square().sum(spatial)/area
        actual=((forecast-target.target)*mask).square().sum(spatial)/area
        torch.testing.assert_close(actual,base_mse-alignment+energy,rtol=1e-5,atol=3e-9)
        terms=torch.stack((base_mse,alignment,energy,actual),dim=-1)
        utilities.extend(dict(file=r["file"],origin=r["origin"],lead=j,seed=seed,arm=arm,
                              clean_mse=e,twice_alignment=a,energy=d,revised_mse=g)
                         for r,vals in zip(raw["rows"],terms.tolist())
                         for j,(e,a,d,g) in enumerate(vals,1))
    pd.DataFrame(utilities).to_csv(OUT/"signed_vs_clean.csv.gz",index=False,compression=GZIP)
    new=with_columns(pd.DataFrame(rows))
    previous=PREVIOUS/"poitiers"
    old=checked(previous,"physical_leads.csv.gz").query("arm in @OLD")
    table=pd.concat((new,old),ignore_index=True)
    keys=["file","origin","arm","seed"]
    assert not table.duplicated(keys+["lead"]).any() and table.groupby(keys).lead.nunique().eq(20).all()
    table.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    metrics=("mse","dynamic","lag1","lag4","mean_field","first","early5","late5")
    score=[]
    for m in metrics:
        x=table.groupby(["group","file","arm","seed"])[m].mean().groupby(level=[0,1,2]).mean().unstack("arm")
        for arm in ARMS:
            for candidate in (f"{arm}_960",):
                for ref in (*OLD,f"{arm}_480","hidden_parallel_960","clean_fields_960"):
                    if candidate!=ref:
                        score.append(dict(arm=candidate,reference=ref,metric=m,**boot(x[[candidate,ref]],gain)))
    scores=pd.DataFrame(score).drop_duplicates()
    scores.to_csv(OUT/"paired.csv",index=False)
    names={"native":"Native DiPred","simple_refit":"SimpleRes","ordinary_ridge":"Ordinary ridge",
           "recurrent_seed_960":"Previously released recurrent","hidden_aligned_960":"Hidden recurrent",
           "hidden_parallel_960":"Hidden parallel","clean_fields_960":"Clean estimates"}
    p=table[table.arm.isin(names)].groupby(["file","lead","arm","seed"]).mse.mean().groupby(
        level=[0,1,2]).mean().groupby(level=["lead","arm"]).mean().unstack("arm")
    p.to_csv(OUT/"curves.csv")
    render(p,names,OUT/"poitiers")
    assert all(Image.open(f).size==(1500,600) for f in OUT.glob("*.png"))
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),labels=sha_file(label),previous_scores=sha_file(previous/"receipt.json"),
                 forecasts_issued_before_truth=True,existing_development_facility=True,
                 new_native_denoises=4*len(raw["rows"]),new_confirmation_opened=0)
    print(scores.query("arm=='hidden_aligned_960' and metric=='mse'").round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    options=argparse.ArgumentParser(description=__doc__)
    options.add_argument("--capture-only",action="store_true")
    options.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=[42,7,109])
    args=options.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    raw,tag,original=get_observed()
    acquired=capture(raw,tag,original)
    if not args.capture_only:
        prediction_values=issue(raw,acquired,original,tag,args.seeds)
        score(raw,prediction_values,tag,original)
