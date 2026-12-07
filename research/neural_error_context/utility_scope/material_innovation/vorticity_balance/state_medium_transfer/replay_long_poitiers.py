"""Replay the fixed long-budget heads on the already-opened Poitiers archive."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from PIL import Image
import torch

from acquire_poitiers import CACHE, sha_file, write
from analyze_alignment import render
from budget_private import OUT as BUDGET
from fit_coverage import records
from fit_direct_control import OUT as IMMEDIATE, DirectQuery
from fit_horizon_state import fixed_forecast, save_receipt
from fit_initial_seed import OUT as FIRST, prediction as seed_predict, restore as load_first
from fit_measured_scope import SEEDS, format_inputs, with_columns
from fit_middle_coverage import OUT as DIRECT
import fit_operator
from fit_private import OUT as PRIVATE, predict, load
from frame_reference import predict as predict_coeff
from initial_seed import features as first_features
from matched_reference import OUT as REF
from poitiers_panel import VELOCITY_RATIO
from private_state import features
from regime_data import HISTORY
from replay_activity import build_features
from replay_horizon_external import model
from replay_poitiers import ARCHIVE, FOLD
from replicate_long import ROOT as REPLICATION
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_external import GZIP
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"poitiers"
ARMS=("parallel_seed","recurrent_seed","immediate_query")


def head_location(seed,arm,step):
    if step==960:
        folder=BUDGET if seed==42 else REPLICATION/str(seed)
        index=f"{FOLD}/{arm}"
    elif arm=="immediate_query":
        folder=IMMEDIATE/str(seed)
        index=str(FOLD)
    else:
        folder=PRIVATE/"main"/str(seed)
        index=f"{FOLD}/{arm}"
    val=folder/index
    assert sha_file(val/"receipt.json")==read_json(folder/"receipt.json")["fits"][index]
    return val


def direct_delta(folder,batch,step):
    path=folder/f"step{step}.pt"
    assert sha_file(path)==read_json(folder/"receipt.json")["products"][path.name]
    net=DirectQuery().cuda().eval()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return torch.cat([net(*a)[0].cpu() for a in zip(*(v.split(8) for v in batch))])


@torch.inference_mode()
def run():
    configure()
    OUT.mkdir(exist_ok=True)
    registration,issue=ARCHIVE/"registration.json",ARCHIVE/"issue.json"
    issued=read_json(issue)
    tag=sha_file(registration)[:20]
    p=CACHE/f"{tag}-issued.pt"
    assert sha_file(p)==issued["issued_tensor"] and not issued["labels_read"]
    raw=torch.load(p,map_location="cpu",weights_only=False)
    assert "y" not in raw
    part,rates=build_features(raw)
    x=raw["x"].cuda().contiguous()
    part["refs"]={"native":raw["shared"]["native"].cuda()*VELOCITY_RATIO,
                  HISTORY:torch.stack([raw["predictions"][str(s)]["strict_full"] for s in SEEDS]).mean(0).cuda()*VELOCITY_RATIO}
    net=model(DIRECT,FOLD,"mixed_direct_motion",fit_operator.restore)
    d=fit_operator.predict(net,format_inputs(part,"motion"),list(range(len(x))),"solve_aligned").cuda()
    initial=model(FIRST/"42",FOLD,"seed_signed",load_first)
    z=seed_predict(initial,first_features(part,x,d,27890+FOLD),"seed_signed").cuda()
    base=fixed_forecast(d,z).cpu()
    cues=features(part,x,z,d,rates)
    coefficients=REF/"weights.json"
    assert sha_file(coefficients)==read_json(REF/"receipt.json")["products"][coefficients.name]
    w=next(r["coeff"] for r in read_json(coefficients) if r["fold"]==FOLD and r["arm"]=="joint_by_rate_lead")
    g=predict_coeff(cues[0],d.new_tensor(w),rates).cpu()
    joint=torch.cat((base[:,:,:1],base[:,:,1:]+g[:,:,1:]),dim=2)
    forecasts={(42,key):raw["shared"][key] for key in ("native","simple_refit","ordinary_ridge")}
    forecasts.update({(42,k):v/VELOCITY_RATIO for k,v in (("fixed_motion",d.cpu()),("seed_only",base),("joint_by_rate_lead",joint))})
    weights={}
    for seed in SEEDS:
        for step in (480,960):
            for arm in ARMS:
                path=head_location(seed,arm,step)
                weights[f"{seed}/{step}/{arm}"]=sha_file(path/f"step{step}.pt")
                if arm=="immediate_query":
                    change=direct_delta(path,cues,step)
                else:
                    change,_=predict(load(path,step),cues,arm)
                value=base+change
                assert torch.equal(value[:,:,0],base[:,:,0])
                forecasts[seed,f"{arm}_{step}"]=value/VELOCITY_RATIO
    write(OUT/"issuance.json",dict(protocol=sha_file(ROOT/"POITIERS_PROTOCOL.md"),inputs=sha_file(issue),
          fold=FOLD,model_dt_s=.04,actual_dt_s=.10,weights=weights,target_values_read=0))
    label_note=ARCHIVE/"target.json"
    truth=read_json(label_note)
    label=CACHE/f"{tag}-labels.pt"
    assert truth["labels"]==sha_file(label) and truth["issue"]==sha_file(issue)
    assert all(not entry["excluded_content"] for entry in truth["target_ledger"])
    archive=torch.load(label,map_location="cpu",weights_only=True)
    target=SimpleNamespace(rows=raw["rows"],target=archive["y"],mask=archive["mask"])
    rows=[dict(r,scope="poitiers_previously_used") for (seed,arm),v in forecasts.items()
          for r in records(target,v,"poitiers_measured",arm,0,seed)]
    y0=target.target
    base0=forecasts[42,"seed_only"]
    references={"seed_only":base0,"joint_by_rate_lead":forecasts[42,"joint_by_rate_lead"]}
    terms=[]
    for (seed,arm),pred in forecasts.items():
        if not arm.endswith(("_480","_960")):
            continue
        for ref,center in references.items():
            support=archive["mask"].unsqueeze(1)
            delta=(pred-center)*support
            e=(y0-center)*support
            spatial=(1,3,4)
            area=archive["mask"].sum((2,3))*2
            dot=(2*delta*e).sum(spatial)/area
            energy=delta.square().sum(spatial)/area
            total=e.square().sum(spatial)/area
            changed=((pred-y0)*support).square().sum(spatial)/area
            assert (total-dot+energy-changed).abs().max()<1e-8
            for row,vals in zip(raw["rows"],torch.stack((total,dot,energy),dim=-1).tolist()):
                terms.extend(dict(file=row["file"],origin=row["origin"],seed=seed,arm=arm,reference=ref,
                                  lead=j,reference_mse=t,twice_dot=dot,energy=g)
                             for j,(t,dot,g) in enumerate(vals,1))
    scores=with_columns(pd.DataFrame(rows))
    assert scores.groupby(["file","origin","seed","arm"]).lead.nunique().eq(20).all()
    scores.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(terms).to_csv(OUT/"signed_utility.csv.gz",index=False,compression=GZIP)
    result=[]
    for metric in ("mse","dynamic","lag1","lag4","mean_field","first","early5","late5"):
        risks=scores.groupby(["group","file","arm"])[metric].mean().unstack("arm")
        for a in ARMS:
            for ref in (a+"_480","fixed_motion","seed_only","ordinary_ridge","joint_by_rate_lead","recurrent_seed_960","parallel_seed_960","immediate_query_960"):
                if ref == a+"_960":
                    continue
                result.append(dict(arm=a+"_960",reference=ref,metric=metric,**boot(risks[[a+"_960",ref]],gain)))
    pd.DataFrame(result).to_csv(OUT/"paired.csv",index=False)
    names={"native":"Native DiPred","simple_refit":"SimpleRes","ordinary_ridge":"Ordinary ridge",
           "joint_by_rate_lead":"Joint source fit","fixed_motion":"Frozen direct",
           "recurrent_seed_960":"Recurrent private state","parallel_seed_960":"Parallel private state",
           "immediate_query_960":"Direct query"}
    v=scores[scores.arm.isin(names)].groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
    assert v.index.tolist()==list(range(1,21))
    v.to_csv(OUT/"curves.csv")
    render(v,names,OUT/"poitiers")
    assert all(Image.open(f).size==(1500,600) for f in OUT.glob("*.png"))
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),labels=sha_file(label_note),
                 forecasts_issued_before_targets=True,windows=len(raw["rows"]),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
