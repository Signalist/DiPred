"""Replay preselected private-state heads on the prior-used Poitiers archive."""

from types import SimpleNamespace

import pandas as pd
from PIL import Image
import torch

from acquire_poitiers import CACHE, sha_file
from analyze_alignment import render
from detail_state import features as detail_features
from fit_coverage import records
from fit_detail import OUT as DETAIL, predict as detail_predict, load as load_detail
from fit_horizon_state import fixed_forecast, save_receipt
from fit_initial_seed import OUT as FIRST, prediction as seed_predict, restore as load_first
from fit_measured_scope import SEEDS, format_inputs, with_columns
from fit_middle_coverage import OUT as DIRECT
import fit_operator
from fit_private import OUT as PRIVATE, ROOT, predict, load
from frame_reference import predict as predict_coeff
from initial_seed import features as first_features
from matched_reference import OUT as REF, fixed_pairs
from poitiers_panel import VELOCITY_RATIO
from private_state import features
from regime_data import HISTORY
from replay_activity import build_features
from replay_horizon_external import model
from replay_poitiers import ARCHIVE,FOLD
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_external import GZIP
from train_prefix import configure

OUT = ROOT/"poitiers"
LABELS = {"native":"Native DiPred","simple_refit":"SimpleRes","ordinary_ridge":"Ordinary ridge",
          "fixed_motion":"Frozen direct","joint_by_rate_lead":"Joint source fit",
          "parallel_seed":"Parallel private state","recurrent_seed":"Recurrent private state",
          "detail_aligned":"Aligned fine detail"}


@torch.inference_mode()
def run():
    configure()
    OUT.mkdir(exist_ok=True)
    registration, issue = ARCHIVE/"registration.json", ARCHIVE/"issue.json"
    receipt = read_json(issue)
    tag=sha_file(registration)[:20]
    p=CACHE/f"{tag}-issued.pt"
    assert sha_file(p)==receipt["issued_tensor"] and not receipt["labels_read"]
    raw=torch.load(p,map_location="cpu",weights_only=False)
    assert "y" not in raw
    part, rates=build_features(raw)
    x=raw["x"].cuda().contiguous()
    part["refs"]={"native":raw["shared"]["native"].cuda()*VELOCITY_RATIO,
                  HISTORY:torch.stack([raw["predictions"][str(seed)]["strict_full"] for seed in SEEDS]).mean(0).cuda()*VELOCITY_RATIO}
    direct_head=model(DIRECT,FOLD,"mixed_direct_motion",fit_operator.restore)
    d=fit_operator.predict(direct_head,format_inputs(part,"motion"),list(range(len(x))),"solve_aligned").cuda()
    init=model(FIRST/"42",FOLD,"seed_signed",load_first)
    u=seed_predict(init,first_features(part,x,d,27890+FOLD),"seed_signed").cuda()
    base=fixed_forecast(d,u).cpu()
    pack=features(part,x,u,d,rates)
    fine=detail_features(part,x,u,d,rates,74027+FOLD)
    reference=REF/"weights.json"
    assert sha_file(reference)==read_json(REF/"receipt.json")["products"][reference.name]
    w=next(r["coeff"] for r in read_json(reference) if r["fold"]==FOLD and r["arm"]=="joint_by_rate_lead")
    delta=predict_coeff(pack[0],d.new_tensor(w),rates)
    joint=torch.cat((base[:,:,:1],d[:,:,1:].cpu()+delta[:,:,1:].cpu()),dim=2)
    forecasts=[(42,key,raw["shared"][key]) for key in ("native","simple_refit","ordinary_ridge")]
    forecasts.extend((42,kind,out/VELOCITY_RATIO) for kind,out in (("fixed_motion",d.cpu()),("seed_only",base),("joint_by_rate_lead",joint)))
    for seed in SEEDS:
        for arm in ("parallel_seed","recurrent_seed","recurrent_motion"):
            head=model(PRIVATE/"main"/str(seed),FOLD,arm,load)
            change,_=predict(head,pack,arm)
            forecasts.append((seed,arm,(base+change)/VELOCITY_RATIO))
    for arm in ("detail_aligned","detail_misplaced","detail_motion"):
        head=model(DETAIL/"42",FOLD,arm,load_detail)
        forecasts.append((42,arm,(base+detail_predict(head,fine,arm))/VELOCITY_RATIO))

    # Every forecast above is complete before the separate evaluation labels are read.
    target_note=ARCHIVE/"target.json"
    tgt=read_json(target_note)
    labels=CACHE/f"{tag}-labels.pt"
    assert tgt["labels"]==sha_file(labels) and tgt["issue"]==sha_file(issue)
    assert all(not record["excluded_content"] for record in tgt["target_ledger"])
    known=torch.load(labels,map_location="cpu",weights_only=True)
    batch=SimpleNamespace(rows=raw["rows"],target=known["y"],mask=known["mask"])
    rows=[dict(r,scope="poitiers_previously_used") for seed,scope,value in forecasts
          for r in records(batch,value,"poitiers_measured",scope,0,seed)]
    logs=with_columns(pd.DataFrame(rows))
    assert logs.groupby(["file","origin","arm","seed"]).lead.nunique().eq(20).all()
    logs.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pairs=tuple((a,b) for a in ("parallel_seed","recurrent_seed","detail_aligned") for b in
          ("native","simple_refit","ordinary_ridge","joint_by_rate_lead","fixed_motion","seed_only",
           "parallel_seed","recurrent_motion","detail_misplaced") if a!=b)
    results=[]
    for metric in ("mse","dynamic","lag1","lag4","mean_field","first","early5","late5"):
        risks=logs.groupby(["group","file","arm"])[metric].mean().unstack("arm")
        for a,b in pairs:
            results.append(dict(arm=a,reference=b,metric=metric,**boot(risks[[a,b]],gain)))
    summary=pd.DataFrame(results)
    summary.to_csv(OUT/"paired.csv",index=False)
    scores=logs[logs.arm.isin(LABELS)].groupby(["file","arm","lead"]).mse.mean()
    points=scores.groupby(level=["arm","lead"]).mean().unstack("arm")
    assert points.index.tolist()==list(range(1,21))
    points.to_csv(OUT/"curves.csv")
    render(points,LABELS,OUT/"poitiers")
    assert all(Image.open(f).size==(1500,600) for f in OUT.glob("*.png"))
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),issued=sha_file(issue),labels=sha_file(target_note),
                 model_dt_s=.04,actual_dt_s=.10,windows=len(raw["rows"]),new_native_denoises=0,
                 members=len({r["file"] for r in raw["rows"]}),new_confirmation_opened=0)


if __name__=="__main__":
    run()
