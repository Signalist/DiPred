"""Replay the trained heads on the archived masked Poitiers PIV windows."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from stage_refinement_fields import HERE,MIXED,PREVIOUS,SEEDS,atomic_bank,filestamp,trusted_bank

OUT=HERE/"poitiers"
ADDITIVE=HERE.parent/"context_conditioned_writes"/"poitiers"
sys.path.insert(0,str(MIXED))
from stress_poitiers import OLD,old_data


@torch.no_grad()
def freeze():
    from acquire_poitiers import sha_file
    from dataset_v5 import LOCAL
    from episode_data import Support
    from fit_measured_scope import OUT as MEASURED_FIT
    from fit_operator import predict,restore
    from issue_history_response import PureHistory
    from issue_source_anchors import reference_batch
    from local_context_operator import observed_features,pool,query_features
    from poitiers_panel import VELOCITY_RATIO
    from train_prefix import configure

    configure()
    torch.set_num_threads(4)
    q,stamp,_=old_data()
    old=json.loads((ADDITIVE/"issue.json").read_text())
    frozen=LOCAL/"mixed_piv_state"/old["tensor"]
    assert sha_file(frozen)==old["sha256"] and old["no_target_read"]
    add=torch.load(frozen,map_location="cpu",weights_only=True)["local_additive"]
    x=q["x"].cuda().contiguous()
    prior=torch.stack([q["predictions"][str(s)]["strict_full"] for s in SEEDS]).mean(0)
    b,h,u=(z.cuda()*VELOCITY_RATIO for z in (q["shared"]["native"],prior,q["shared"]["strong_state_history"]))
    anchor=PureHistory(0)
    blocks=[]
    for a,b0,h0,u0 in zip(*(v.split(2) for v in (x,b,h,u))):
        blocks.append(reference_batch(a,2,b0,h0,u0,[anchor])[0])
    centre=torch.cat(blocks).cuda()[:,0]
    helper=Support()
    a,e=(torch.cat(parts) for parts in zip(*(observed_features(a,helper) for a in x.split(8))))
    v,d=query_features(x,centre,h,b,x.new_full((len(x),),2))
    velocity=torch.cat([x[:,:,t:t+4]-x[:,:,t-1:t+3] for t in (8,12,16)],dim=2)
    m=pool(velocity)
    m=m*(e.square().mean(dim=2,keepdim=True).sqrt()/m.square().mean(dim=2,keepdim=True).sqrt().clamp_min(1e-8))
    packet=dict(c=centre,features=(a,m,v,d))
    spec,lookup={},{}
    for s in SEEDS:
        parent=MEASURED_FIT/str(s)
        locked=json.loads((parent/"receipt.json").read_text())
        head=parent/"3"/"expanded_motion"
        assert sha_file(head/"receipt.json")==locked["fits"]["3/expanded_motion"]
        spec[str(s)]=predict(restore(head,480),packet,list(range(len(x))),"solve_aligned").cpu()/VELOCITY_RATIO
        lookup[str(s)]=sha_file(head/"step480.pt")
    shared=dict(x=x.cpu(),b=b.cpu(),v=q["shared"]["strong_direct"]*VELOCITY_RATIO,
                simple=q["shared"]["simple_refit"]*VELOCITY_RATIO)
    atomic_bank("poitiers_inputs",dict(raw=shared,rows=q["rows"],specialist=spec,additive=add),
                issued=stamp,known_additive=filestamp(ADDITIVE/"issue.json"),
                specialist=lookup,scale=VELOCITY_RATIO,new_native_denoises=0,used_future=False)
    print("Reproduced shared endpoint fields on 35 archived Poitiers windows",flush=True)


@torch.inference_mode()
def predict_only(seeds,arms):
    from fit_dynamic import setup
    from piv_bridge import common

    from fit_field_refinement import OUT as MODELS,predict
    from refinement_net import build

    setup()
    p,receipt=trusted_bank("poitiers_inputs")
    rate=np.full(len(p["rows"]),2)
    q=common(pd.DataFrame(dict(rate=rate)),p["raw"])
    ratio=receipt["scale"]
    outputs={}
    for seed in seeds:
        k=str(seed)
        fields=build(q["x"],q["signed"],rate,q["native"],p["specialist"][k]*ratio,p["additive"][k]*ratio)
        outputs[f"{seed}/fixed_half"]=fields.mean.cpu()/ratio
        outputs[f"{seed}/motion_specialist"]=p["specialist"][k]
        outputs[f"{seed}/native_additive"]=p["additive"][k]
        for arm in arms:
            if arm in ("matched_ridge","matched_ridge_unsigned","uniform_scale","two_band_scale"):
                from ridge_field_refinement import OUT as RIDGE,forecast
                if arm!="matched_ridge_unsigned":
                    p_=fields
                    file=RIDGE/k/"3"/"fit.pt"
                else:
                    from ridge_signature_check import OUT as SIG,no_sign
                    p_=no_sign(fields)
                    file=SIG/k/"3"/"fit_unsigned.pt"
                result=forecast(p_,torch.load(file,map_location="cpu",weights_only=True)["coefficient"].cuda())
                if arm in ("uniform_scale","two_band_scale"):
                    from calibrate_refinement_action import OUT as CALIBRATION
                    cal=json.loads((CALIBRATION/str(seed)/"3"/"receipt.json").read_text())["scale_coefficients"]
                    factor=cal["full"] if arm=="uniform_scale" else result.new_tensor(
                        [cal["early"]]*5+[cal["late"]]*15).view(1,1,20,1,1)
                    result=fields.mean+(result-fields.mean)*factor
            else:
                file=MODELS/k/"3"/arm/"step144.pt"
                result,_,_=predict(fields,arm,file)
            outputs[f"{seed}/{arm}"]=result.cpu()/ratio
    atomic_bank("poitiers_predictions",dict(fields=outputs,rows=p["rows"]),frozen_source=filestamp(HERE/"source"/"poitiers_inputs.json"),
               heads=list(arms),seeds=list(seeds),checkpoint=144,read_future=False,new_native_denoises=0)


def assess():
    from acquire_poitiers import sha_file,write
    from sampling_context.score_context import boot,gain
    from score_external import GZIP,measurements

    torch.set_num_threads(4)
    p,locked=trusted_bank("poitiers_predictions")
    old,truth_stamp,future=old_data(True)
    assert p["rows"]==old["rows"] and not locked["read_future"]
    rows=[]
    for name,f in p["fields"].items():
        seed,arm=name.split("/")
        rows.extend(measurements(old["rows"],arm,int(seed),f,future["y"],future["mask"]))
    raw=pd.DataFrame(rows)
    immediate=PREVIOUS/"specialist_poitiers"
    receipt=json.loads((immediate/"receipt.json").read_text())
    point=immediate/"physical_leads.csv.gz"
    assert sha_file(point)==receipt["products"][point.name]
    hist=pd.read_csv(point).query('arm=="fixed_half"')
    baseline=raw.query('arm=="fixed_half"')
    k=["file","origin","lead","seed"]
    pair=baseline.merge(hist,on=k,validate="one_to_one",suffixes=("","_old"))
    assert len(pair)==len(baseline)
    np.testing.assert_allclose(pair.mse,pair.mse_old,rtol=6e-6,atol=3e-9)
    prior=pd.read_csv(OLD/"physical_leads.csv.gz")
    data=pd.concat((raw,prior[prior.arm.isin(("ordinary_ridge","native","simple_refit"))][raw.columns]),ignore_index=True)
    assert not data.duplicated(["file","origin","arm","seed","lead"]).any()
    for name,mask in (("first",data.lead.eq(1)),("early5",data.lead.le(5)),("late5",data.lead.ge(16))):
        data.loc[mask,name]=data.loc[mask,"mse"]
    parts=[]
    for metric in ("mse","first","early5","late5","mean_field","dynamic","lag1","lag4"):
        table=data.groupby(["file","group","arm","seed"])[metric].mean().groupby(level=[0,1,2]).mean().unstack()
        for arm in locked["heads"]:
            for other in table.columns.difference([arm]):
                parts.append(dict(arm=arm,reference=other,metric=metric,**boot(table[[arm,other]],gain)))
    OUT.mkdir(exist_ok=True)
    stats=pd.DataFrame(parts)
    stats.to_csv(OUT/"paired.csv",index=False)
    data.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    write(OUT/"receipt.json",dict(predictions=sha_file(HERE/"source"/"poitiers_predictions.json"),
               prior_half_parity=True,truth=truth_stamp,code=sha_file(Path(__file__)),seeds=locked["seeds"],
               new_native_denoises=0,new_confirmation_opened=0,
               products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))
    print(stats.query('metric=="mse" and reference in ["fixed_half","ordinary_ridge"]').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","predict","assess"))
    p.add_argument("--seeds",nargs="+",type=int,default=[42])
    p.add_argument("--arms",nargs="+",default=["direct","outside","span","unsigned_outside"])
    options=p.parse_args()
    if options.phase=="freeze":
        freeze()
    elif options.phase=="predict":
        predict_only(options.seeds,options.arms)
    else:
        assess()
