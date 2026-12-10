"""Replay the fixed half blend on previously opened masked Poitiers cases."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
MIXED=HERE.parent/"mixed_piv_state"
ADDITIVE=HERE.parent/"context_conditioned_writes"/"poitiers"
OUT=HERE/"specialist_poitiers"
ARM="expanded_motion"
SEEDS=(42,7,109)
sys.path.insert(0,str(MIXED))
from stress_poitiers import OLD,old_data


@torch.inference_mode()
def run():
    from acquire_poitiers import sha_file,write
    from dataset_v5 import LOCAL
    from episode_data import Support
    from fit_measured_scope import OUT as MEASURED_FIT
    from fit_operator import predict,restore
    from issue_history_response import PureHistory
    from issue_source_anchors import reference_batch
    from local_context_operator import observed_features,pool,query_features
    from poitiers_panel import VELOCITY_RATIO
    from sampling_context.score_context import boot,gain
    from score_external import GZIP,measurements
    from train_prefix import configure

    configure()
    torch.set_num_threads(4)
    raw,issue,_=old_data()
    fixed=json.loads((ADDITIVE/"issue.json").read_text())
    name=LOCAL/"mixed_piv_state"/fixed["tensor"]
    assert fixed["sha256"]==sha_file(name)
    numeric=torch.load(name,map_location="cpu",weights_only=True)["local_additive"]
    history=torch.stack([raw["predictions"][str(s)]["strict_full"] for s in SEEDS]).mean(0)
    x=raw["x"].cuda().contiguous()
    v=lambda t:t.cuda()*VELOCITY_RATIO
    b,h,u=(v(z) for z in (raw["shared"]["native"],history,raw["shared"]["strong_state_history"]))
    initial=PureHistory(0)
    location=[]
    for x0,b0,h0,u0 in zip(*(p.split(2) for p in (x,b,h,u))):
        location.append(reference_batch(x0,2,b0,h0,u0,[initial])[0])
    centre=torch.cat(location,dim=0).cuda()[:,0]
    helper=Support()
    a,e=(torch.cat(v_) for v_ in zip(*(observed_features(z,helper) for z in x.split(8))))
    q,d=query_features(x,centre,h,b,x.new_full((len(x),),2))
    raw_motion=torch.cat([x[:,:,t:t+4]-x[:,:,t-1:t+3] for t in (8,12,16)],dim=2)
    coarse=pool(raw_motion)
    element=e.square().mean(dim=2,keepdim=True).sqrt()
    motion=coarse*(element/coarse.square().mean(dim=2,keepdim=True).sqrt().clamp_min(1e-8))
    ready=dict(c=centre,features=(a,motion,q,d))
    predicted={}
    hashes={}
    for s in SEEDS:
        note=json.loads((MEASURED_FIT/str(s)/"receipt.json").read_text())
        root=MEASURED_FIT/str(s)/"3"/ARM
        assert sha_file(root/"receipt.json")==note["fits"][f"3/{ARM}"]
        predicted[str(s)]=predict(restore(root,480),ready,list(range(len(x))),"solve_aligned").cpu()/VELOCITY_RATIO
        hashes[str(s)]=sha_file(root/"step480.pt")
    m,target,y=old_data(True)
    assert len(m["rows"])==35
    stats=[]
    for s in SEEDS:
        a=numeric[str(s)]
        b=predicted[str(s)]
        for label,f in (("motion_specialist",b),("native_additive",a),("fixed_half",.5*(a+b))):
            stats.extend(measurements(m["rows"],label,s,f,y["y"],y["mask"]))
    current=pd.DataFrame(stats)
    published=pd.read_csv(OLD/"physical_leads.csv.gz",float_precision="round_trip")
    old_n=pd.read_csv(ADDITIVE/"physical_leads.csv.gz",float_precision="round_trip")
    for new,old,table in (("motion_specialist","expanded_motion",published),
                          ("native_additive","local_additive",old_n)):
        ids=["file","origin","lead","seed"]
        pa=current[current.arm.eq(new)].merge(table[table.arm.eq(old)],on=ids,validate="one_to_one",
                                               suffixes=("","_old"))
        assert len(pa)==35*20*3
        np.testing.assert_allclose(pa.mse,pa.mse_old,atol=2e-9,rtol=8e-6)
        np.testing.assert_array_equal(pa.area,pa.area_old)
    known=published[published.arm.isin(("ordinary_ridge","native","simple_refit","measured_mean"))]
    all_=pd.concat((current,known[current.columns]),ignore_index=True)
    assert not all_.duplicated(["file","origin","lead","seed","arm"]).any()
    for name,loc in (("first",all_.lead.eq(1)),("early5",all_.lead.le(5)),("late5",all_.lead.ge(16))):
        all_.loc[loc,name]=all_.loc[loc,"mse"]
    comparisons=[]
    for metric in ("mse","first","early5","late5","mean_field","dynamic","lag1","lag4"):
        x=all_.groupby(["group","file","arm","seed"])[metric].mean().groupby(level=[0,1,2]).mean().unstack()
        for other in x.columns.difference(["fixed_half"]):
            comparisons.append(dict(metric=metric,arm="fixed_half",reference=other,**boot(x[["fixed_half",other]],gain)))
    OUT.mkdir(exist_ok=True)
    current.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    f=pd.DataFrame(comparisons)
    f.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(source_issuance=issue,target=target,published_motion_weights=hashes,
                                 branch_source=sha_file(ADDITIVE/"issue.json"),code=sha_file(Path(__file__)),
                                 fixed_half_rule=True,old_facility=True,specialist_and_additive_20_lead_parity=True,
                                 new_confirmation_opened=0,new_native_denoises=0,
                                 products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))
    print(f.query('metric=="mse"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
