"""Verify a genuinely zero-Native matched first-frame correction comparison."""

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from build_direct_oof import OUT as SPLITS
from fit_initial_seed import OUT as FULL,train as train_seed,restore as load_seed,prediction
from fit_measured_scope import STEPS,format_inputs,with_columns
from fit_middle_coverage import OUT as EXISTING,match_orders
import fit_operator
from fit_signed_state import inputs,readouts
from fit_strict_support import strict_panels
from initial_inputs import ROOT,SEED,fields,fold,inner_draws,observed,sources
from initial_seed import features
from physical_scores import fit_scores
from probe_first_frame import OUT as PROBE
from run_innovations import read_json
from score_components import checked
from score_external import GZIP

OUT=ROOT/"strict_comparison"


def run():
    p,groups,middle,data=sources()
    archive=fields((*p.values(),middle))
    only_p=strict_panels(p)
    only_middle=strict_panels({"middle":middle})["middle"]
    div=checked(SPLITS,"nested_groups.csv")
    OUT.mkdir(exist_ok=True)
    freeze=OUT/"definition.json"
    identity=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"STRICT_PROTOCOL.md"),
                  data=data,folds=sha_file(SPLITS/"receipt.json"),native_reference=sha_file(EXISTING/"receipt.json"),
                  initialized=sha_file(FULL/"42"/"receipt.json"),seed=SEED,steps=list(STEPS))
    if not freeze.exists():
        write(freeze,identity)
    assert read_json(freeze)==identity
    fits,rows={},[]
    fit_operator.STEPS=STEPS
    base_ref=read_json(EXISTING/"receipt.json")
    for f,h in enumerate(groups):
        old,added,donor,test,legal,ids,scope=fold(only_p,h,only_middle,f)
        assert not donor["features"][-1][:,8:10].any() and not legal["features"][-1][:,8:10].any()
        assert torch.equal(donor["refs"]["native"],donor["refs"]["strict_full_ensemble"])
        prior=f"{f}/mixed_direct_motion"
        assert sha_file(EXISTING/prior/"receipt.json")==base_ref["fits"][prior]
        order=match_orders(old,added,f)["mixed"]
        assert read_json(EXISTING/prior/"order.json")==order
        train=format_inputs(donor,"motion")
        observed_inputs=format_inputs(legal,"motion")
        nested=div[div.fold.eq(f)].set_index("group").inner
        old_r=old["rows"].group.map(nested)
        ids_r=donor["rows"].group.map(nested)
        assert old_r.notna().all() and ids_r.notna().all()
        ref=torch.empty_like(donor["c"],device="cpu")
        for i in (0,1,2):
            use=np.flatnonzero(old_r.to_numpy()!=i).tolist()
            unseen=np.flatnonzero(ids_r.to_numpy()==i).tolist()
            picked=inner_draws(old,added,f,use)
            assert set(unseen).isdisjoint(x for b in picked for x in b)
            key=f"{f}/inner_motion/{i}"
            loc=OUT/key
            fit_operator.train_model(train,"solve_aligned",SEED,picked,loc,sha_file(freeze),False)
            ref[unseen]=fit_operator.predict(fit_operator.restore(loc,480),train,unseen,"solve_aligned")
            fits[key]=sha_file(loc/"receipt.json")
        name=f"{f}/strict_motion"
        home=OUT/name
        fit_operator.train_model(train,"solve_aligned",SEED,order,home,sha_file(freeze),False)
        fits[name]=sha_file(home/"receipt.json")
        point=fit_operator.predict(fit_operator.restore(home,480),observed_inputs,list(range(len(ids))),"solve_aligned")
        scope_info=inputs(test,ids)
        rows.extend(dict(v,scope=scope) for v in readouts(scope_info,point,"strict_motion",0,SEED,"measured",f))
        a=features(donor,observed(donor,archive),ref.cuda(),48200+f)
        z=features(legal,observed(legal,archive),point.cuda(),27890+f)
        folder=OUT/f"{f}/strict_seed_signed"
        # The common current fields and the explicit Native differences are strictly historical here.
        assert torch.equal(legal["refs"]["native"],legal["refs"]["strict_full_ensemble"])
        assert not a[0][:,14:16].any() and not a[0][:,20:22].any()
        assert a[0][:,16:18].abs().amax()<5e-6
        train_seed(folder,a,ref[:,:,0].cuda(),donor["y"][:,:,0],order,"seed_history_query",SEED,sha_file(freeze))
        fits[f"{f}/strict_seed_signed"]=sha_file(folder/"receipt.json")
        for step in STEPS:
            fore=point.clone()
            fore[:,:,0]+=prediction(load_seed(folder,step),z,"seed_history_query")
            rows.extend(dict(v,scope=scope) for v in readouts(scope_info,fore,"strict_seed_signed",step,SEED,"measured",f))
        print(f,"genuinely zero-Native first correction evaluated",flush=True)
    q=with_columns(pd.DataFrame(rows))
    native=checked(FULL/"42","physical_leads.csv.gz")
    native=native[native.arm.isin(("seed_signed","seed_history_query"))]
    fixed=checked(PROBE,"physical_leads.csv.gz").query("arm=='fixed_motion'")
    pairs=(("seed_signed","strict_seed_signed"),("seed_signed","seed_history_query"),
           ("seed_signed","fixed_motion"),("strict_seed_signed","strict_motion"))
    joined=pd.concat((q,native,fixed),ignore_index=True)
    score=fit_scores(joined,pairs,STEPS)
    natural=joined[joined.arm.isin(("fixed_motion","strict_motion"))]
    raw_baselines=fit_scores(natural.assign(checkpoint=natural.arm.eq("fixed_motion").astype(int)),
                            (("fixed_motion","strict_motion"),),(1,))
    raw_baselines["checkpoint"]=0
    score=pd.concat((score,raw_baselines),ignore_index=True)
    files={"physical_leads.csv.gz":q,"paired.csv":score}
    for name,tab in files.items():
        tab.to_csv(OUT/name,index=False,compression=GZIP if name.endswith(".gz") else None)
    write(OUT/"receipt.json",dict(definition=sha_file(freeze),fits=fits,updates=len(fits)*STEPS[-1],
          new_native_denoises=0,new_confirmation_opened=0,products={v:sha_file(OUT/v) for v in files}))
    print(score.query("view=='full'&rate==0&checkpoint in [0,480]&metric in ['mse','first']")[
        ["scope","arm","reference","metric","effect_pct","file_lo","file_hi","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
