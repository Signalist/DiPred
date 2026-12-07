"""Test training with the actual intact terminal anchor used at forecast time."""
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from capture_output_components import PatchArchive,ROOT
from data_band import MatchedWindows
from fit_direction_readout import sources
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt,verify
from fit_intact_patch import OUT as NESTED,STEPS,build
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_motion_patch import OUT as REFS,TransportPatch,infer
from fit_nested_ensemble import freeze_experts
from fit_patch import load,train
from fit_row_controls import parameters
from hidden_cache import HiddenArchive
from learn_observed_motion import OUT as MOTION,load as motion_net
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"anchor_exposure"


def run():
    torch.backends.cuda.matmul.allow_tf32=False
    data,archive,earlier=MatchedWindows(),PatchArchive(),HiddenArchive()
    prev=NESTED/"42"
    exact=verify(prev)
    dest=OUT/"42"
    dest.mkdir(exist_ok=True,parents=True)
    frozen=verify(REFS/"42_480")
    rule=dest/"definition.json"
    spec=dict(code=sha_file(__file__),crossfit_control=sha_file(prev/"receipt.json"),
              data=data.provenance,seed=42,representation="complete full-source frozen terminal anchor",
              same_train_order_as_crossfit=True)
    if not rule.exists():
        write(rule,spec)
    assert read_json(rule)==spec
    evaluated,utility,fits=[],[],{}
    arm="row_transport"
    for f,_ in enumerate(FOLDS):
        a,b,panels,pairs,*_=data.fold(f)
        ids=matched_ids(pairs,len(a.data["rows"]))["measured"]
        model,std,prefix,_=sources(42,f,"measured")
        c=REFS/"42_480"/f"coordinates_{f}.pt"
        assert sha_file(c)==frozen["coordinates"][str(f)]
        co=parameters(c)
        motion=motion_net(MOTION/"42"/str(f))
        x=build(a,ids,freeze_experts(a,earlier,[(model,std)],ids),archive,earlier,co,prefix,motion)
        y=a.data["y"][ids]
        p=prev/f"{f}/{arm}"
        assert sha_file(p/"receipt.json")==exact["fits"][f"{f}/{arm}"]
        order=read_json(p/"order.json")
        held=[(v,build(v,slice(None),freeze_experts(v,earlier,[(model,std)]),archive,earlier,co,prefix,motion)) for v in panels]
        folder=dest/str(f)
        folder.mkdir(exist_ok=True,parents=True)
        torch.manual_seed(42)
        train(folder,TransportPatch().cuda(),x,y,order,held,arm,42,sha_file(rule),False,infer)
        fits[str(f)]=sha_file(folder/"receipt.json")
        for step in STEPS:
            state=load(folder,step,TransportPatch)
            for p,z in held:
                d=infer(state,z,arm).cpu()
                point=z.anchor.cpu()+d
                records(evaluated,p,f,"intact_full_exposure",step,42,point)
                signed_rows(utility,p,"intact_full_exposure","anchor",f,42,step,point,d)
        print("same full-strength terminal anchor exposure",f,flush=True)
    frame=with_columns(pd.DataFrame(evaluated))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not frame.duplicated(key+["lead"]).any() and frame.groupby(key).lead.nunique().eq(20).all()
    frame.to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(dest/"signed_utility.csv.gz",index=False,compression=GZIP)
    save_receipt(dest,"receipt.json",definition=sha_file(rule),fits=fits,updates=len(fits)*480,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    configure()
    run()
