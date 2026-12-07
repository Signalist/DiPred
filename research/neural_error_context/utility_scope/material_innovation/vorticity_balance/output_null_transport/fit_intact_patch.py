"""Test apparent-motion features after the complete strongest measured terminal forecast."""
import argparse

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from capture_output_components import PatchArchive,RECORD,ROOT
from data_band import MatchedWindows
from fit_direction_readout import CLOCK,sources
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_motion_patch import MotionInputs,OUT as ORIGINAL,TransportPatch,infer,motion
from fit_nested_ensemble import freeze_experts,nested_bank
from fit_patch import clocks,load,train
from fit_row_controls import parameters
from hidden_cache import HiddenArchive,tensor_keys
from learn_observed_motion import OUT as MOTION,load as motion_net
from medium_matching import matched_ids,ordered_draws
from patch_readout import make_input
from prepare_nested_terminal import OUT as NESTED,groups
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"intact_anchor"
ARMS=("row_transport","null_static","null_transport")
STEPS=(240,480)


@torch.no_grad()
def build(panel,ids,complete,patches,older,fit,prefix,flow):
    x,r=clocks(panel,ids)
    old,_=older.lookup(x)
    # Select the complete already-trained measured correction.
    full=complete[:,0]+complete[:,1]
    base=panel.base()[ids]
    point=base+full
    features=make_input(x,r,base,point,panel.data["refs"]["native"][ids],old,patches.lookup(x),fit,prefix)
    return MotionInputs(features,motion(flow,panel,ids))


def run(seed):
    torch.backends.cuda.matmul.allow_tf32=False
    data,patch,earlier=MatchedWindows(),PatchArchive(),HiddenArchive()
    out=OUT/str(seed)
    out.mkdir(exist_ok=True,parents=True)
    anchor=CLOCK/f"measured_{seed}"
    previous=ORIGINAL/f"{seed}_480"
    note=out/"definition.json"
    settings=dict(code=sha_file(__file__),coordinates=sha_file(previous/"receipt.json"),source=data.provenance,
                  complete_reference=sha_file(anchor/"receipt.json"),patches=sha_file(RECORD/"receipt.json"),
                  nested=sha_file(NESTED/str(seed)/"receipt.json"),seed=seed,steps=list(STEPS),arms=list(ARMS),
                  scope="measured fitting; complete frozen measured terminal point; both media scored")
    if not note.exists():
        write(note,settings)
    assert read_json(note)==settings
    results,utility,proof=[],[],{}
    for f,_ in enumerate(FOLDS):
        a,b,targets,matching,table,*_=data.fold(f)
        n=len(a.data["rows"])
        mids=matched_ids(matching,n)
        aa,bb=mids["measured"],[i-n for i in mids["numerical"]]
        _,parts=groups(matching,table)
        nested,_=nested_bank(seed,f,(a,b),parts,(aa,bb),earlier)
        model,scales,prefix,_=sources(seed,f,"measured")
        coord=previous/f"coordinates_{f}.pt"
        assert sha_file(coord)==verify(previous)["coordinates"][str(f)]
        coords=parameters(coord)
        loc=MOTION/str(seed)/str(f)
        assert sha_file(loc/"receipt.json")==read_json(loc.parent/"receipt.json")["folds"][str(f)]
        velocity=motion_net(loc)
        x=build(a,aa,nested[0],patch,earlier,coords,prefix,velocity)
        fit_hash=set(tensor_keys(a.data["x"][aa]))
        y=a.data["y"][aa]
        ids={v:j for j,v in enumerate(aa)}
        order=[[ids[v] for v in row] for row in ordered_draws(matching,n,480,seed+f)["measured"]]
        held=[]
        for p in targets:
            assert fit_hash.isdisjoint(tensor_keys(p.data["x"]))
            full=freeze_experts(p,earlier,[(model,scales)])
            u=build(p,slice(None),full,patch,earlier,coords,prefix,velocity)
            held.append((p,u))
            records(results,p,f,"intact_measured_anchor",0,seed,u.anchor.cpu())
        for arm in ARMS:
            folder=out/f"{f}/{arm}"
            folder.mkdir(exist_ok=True,parents=True)
            torch.manual_seed(seed)
            train(folder,TransportPatch().cuda(),x,y,order,held,arm,seed,sha_file(note),False,infer)
            proof[f"{f}/{arm}"]=sha_file(folder/"receipt.json")
            for step in STEPS:
                state=load(folder,step,TransportPatch)
                for p,u in held:
                    d=infer(state,u,arm).cpu()
                    point=u.anchor.cpu()+d
                    tag="intact_"+arm
                    records(results,p,f,tag,step,seed,point)
                    signed_rows(utility,p,tag,"intact",f,seed,step,point,d)
            print("complete measured terminal anchor",seed,f,arm,flush=True)
    z=with_columns(pd.DataFrame(results))
    keys=["scope","file","rate","boundary","lead"]
    issue=z[z.arm.eq("intact_measured_anchor")][keys+["mse"]]
    known=checked(anchor,"physical_leads.csv.gz").query("arm=='clock_matched' and checkpoint==960")[keys+["mse"]]
    overlap=known.merge(issue,on=keys,validate="one_to_one")
    assert len(overlap)==len(known)==len(issue)
    assert (overlap.mse_x-overlap.mse_y).abs().max()<2e-8
    z.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(note),fits=proof,updates=len(proof)*480,
                 strongest_measured_parity_max=float((overlap.mse_x-overlap.mse_y).abs().max()),
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    x=parser.parse_args()
    configure()
    run(x.seed)
