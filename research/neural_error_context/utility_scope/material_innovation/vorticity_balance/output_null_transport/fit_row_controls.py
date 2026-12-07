"""Control the apparent-motion effect inside the visibility of the frozen final velocity."""
import argparse

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from capture_output_components import PatchArchive,RECORD,ROOT
from data_band import MatchedWindows
from episode_data import Support
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_motion_patch import MotionInputs,OUT,TransportPatch,infer,motion
from fit_patch import build_frozen,load,prepare,train
from hidden_cache import HiddenArchive
from learn_observed_motion import OUT as MOTION,load as motion_net
from medium_matching import matched_ids
from patch_readout import donor,stack
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ARMS=("row_static","row_reverse","row_misplaced")
STEPS=(240,480)
OUTPUT=ROOT/"row_controls"


class RowInput(MotionInputs):
    def view(self,selection,arm):
        q,p,s=self.source.view(selection,"row_physical")
        if arm=="row_misplaced":
            p=donor(p)
        return q,p,s,self.flow[selection],{"row_static":0.,"row_reverse":-1.,"row_misplaced":1.}[arm]


def parameters(p):
    basis,fit,normalizer=torch.load(p,map_location="cpu",weights_only=True)
    return {k:tuple(v.cuda() for v in pair) for k,pair in basis.items()},fit.cuda(),normalizer.cuda()


def run(seed):
    torch.backends.cuda.matmul.allow_tf32=False
    data,patch,old,helper=MatchedWindows(),PatchArchive(),HiddenArchive(),Support()
    original=OUT/f"{seed}_480"
    fit=verify(original)
    result=OUTPUT/str(seed)
    result.mkdir(exist_ok=True,parents=True)
    note=result/"definition.json"
    metadata=dict(code=sha_file(__file__),optimizer=sha_file(ROOT/"fit_patch.py"),original=sha_file(original/"receipt.json"),
                  captures=sha_file(RECORD/"receipt.json"),source=data.provenance,seed=seed,steps=list(STEPS),arms=list(ARMS))
    if not note.exists():
        write(note,metadata)
    assert read_json(note)==metadata
    rows,utility,models=[],[],{}
    for f,_ in enumerate(FOLDS):
        a,b,held,matching,_,cutoff,*_=data.fold(f)
        n=len(a.data["rows"])
        matched=matched_ids(matching,n)
        source=((a,matched["measured"]),(b,[v-n for v in matched["numerical"]]))
        pair=original/f"coordinates_{f}.pt"
        assert sha_file(pair)==fit["coordinates"][str(f)]
        variables=parameters(pair)
        anchor,prefix=build_frozen(f,cutoff,seed)
        m=MOTION/str(seed)/str(f)
        assert sha_file(m/"receipt.json")==read_json(m.parent/"receipt.json")["folds"][str(f)]
        flow=motion_net(m)
        features=[prepare(p,patch,old,variables,prefix,anchor,cutoff,helper,ids) for p,ids in source]
        train_x=RowInput(stack(*features),torch.cat([motion(flow,p,idx) for p,idx in source]))
        y=torch.cat([p.data["y"][idx] for p,idx in source])
        past=original/f"{f}/row_transport"
        assert sha_file(past/"receipt.json")==fit["fits"][f"{f}/row_transport"]
        order=read_json(past/"order.json")
        replay=[(p,RowInput(prepare(p,patch,old,variables,prefix,anchor,cutoff,helper),motion(flow,p,slice(None)))) for p in held]
        for arm in ARMS:
            folder=result/f"{f}/{arm}"
            folder.mkdir(exist_ok=True,parents=True)
            torch.manual_seed(seed)
            train(folder,TransportPatch().cuda(),train_x,y,order,replay,arm,seed,sha_file(note),False,infer)
            models[f"{f}/{arm}"]=sha_file(folder/"receipt.json")
            for step in STEPS:
                model=load(folder,step,TransportPatch)
                for p,z in replay:
                    d=infer(model,z,arm).cpu()
                    point=z.anchor.cpu()+d
                    records(rows,p,f,arm,step,seed,point)
                    signed_rows(utility,p,arm,"row",f,seed,step,point,d)
            print("matched terminal output-space transport",seed,f,arm,flush=True)
    raw=with_columns(pd.DataFrame(rows))
    key=["scope","file","boundary","rate","arm","checkpoint","seed"]
    assert not raw.duplicated(key+["lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    raw.to_csv(result/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(result/"signed_utility.csv.gz",index=False,compression=GZIP)
    save_receipt(result,"receipt.json",definition=sha_file(note),fits=models,updates=len(models)*480,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    opts=argparse.ArgumentParser(description=__doc__)
    opts.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    args=opts.parse_args()
    configure()
    run(args.seed)
