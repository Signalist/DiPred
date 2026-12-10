"""Move the terminal patch state using dynamics learned from observed suffixes."""
import argparse
from dataclasses import dataclass

import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file,write
from capture_output_components import PatchArchive,RECORD,ROOT
from data_band import MatchedWindows
from episode_data import Support
from fit_direction_readout import FINE
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_patch import OUT as PATCH, STEPS,build_frozen,clocks,fit_obs,load,prepare,train
from hidden_cache import HiddenArchive,tensor_keys
from learn_observed_motion import OUT as MOTION,load as load_motion,observed,warp
from medium_matching import matched_ids,ordered_draws
from patch_readout import PatchReadout,fit_coordinates,stack
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"transport"
ARMS=("null_transport","null_static","null_reverse","row_transport")


@dataclass
class MotionInputs:
    source: object
    flow: torch.Tensor

    @property
    def anchor(self):
        return self.source.anchor

    def __len__(self):
        return len(self.source)

    def view(self,selection,arm):
        use="row_physical" if arm=="row_transport" else "null_residual"
        mode={"null_transport":1.,"null_static":0.,"null_reverse":-1.,"row_transport":1.}[arm]
        return (*self.source.view(selection,use),self.flow[selection],mode)


class TransportPatch(PatchReadout):
    def __init__(self):
        super().__init__()
        self.blend=nn.Conv3d(24,12,1)

    def forward(self,context,field,support,flow,mode):
        z=self.patch(field)
        base=z.unsqueeze(2).expand(-1,-1,context.shape[2],-1,-1)
        elapsed=context[:,-2,:,0,0]*20.
        moved=warp(z,flow*mode,elapsed)
        both=self.blend(torch.cat((base,moved),dim=1))
        return self.process(context,both,support)


@torch.inference_mode()
def infer(net,batch,arm):
    return torch.cat([net(*batch.view(ids,arm))[0] for ids in torch.arange(len(batch)).split(8)])


@torch.no_grad()
def motion(net,panel,ids):
    x,r=clocks(panel,ids)
    return net(observed(x,r))


def run(seed,steps,arms,smoke):
    torch.backends.cuda.matmul.allow_tf32=False
    data,patch,earlier,helper=MatchedWindows(),PatchArchive(),HiddenArchive(),Support()
    here=OUT/f"{seed}_{steps}"
    motion_receipt=MOTION/str(seed)/"receipt.json"
    settings=dict(code=sha_file(__file__),design=sha_file(ROOT/"patch_readout.py"),
                  optimizer=sha_file(ROOT/"fit_patch.py"),motion=sha_file(motion_receipt),
                  captured=sha_file(RECORD/"receipt.json"),fine=sha_file(FINE/"receipt.json"),
                  source=data.provenance,seed=seed,updates=steps,arms=list(arms),training_task="physical 20-frame MSE")
    definition=here/"definition.json"
    if not smoke:
        here.mkdir(exist_ok=True,parents=True)
        if not definition.exists():
            write(definition,settings)
        assert read_json(definition)==settings
    raw,utility,fits,estimates,space=[],[],{},[],{}
    for f,_ in enumerate(FOLDS):
        a,b,panels,matching,_,cutoff,*_=data.fold(f)
        n=len(a.data["rows"])
        ids=matched_ids(matching,n)
        owners=((a,ids["measured"]),(b,[u-n for u in ids["numerical"]]))
        physical=[fit_obs(p,idx,patch) for p,idx in owners]
        co=fit_coordinates({k:torch.cat([r[0][k] for r in physical]) for k in physical[0][0]},
                           torch.cat([q[1] for q in physical]))
        fine,proxy=build_frozen(f,cutoff,seed)
        old=MOTION/str(seed)/str(f)
        assert sha_file(old/"receipt.json")==read_json(motion_receipt)["folds"][str(f)]
        flow=load_motion(old)
        bound=[prepare(p,patch,earlier,co,proxy,fine,cutoff,helper,idx) for p,idx in owners]
        training=MotionInputs(stack(*bound),torch.cat([motion(flow,p,idx) for p,idx in owners]))
        y=torch.cat([p.data["y"][idx] for p,idx in owners])
        index={v:j for j,v in enumerate(ids["mixed"])}
        draws=[[index[z] for z in line] for line in ordered_draws(matching,n,steps,seed+f)["mixed"]]
        if smoke:
            for arm in arms:
                torch.manual_seed(seed)
                train(here,TransportPatch().cuda(),training,y,draws[:4],[],arm,seed,None,True,infer)
            print("real motion attached patch smoke",f,len(training),flush=True)
            return
        coordinates=here/f"coordinates_{f}.pt"
        if not coordinates.exists():
            coords,reg,spread=co
            torch.save(({k:tuple(t.cpu() for t in v) for k,v in coords.items()},reg.cpu(),spread.cpu()),coordinates)
        space[str(f)]=sha_file(coordinates)
        issued=[]
        train_hash={k for p,idx in owners for k in tensor_keys(p.data["x"][idx])}
        for p in panels:
            assert train_hash.isdisjoint(tensor_keys(p.data["x"]))
            z=MotionInputs(prepare(p,patch,earlier,co,proxy,fine,cutoff,helper),motion(flow,p,slice(None)))
            issued.append((p,z))
            m=p.data["rows"][["file","group","rate","boundary"]]
            norms=z.flow.square().sum(dim=1).mean((1,2)).sqrt()
            estimates.append(m.assign(scope=p.scope,fold=f,source_past_displacement=norms.cpu().numpy()))
            records(raw,p,f,"transport_anchor",0,seed,z.anchor.cpu())
        for arm in arms:
            place=here/f"{f}/{arm}"
            place.mkdir(exist_ok=True,parents=True)
            torch.manual_seed(seed)
            train(place,TransportPatch().cuda(),training,y,draws,issued,arm,seed,sha_file(definition),False,infer)
            fits[f"{f}/{arm}"]=sha_file(place/"receipt.json")
            for step in [j for j in STEPS if j<=steps]:
                model=load(place,step,TransportPatch)
                for p,z in issued:
                    correction=infer(model,z,arm).cpu()
                    out=z.anchor.cpu()+correction
                    records(raw,p,f,arm,step,seed,out)
                    signed_rows(utility,p,arm,"motion",f,seed,step,out,correction)
            print("transport terminal patch",seed,f,arm,flush=True)
    result=with_columns(pd.DataFrame(raw))
    keys=["scope","file","boundary","rate","seed","arm","checkpoint"]
    assert not result.duplicated(keys+["lead"]).any() and result.groupby(keys).lead.nunique().eq(20).all()
    result.to_csv(here/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(here/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.concat(estimates).to_csv(here/"displacement.csv",index=False)
    save_receipt(here,"receipt.json",definition=sha_file(definition),fits=fits,coordinates=space,
                 updates=len(fits)*steps,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    opts=argparse.ArgumentParser(description=__doc__)
    opts.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    opts.add_argument("--steps",type=int,choices=STEPS,default=480)
    opts.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    opts.add_argument("--smoke",action="store_true")
    args=opts.parse_args()
    configure()
    run(args.seed,args.steps,args.arms,args.smoke)
