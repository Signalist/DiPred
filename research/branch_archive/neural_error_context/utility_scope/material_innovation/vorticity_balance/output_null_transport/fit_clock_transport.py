"""Test paired physical-clock supervision of the advected terminal state."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file,write
from capture_output_components import PatchArchive,RECORD,ROOT
from data_band import MatchedWindows
from episode_data import Support
from fit_direction_readout import FINE
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_motion_patch import MotionInputs,TransportPatch,infer,motion
from fit_patch import build_frozen,fit_obs,load,prepare
from hidden_cache import HiddenArchive,tensor_keys
from learn_observed_motion import OUT as MOTION,load as load_motion
from medium_matching import matched_ids
from patch_readout import fit_coordinates,stack
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_clock import clock_risk
from train_prefix import configure

OUT=ROOT/"clock_transport"
MODES=("motion_clock_ordinary","motion_clock_shared","motion_clock_wrong","static_clock_shared")
STEPS=(240,480)
PAIRS={"motion_clock_ordinary":("null_transport","clock_ordinary"),
       "motion_clock_shared":("null_transport","clock_matched"),
       "motion_clock_wrong":("null_transport","clock_wrong"),
       "static_clock_shared":("null_static","clock_matched")}


def train(path,source,actual,order,wrong,held,arm,seed,definition):
    if (path/"receipt.json").exists():
        assert verify(path)["definition"]==definition
        return
    use,loss_mode=PAIRS[arm]
    torch.manual_seed(seed)
    model=TransportPatch().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    rows,validation=[],[]
    begin=perf_counter()
    for step,(batch,pair) in enumerate(zip(order,wrong),1):
        delta,history,state=model(*source.view(batch,use))
        out=source.anchor[batch]+delta
        e=out-actual[batch]
        total,risk,overlap=clock_risk(e,pair,loss_mode)
        optimizer.zero_grad(set_to_none=True)
        (total/.01).backward()
        g=nn.utils.clip_grad_norm_(model.parameters(),.8)
        enc=model.patch[0].weight.grad.norm()
        prior=model.measured[0].weight.grad.norm()
        head=model.out[-1].weight.grad.norm()
        if step==1:
            assert torch.equal(out,source.anchor[batch]) and head>0
        if step==2:
            assert enc>0 and prior>0
        optimizer.step()
        sc=(total,risk,overlap,e[:,:,:1].square().mean(),e[:,:,:5].square().mean(),e[:,:,-5:].square().mean(),
            delta.square().mean(),state.var(),history.var(),g,enc,prior,head)
        rows.append([step,*torch.stack(sc).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(model.state_dict(),path/f"step{step}.pt")
        if step in (120,*STEPS):
            for panel,cues in held:
                z=(cues.anchor+infer(model,cues,use)-panel.data["y"]).square().mean((1,3,4)).cpu()
                q=pd.DataFrame(z.numpy()).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                validation.append([step,panel.scope,q.mean(),q.iloc[0],q.iloc[:5].mean(),q.iloc[-5:].mean()])
    assert np.isfinite(rows).all()
    fields=["step","objective","mse","common_clock_half_contrast","first","early5","late5","energy","state_variance",
            "support_variance","gradient","patch_gradient","support_gradient","decoder_gradient"]
    pd.DataFrame(rows,columns=fields).to_csv(path/"train.csv",index=False)
    pd.DataFrame(validation,columns=["step","scope","mse","first","early5","late5"]).to_csv(path/"validation.csv",index=False)
    write(path/"order.json",dict(batches=order,wrong=wrong))
    save_receipt(path,"receipt.json",definition=definition,updates=len(order),seconds=perf_counter()-begin,
                 parameters=sum(q.numel() for q in model.parameters()),new_native_denoises=0,new_confirmation_opened=0)


def run(seed,role):
    from train_clock import source_order

    torch.backends.cuda.matmul.allow_tf32=False
    data,patch,earlier,helper=MatchedWindows(),PatchArchive(),HiddenArchive(),Support()
    out=OUT/f"{role}_{seed}"
    out.mkdir(exist_ok=True,parents=True)
    code=dict(code=sha_file(__file__),transport=sha_file(ROOT/"fit_motion_patch.py"),frozen=sha_file(FINE/"receipt.json"),
              source=data.provenance,motion=sha_file(MOTION/str(seed)/"receipt.json"),cache=sha_file(RECORD/"receipt.json"),
              seed=seed,role=role,modes=list(MODES),steps=list(STEPS),pair_regularization=.75)
    config=out/"definition.json"
    if not config.exists():
        write(config,code)
    assert read_json(config)==code
    raw,signed,fits=[],[],{}
    for f,_ in enumerate(FOLDS):
        a,b,panels,matching,_,cutoff,*_=data.fold(f)
        n=len(a.data["rows"])
        selected=matched_ids(matching,n)
        locate=((a,selected["measured"]),(b,[v-n for v in selected["numerical"]]))
        # Use identical representation fitting in all variants and media training choices.
        coordinate_input=[fit_obs(p,ids,patch) for p,ids in locate]
        d=fit_coordinates({k:torch.cat([r[0][k] for r in coordinate_input]) for k in coordinate_input[0][0]},
                          torch.cat([v[1] for v in coordinate_input]))
        fine,proxy=build_frozen(f,cutoff,seed)
        location=MOTION/str(seed)/str(f)
        assert sha_file(location/"receipt.json")==read_json(location.parent/"receipt.json")["folds"][str(f)]
        flow=load_motion(location)
        sources=[prepare(p,patch,earlier,d,proxy,fine,cutoff,helper,ids) for p,ids in locate]
        bank=MotionInputs(stack(*sources),torch.cat([motion(flow,p,k) for p,k in locate]))
        truth=torch.cat([p.data["y"][k] for p,k in locate])
        all_order,wrong=source_order(matching,n,selected["mixed"],seed+f,role)
        order,wrong=all_order[:480],wrong[:480]
        proof=sorted({(a0[j],a0[j+1]) for a0 in order for j in range(0,len(a0),2)})
        x,z=zip(*proof)
        assert torch.equal(truth[list(x),:,1::2],truth[list(z),:,:10])
        # Replay-held features use only real observations and the frozen Native issuance.
        all_hash={k for p,idx in locate for k in tensor_keys(p.data["x"][idx])}
        held=[]
        for panel in panels:
            assert all_hash.isdisjoint(tensor_keys(panel.data["x"]))
            u=MotionInputs(prepare(panel,patch,earlier,d,proxy,fine,cutoff,helper),
                           motion(flow,panel,slice(None)))
            held.append((panel,u))
            records(raw,panel,f,"clock_transport_anchor",0,seed,u.anchor.cpu())
        for arm in MODES:
            here=out/f"{f}/{arm}"
            here.mkdir(exist_ok=True,parents=True)
            train(here,bank,truth,order,wrong,held,arm,seed,sha_file(config))
            fits[f"{f}/{arm}"]=sha_file(here/"receipt.json")
            tag=PAIRS[arm][0]
            for step in STEPS:
                model=load(here,step,TransportPatch)
                for p,u in held:
                    adj=infer(model,u,tag).cpu()
                    point=u.anchor.cpu()+adj
                    records(raw,p,f,arm,step,seed,point)
                    signed_rows(signed,p,arm,role,f,seed,step,point,adj)
            print("clock-indexed terminal alignment",seed,role,f,arm,flush=True)
    z=with_columns(pd.DataFrame(raw))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not z.duplicated(key+["lead"]).any() and z.groupby(key).lead.nunique().eq(20).all()
    z.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(signed).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(config),fits=fits,updates=len(fits)*480,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role",choices=("mixed","measured"),default="mixed")
    args=parser.parse_args()
    configure()
    run(42,args.role)
