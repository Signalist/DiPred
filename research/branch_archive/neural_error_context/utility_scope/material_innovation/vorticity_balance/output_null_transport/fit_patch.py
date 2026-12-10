"""Fit matched correctors on local terminal row and null descriptors."""
import argparse
import inspect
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
import fit_complement as fine
from fit_complement_native import lawful
from fit_direction_readout import FINE
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive,tensor_keys
from medium_matching import matched_ids,ordered_draws
from patch_readout import ARMS,PatchReadout,fit_coordinates,make_input,split_physics,stack
from prepare_prefix_direction import BANK,read_prefix
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"fit"
STEPS=(240,480,960)
WATCH=(120,240,480,720,960)
ROLES=("mixed","measured","numerical")


def clocks(panel,ix):
    x=panel.data["x"][ix]
    return x,x.new_tensor(panel.data["rows"].rate.to_numpy())[ix]


def fit_obs(panel,ids,archive):
    x,r=clocks(panel,ids)
    return archive.lookup(x),split_physics(x,r)


@torch.no_grad()
def prepare(panel,patches,old,coords,prefix,fine_head,cutoff,helper,ids=None):
    take=slice(None) if ids is None else ids
    x,r=clocks(panel,take)
    base=panel.base()
    packed=lawful(panel,cutoff,helper,"complement_native")
    if ids is not None:
        packed=tuple(v[ids] for v in packed)
    point=base[take]+fine.predict(fine_head,packed,"high_history").to(x)
    staged,_=old.lookup(x)
    return make_input(x,r,base[take],point,panel.data["refs"]["native"][take],staged,patches.lookup(x),coords,prefix)


@torch.inference_mode()
def infer(model,values,arm):
    return torch.cat([model(*values.view(ids,arm))[0] for ids in torch.arange(len(values)).split(8)])


def train(root,model,values,y,draws,held,arm,seed,identity,smoke,forward=infer):
    if not smoke and (root/"receipt.json").exists():
        old=verify(root)
        assert old["definition"]==identity and read_json(root/"order.json")==draws
        return
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    start=perf_counter()
    trace,val=[],[]
    for step,ids in enumerate(draws,1):
        d,h,patch=model(*values.view(ids,arm))
        output=values.anchor[ids]+d
        mse=(output-y[ids]).square()
        optimizer.zero_grad(set_to_none=True)
        (mse.mean()/.01).backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),.8)
        into=model.patch[0].weight.grad.norm()
        raw=model.current[0].weight.grad.norm()
        sup=model.measured[0].weight.grad.norm()
        grad=model.out[-1].weight.grad.norm()
        if step==1:
            assert torch.equal(output,values.anchor[ids]) and grad>0 and patch.var()>0
        if step==2:
            assert into>0 and raw>0 and sup>0
        optimizer.step()
        data=(mse.mean(),mse[:,:,:1].mean(),mse[:,:,:5].mean(),mse[:,:,-5:].mean(),
              d.square().mean(),h.var(),patch.var(),norm,into,raw,sup,grad)
        trace.append([step,*torch.stack(data).detach().cpu().tolist()])
        if not smoke and step in STEPS:
            torch.save(model.state_dict(),root/f"step{step}.pt")
        if not smoke and step in WATCH:
            for p,u in held:
                risk=(u.anchor+forward(model,u,arm)-p.data["y"]).square().mean((1,3,4)).cpu()
                score=pd.DataFrame(risk.numpy()).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                val.append([step,p.scope,score.mean(),score.iloc[0],score.iloc[:5].mean(),score.iloc[-5:].mean()])
    assert np.isfinite(trace).all()
    if not smoke:
        columns=["step","mse","first","early5","late5","correction_energy","support_variance","patch_variance",
                 "gradient","patch_gradient","query_gradient","support_gradient","decoder_gradient"]
        pd.DataFrame(trace,columns=columns).to_csv(root/"train.csv",index=False)
        pd.DataFrame(val,columns=["step","scope","mse","first","early5","late5"]).to_csv(root/"validation.csv",index=False)
        write(root/"order.json",draws)
        save_receipt(root,"receipt.json",definition=identity,parameters=sum(p.numel() for p in model.parameters()),
                     updates=len(draws),seconds=perf_counter()-start,new_native_denoises=0,new_confirmation_opened=0)


def load(root,step,init=PatchReadout):
    p=root/f"step{step}.pt"
    assert sha_file(p)==read_json(root/"receipt.json")["products"][p.name]
    model=init().cuda().eval()
    model.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
    return model


def build_frozen(f,cutoff,seed):
    release=FINE/f"{f}/complement_native"
    assert sha_file(release/"receipt.json")==read_json(FINE/"receipt.json")["fits"][f"{f}/complement_native"]
    head=fine.load(release,960,cutoff)
    aux=BANK/str(seed)/str(f)/"observed_prefix"
    return head,read_prefix(aux)


def run(seed,role,budget,arms,smoke):
    torch.backends.cuda.matmul.allow_tf32=False
    source,patch,old,helper=MatchedWindows(),PatchArchive(),HiddenArchive(),Support()
    out=OUT/f"{role}_{seed}_{budget}"
    config=out/"definition.json"
    metadata=dict(code={k:sha_file(ROOT/k) for k in ("fit_patch.py","patch_readout.py","PROTOCOL.md")},
                  patches=sha_file(RECORD/"receipt.json"),fine=sha_file(FINE/"receipt.json"),
                  lawful_prefix=sha_file(BANK/str(seed)/"receipt.json"),source=source.provenance,
                  seed=seed,role=role,budget=budget,arms=list(arms),grouped_holdout=True)
    if not smoke:
        out.mkdir(exist_ok=True,parents=True)
        if not config.exists():
            write(config,metadata)
        assert read_json(config)==metadata
    evaluated,utility,source_stats,fit_proofs,space_proofs=[],[],[],{},{}
    for f,_ in enumerate(FOLDS):
        a,b,targets,matched,_,cutoff,*_ = source.fold(f)
        n=len(a.data["rows"])
        ids=matched_ids(matched,n)
        select=[ids["measured"],[i-n for i in ids["numerical"]]]
        scopes=(a,b)
        labeled=tuple(zip(scopes,select)) if role=="mixed" else (tuple(zip(scopes,select))[int(role=="numerical")],)
        physical=[fit_obs(p,k,patch) for p,k in labeled]
        coords=fit_coordinates({name:torch.cat([v[0][name] for v in physical]) for name in physical[0][0]},
                               torch.cat([v[1] for v in physical]))
        anchor,aux=build_frozen(f,cutoff,seed)
        prepared=[prepare(p,patch,old,coords,aux,anchor,cutoff,helper,k) for p,k in labeled]
        z=stack(*prepared) if len(prepared)==2 else prepared[0]
        y=torch.cat([p.data["y"][k] for p,k in labeled])
        index={v:i for i,v in enumerate(ids[role])}
        order=[[index[v] for v in draw] for draw in ordered_draws(matched,n,budget,seed+f)[role]]
        if smoke:
            for arm in arms:
                torch.manual_seed(seed)
                train(out,PatchReadout().cuda(),z,y,order[:4],[],arm,seed,None,True)
            print("real-window matched readout and gradient smoke",f,role,len(z),flush=True)
            return
        coordinate_path=out/f"coordinates_{f}.pt"
        basis,weights,rms=coords
        if not coordinate_path.exists():
            torch.save(({k:tuple(q.cpu() for q in v) for k,v in basis.items()},weights.cpu(),rms.cpu()),coordinate_path)
        space_proofs[str(f)]=sha_file(coordinate_path)
        source_hash=set(k for p,idx in labeled for k in tensor_keys(p.data["x"][idx]))
        held=[]
        for p in targets:
            assert source_hash.isdisjoint(tensor_keys(p.data["x"]))
            u=prepare(p,patch,old,coords,aux,anchor,cutoff,helper)
            held.append((p,u))
            records(evaluated,p,f,"patch_anchor",0,seed,u.anchor.cpu())
        for arm in arms:
            loc=out/f"{f}/{arm}"
            loc.mkdir(exist_ok=True,parents=True)
            torch.manual_seed(seed)
            train(loc,PatchReadout().cuda(),z,y,order,held,arm,seed,sha_file(config),False)
            fit_proofs[f"{f}/{arm}"]=sha_file(loc/"receipt.json")
            for step in [k for k in STEPS if k<=budget]:
                model=load(loc,step)
                for p,u in held:
                    delta=infer(model,u,arm).cpu()
                    point=u.anchor.cpu()+delta
                    records(evaluated,p,f,arm,step,seed,point)
                    signed_rows(utility,p,arm,role,f,seed,step,point,delta)
            print("terminal patch direction",seed,role,f,arm,flush=True)
        for space,value in z.features.items():
            source_stats.append(dict(fold=f,role=role,representation=space,samples=len(value),
                                     energy=float(value.square().mean()), rms=float(value.std())))
    result=with_columns(pd.DataFrame(evaluated))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not result.duplicated(key+["lead"]).any() and result.groupby(key).lead.nunique().eq(20).all()
    result.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(source_stats).to_csv(out/"fit_features.csv",index=False)
    save_receipt(out,"receipt.json",definition=sha_file(config),fits=fit_proofs,coordinates=space_proofs,
                 updates=len(fit_proofs)*budget,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    parser.add_argument("--role",choices=ROLES,default="mixed")
    parser.add_argument("--steps",type=int,choices=STEPS,default=480)
    parser.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    parser.add_argument("--smoke",action="store_true")
    x=parser.parse_args()
    configure()
    run(x.seed,x.role,x.steps,x.arms,x.smoke)
