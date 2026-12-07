"""Fit local correspondence using the registered complete physical residual."""
import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from episode_model import UNIT
from fit_episode import FITS, assemble, strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_patch import clocks
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from local_match import ARMS,Matcher,from_episode,local_bank,merge,sites,swap_sites
from medium_matching import matched_ids
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
CHECKPOINTS=(240,480)


@torch.no_grad()
def pack(p,idx,archive,anchor,proxy):
    ep=assemble(p,idx,archive,anchor,proxy,None)
    x,rate=clocks(p,idx)
    refs=p.data["refs"]
    return from_episode(ep,x,rate,refs["native"][idx],refs[HISTORY][idx])


@torch.inference_mode()
def predict(net,x,arm,*,detail=False):
    output=[]
    for batch in torch.arange(len(x)).split(6):
        delta,value,weights=net(*x.view(batch,arm))
        if detail:
            patch=weights.unflatten(-1,(6,9))
            mass=patch[...,4].sum(-1)
            entropy=-(weights*weights.clamp_min(1e-9).log()).sum(-1)
            output.append((delta.cpu(),mass.mean((1,2)).cpu(),entropy.mean((1,2)).cpu(),
                           value[:,-2:].square().mean((1,3,4)).cpu()))
        else:
            output.append((delta.cpu(),))
    return tuple(torch.cat(part) for part in zip(*output))


@torch.inference_mode()
def short_check(net,x,p,arm,fold,seed):
    fit=x.episode.history_features
    actual=x.episode.outcomes
    val=[]
    for slots in torch.arange(len(x)).split(8):
        _,d,_=net.retrieve(fit[slots,:,4:],fit[slots,:,:4],actual[slots,:,:4],arm)
        base=actual[slots,:,4:]*UNIT
        val.extend(torch.stack(((base-d[:,-2:]*UNIT).square().mean((1,3,4)),base.square().mean((1,3,4))),
                               dim=-1).cpu().tolist())
    key=p.data["rows"][["file","group","rate","boundary"]].to_dict("records")
    return [dict(**k,scope=p.scope,fold=fold,seed=seed,arm=arm,lead=i,adapted_mse=a,base_mse=b)
            for k,result in zip(key,val) for i,(a,b) in enumerate(result,1)]


def fit(directory,source,target,order,held,arm,seed,signature,smoke):
    if not smoke and (directory/"receipt.json").exists():
        assert verify(directory)["definition"]==signature and read_json(directory/"order.json")==order
        return
    torch.manual_seed(seed)
    net=Matcher().cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.001)
    start=perf_counter()
    trace,valid=[],[]
    for k,ix in enumerate(order,1):
        delta,state,pair=net(*source.view(ix,arm))
        point=source.anchor[ix]+delta
        e=(point-target[ix]).square()
        optimizer.zero_grad(set_to_none=True)
        (e.mean()/UNIT**2).backward()
        grad=nn.utils.clip_grad_norm_(net.parameters(),.8)
        geometry=net.geometry[0].weight.grad.norm()
        read=net.content[0].weight.grad.norm()
        if k==1:
            assert torch.equal(point,source.anchor[ix])
            assert net.decode[-1].weight.grad.norm()>0
        if k==2:
            assert geometry>0 and read>0 and net.clock.weight.grad.norm()>0 and net.scale.grad.abs()>0
        optimizer.step()
        scalar=(e.mean(),e[:,:,:1].mean(),e[:,:,:5].mean(),e[:,:,-5:].mean(),delta.square().mean(),
                state.var(),pair.unflatten(-1,(6,9))[...,4].sum(-1).mean(),grad,geometry,read)
        trace.append([k,*torch.stack(scalar).detach().cpu().tolist()])
        if not smoke and k in CHECKPOINTS:
            torch.save(net.state_dict(),directory/f"step{k}.pt")
        if not smoke and k in (120,*CHECKPOINTS):
            for p,x in held:
                physical=(x.anchor.cpu()+predict(net,x,arm)[0]-p.data["y"].cpu()).square().mean((1,3,4))
                f=pd.DataFrame(physical.numpy()).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                valid.append([k,p.scope,f.mean(),f.iloc[0],f.iloc[:5].mean(),f.iloc[-5:].mean()])
    if smoke:
        return
    columns=["step","mse","first","early5","late5","increment_energy","state_variance",
             "center_probability","gradient","geometry_gradient","value_gradient"]
    order_table=pd.DataFrame(trace,columns=columns)
    assert order_table.notna().all().all()
    order_table.to_csv(directory/"train.csv",index=False)
    pd.DataFrame(valid,columns=["step","scope","mse","first","early5","late5"]).to_csv(directory/"validation.csv",index=False)
    write(directory/"order.json",order)
    save_receipt(directory,"receipt.json",definition=signature,updates=len(order),seconds=perf_counter()-start,
                 parameters=sum(p.numel() for p in net.parameters()),new_native_denoises=0,new_confirmation_opened=0)


def load(where,step):
    path=where/f"step{step}.pt"
    assert sha_file(path)==read_json(where/"receipt.json")["products"][path.name]
    net=Matcher().cuda().eval()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net


def run(role,seed,smoke):
    torch.backends.cuda.matmul.allow_tf32=False
    bank,archive=MatchedWindows(),HiddenArchive()
    original=FITS/f"{role}_prefix_{seed}_480"
    verify(original)
    path=ROOT/"fits"/f"{role}_{seed}"
    config=path/"definition.json"
    signature=dict(code={p:sha_file(ROOT/p) for p in ("local_match.py","fit_match.py","PROTOCOL.md")},
                   source=bank.provenance,reference=sha_file(original/"receipt.json"),
                   native=sha_file(RECORD/"receipt.json"),arms=list(ARMS),role=role,seed=seed)
    if not smoke:
        path.mkdir(exist_ok=True,parents=True)
        if not config.exists():
            write(config,signature)
        assert read_json(config)==signature
    raw,utility,short,calibration,proof=[],[],[],[],{}
    for fold,_ in enumerate(FOLDS):
        a,b,targets,matches,_,cut,*_=bank.fold(fold)
        n=len(a.data["rows"])
        ids=matched_ids(matches,n)
        selection=[(a,ids["measured"]),(b,[j-n for j in ids["numerical"]])]
        selection=selection if role=="mixed" else selection[:1]
        anchor,proxy=strategy(role,fold,seed,cut)
        source=[pack(p,slots,archive,anchor,proxy) for p,slots in selection]
        train=merge(*source) if role=="mixed" else source[0]
        y=torch.cat([p.data["y"][slots] for p,slots in selection])
        order=read_json(original/str(fold)/"direct_moment"/"order.json")
        if smoke:
            values=local_bank(train.episode.outcomes[:2])
            assert torch.equal(values[...,4,:],sites(train.episode.outcomes[:2]))
            assert torch.equal(values.sort(dim=4).values,swap_sites(values).sort(dim=4).values)
            for mode in ARMS:
                fit(path,train,y,order[:4],[],mode,seed,None,True)
            print("real coarse grid, observed keys, preserved candidate set and gradient",flush=True)
            return
        seen={t for p,slots in selection for t in tensor_keys(p.data["x"][slots])}
        held=[]
        for p in targets:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            x=pack(p,slice(None),archive,anchor,proxy)
            held.append((p,x))
            records(raw,p,fold,"match_anchor",0,seed,x.anchor.cpu())
        for mode in ARMS:
            node=path/str(fold)/mode
            node.mkdir(exist_ok=True,parents=True)
            fit(node,train,y,order,held,mode,seed,sha_file(config),False)
            proof[f"{fold}/{mode}"]=sha_file(node/"receipt.json")
            for check in CHECKPOINTS:
                net=load(node,check)
                for p,x in held:
                    delta,center,entropy,retrieved=predict(net,x,mode,detail=True)
                    point=x.anchor.cpu()+delta
                    records(raw,p,fold,mode,check,seed,point)
                    signed_rows(utility,p,mode,role,fold,seed,check,point,delta)
                    for row,values in zip(p.data["rows"][["file","rate","group","boundary"]].to_dict("records"),
                                           torch.stack((center,entropy,retrieved),dim=-1).tolist()):
                        for lead,(m,e,s) in enumerate(values,1):
                            calibration.append(dict(**row,scope=p.scope,seed=seed,fold=fold,checkpoint=check,
                                                    arm=mode,lead=lead,center_mass=m,entropy=e,retrieved_error_energy=s))
                    if check==CHECKPOINTS[-1]:
                        short.extend(short_check(net,x,p,mode,fold,seed))
            print("matched local retrieval with direct current path",role,seed,fold,mode,flush=True)
    data=with_columns(pd.DataFrame(raw))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not data.duplicated(key+["lead"]).any() and data.groupby(key).lead.nunique().eq(20).all()
    data.to_csv(path/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(path/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(short).to_csv(path/"observed_leaveout.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(calibration).to_csv(path/"retrieval.csv.gz",index=False,compression=GZIP)
    save_receipt(path,"receipt.json",definition=sha_file(config),fits=proof,updates=len(proof)*CHECKPOINTS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=("mixed","measured"),default="mixed")
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    configure()
    run(args.role,args.seed,args.smoke)
