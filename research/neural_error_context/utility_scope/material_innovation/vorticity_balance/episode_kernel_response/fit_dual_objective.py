"""Test if an explicit observed validation loss aligns the learned solve with future correction."""
import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file,write
from data_band import MatchedWindows
from episode_model import Response,UNIT,stack
from fit_episode import FITS,ROOT,assemble,infer,load,observed_validation,strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive,RECORD
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"dual_fit"
ARMS={"dual_signed":"ridge_signed","dual_mispaired":"ridge_mispaired","dual_moment":"direct_moment"}
STEPS=(240,480)
LAMBDA=.5


def observed_loss(model,h,e,mode):
    src=model.basis(model.descriptor(h)).tanh()
    inner=model.adaptive(src[:,:,:4],e[:,:,:4],mode)
    observation=model.project(src[:,:,4:],inner)
    return (observation-e[:,:,4:]).square().mean()


def fit(where,source,truth,order,held,arm,proof):
    if (where/"receipt.json").exists():
        assert verify(where)["definition"]==proof
        return
    mode=ARMS[arm]
    torch.manual_seed(42)
    net=Response().cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.001)
    started=perf_counter()
    cols=["step","physical_mse","early5","late5","objective","held_observed_objective",
          "adaptive_energy","decoder_increment_energy","whole_gradient","shared_gradient",
          "auxiliary_to_future_gradient_ratio","gradient_cosine"]
    history,validation=[],[]
    for step,batch in enumerate(order,1):
        q,b,s,e,tag=source.view(batch,mode)
        d,feat,beta=net(q,b,s,e,tag)
        risk=(source.anchor[batch]+d-truth[batch]).square()
        target=risk.mean()/UNIT**2
        short=observed_loss(net,s,e,mode)
        value=target+LAMBDA*short
        share=(net.basis.weight,net.descriptor[0].weight)
        relative,alignment=None,None
        if step in (2,60,120,240,480):
            a=torch.cat([p.flatten() for p in torch.autograd.grad(target,share,retain_graph=True)])
            v=torch.cat([p.flatten() for p in torch.autograd.grad(short*LAMBDA,share,retain_graph=True)])
            assert torch.isfinite(a).all() and torch.isfinite(v).all()
            relative=float(v.norm()/a.norm().clamp_min(1e-10))
            alignment=float((a@v)/(a.norm()*v.norm()).clamp_min(1e-10))
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),.8)
        grad=net.basis.weight.grad.norm()
        if step==1:
            assert not d.any() and grad>0
        if step==2:
            assert grad>0 and relative is not None and relative>0
        optimizer.step()
        parts=(risk.mean(),risk[:,:,:5].mean(),risk[:,:,-5:].mean(),value,short,feat.square().mean(),
               d.square().mean(),norm,grad)
        history.append([step,*torch.stack(parts).detach().cpu().tolist(),relative,alignment])
        if step in STEPS:
            torch.save(net.state_dict(),where/f"step{step}.pt")
        if step in (120,*STEPS):
            for p,u in held:
                pred=u.anchor+infer(net,u,mode)
                risk=(pred-p.data["y"]).square().mean((1,3,4))
                files=pd.DataFrame(risk.cpu().numpy()).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                validation.append(dict(scope=p.scope,step=step,mse=files.mean(),first=files.iloc[0],
                                       early5=files.iloc[:5].mean(),late5=files.iloc[-5:].mean()))
    rows=pd.DataFrame(history,columns=cols)
    assert np.isfinite(rows[cols[:-2]].to_numpy()).all()
    rows.to_csv(where/"train.csv",index=False)
    pd.DataFrame(validation).to_csv(where/"validation.csv",index=False)
    write(where/"order.json",order)
    save_receipt(where,"receipt.json",definition=proof,updates=len(order),seconds=perf_counter()-started,
                 parameters=sum(p.numel() for p in net.parameters()),new_native_denoises=0,new_confirmation_opened=0)


def run(role):
    torch.backends.cuda.matmul.allow_tf32=False
    bank,archive=MatchedWindows(),HiddenArchive()
    original=FITS/f"{role}_prefix_42_480"
    original_receipt=verify(original)
    out=OUT/f"{role}_42"
    out.mkdir(exist_ok=True,parents=True)
    config=out/"definition.json"
    metadata=dict(code=sha_file(__file__),matched_base_score=sha_file(original/"receipt.json"),
                  source=bank.provenance,captured=sha_file(RECORD/"receipt.json"),role=role,seed=42,
                  observed_suffix_weight=LAMBDA,observation="two observed supports fit and third observed support validated",
                  arms=ARMS)
    if not config.exists():
        write(config,metadata)
    assert read_json(config)==metadata
    future,utilities,short,proof=[],[],[],{}
    for f,_ in enumerate(FOLDS):
        a,b,panels,matches,_,cutoff,*_=bank.fold(f)
        n=len(a.data["rows"])
        from medium_matching import matched_ids
        subset=matched_ids(matches,n)
        grouping=((a,subset["measured"]),(b,[p-n for p in subset["numerical"]]))
        selected=grouping if role=="mixed" else grouping[:1]
        anchor,aux=strategy(role,f,42,cutoff)
        train=[assemble(p,ix,archive,anchor,aux,None) for p,ix in selected]
        x=stack(*train) if len(train)==2 else train[0]
        y=torch.cat([p.data["y"][ix] for p,ix in selected])
        parent=original/f"{f}/ridge_signed"
        assert sha_file(parent/"receipt.json")==original_receipt["fits"][f"{f}/ridge_signed"]
        order=read_json(parent/"order.json")
        held=[(p,assemble(p,slice(None),archive,anchor,aux,None)) for p in panels]
        for p,u in held:
            records(future,p,f,"dual_anchor",0,42,u.anchor.cpu())
        for name,mode in ARMS.items():
            where=out/f"{f}/{name}"
            where.mkdir(exist_ok=True,parents=True)
            fit(where,x,y,order,held,name,sha_file(config))
            proof[f"{f}/{name}"]=sha_file(where/"receipt.json")
            for step in STEPS:
                model=load(where,step)
                for p,u in held:
                    d=infer(model,u,mode).cpu()
                    point=u.anchor.cpu()+d
                    records(future,p,f,name,step,42,point)
                    signed_rows(utilities,p,name,role,f,42,step,point,d)
                    if step==480:
                        meta=p.data["rows"][["file","group","rate","boundary"]].to_dict("records")
                        short.extend(observed_validation(model,u,meta,p.scope,f,42,name))
            print("observed suffix auxiliary target",role,f,name,flush=True)
    table=with_columns(pd.DataFrame(future))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not table.duplicated(key+["lead"]).any() and table.groupby(key).lead.nunique().eq(20).all()
    table.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utilities).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(short).to_csv(out/"observed_leaveout.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(config),fits=proof,updates=len(proof)*480,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=("mixed","measured"),default="measured")
    args=cli.parse_args()
    configure()
    run(args.role)
