"""Learn local state coherence from real training residuals, without deployment retrieval."""
import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from episode_model import UNIT, coarse
from fit_episode import FITS, strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_response_reliability import assemble
from hidden_cache import RECORD, HiddenArchive, tensor_keys
from medium_matching import matched_ids
from prepare_prefix_direction import CUTS, common_observed
from response_reliability import ResponseInputs, ResponseReliability, local_response
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from stage_geometry import tiles
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
MODES=("pair_aligned","pair_mse","pair_wrong","pair_history_query","pair_motion")
STEPS=(240,480,960)
AUX=0.02
TEMPERATURE=.25


@torch.no_grad()
def observed_motion(panel,ids,standard):
    x=panel.data["x"][ids]
    rate=x.new_tensor(panel.data["rows"].iloc[ids].rate.to_numpy())
    obs=coarse(common_observed(x,rate))
    changes=torch.cat([obs[:,:,c:c+2]-obs[:,:,c-1:c] for c in CUTS],dim=2)/UNIT
    residual=standard.error.movedim(-1,3).flatten(2,3)
    delta=changes*(residual.norm(dim=1,keepdim=True)/changes.norm(dim=1,keepdim=True).clamp_min(1e-8))
    use=changes.norm(dim=1,keepdim=True)>1e-8
    perpendicular=torch.stack((-residual[:,1],residual[:,0]),dim=1)
    control=torch.where(use,delta,perpendicular)
    torch.testing.assert_close(control.norm(dim=1),residual.norm(dim=1),rtol=3e-5,atol=2e-6)
    a,b,c=local_response(control)
    return replace(standard,error=a,predicted=b,base=c)


def controls(rows,device):
    file, group, rate=(rows[k].to_numpy() for k in ("file","group","rate"))
    mask=(file[:,None]!=file[None,:])&(group[:,None]!=group[None,:])&(rate[:,None]==rate[None,:])
    indices=np.broadcast_to(np.arange(len(rows)),mask.shape).copy()
    for i,m in enumerate(mask):
        selected=np.flatnonzero(m)
        indices[i,selected]=np.roll(selected,1)
    return tuple(torch.as_tensor(x,device=device) for x in (mask,indices))


def pair_objective(z, truth, mask, permutation, arm):
    z=F.avg_pool3d(z,(4,2,2)).permute(1,2,3,4,0)
    prediction=F.normalize(z.movedim(0,-1),dim=-1,eps=1e-6)
    label=F.normalize(truth.permute(1,2,3,0,4),dim=-1,eps=1e-6)
    logits=torch.einsum("thwic,thwjc->thwij",prediction,prediction)/TEMPERATURE
    actual=torch.einsum("thwic,thwjc->thwij",label,label)/TEMPERATURE
    target=actual.masked_fill(~mask,-1e4).softmax(-1)
    if arm=="pair_wrong":
        target=target.gather(-1,permutation.expand_as(actual))
    log_prob=logits.masked_fill(~mask,-1e4).log_softmax(-1)
    use=mask.sum(dim=-1)>1
    penalty=F.kl_div(log_prob,target,reduction="none").sum(dim=-1)
    support=use.sum().clamp_min(1)*penalty.shape[0]*penalty.shape[1]*penalty.shape[2]
    return (penalty*use).sum()/support,use.sum()


def features(data,indices,arm):
    original,motion=data
    if arm=="pair_motion":
        return motion.view(indices,"response_signed")
    kind="response_history_query" if arm=="pair_history_query" else "response_signed"
    return original.view(indices,kind)


def forward(model,data,indices,arm):
    return model(*features(data,indices,arm),"response_parallel")


@torch.inference_mode()
def predict(model,data,arm):
    n=len(data[0])
    parts=[forward(model,data,ids,arm)[:2] for ids in torch.arange(n).split(8)]
    return tuple(torch.cat([x[j].cpu() for x in parts]) for j in range(2))


def grad_relation(primary,aux,net):
    subset=(net.visible[0].weight,net.state[0].weight,net.proposal.weight,net.quality[0].weight)
    a,b=[torch.cat([q.detach().flatten() for q in torch.autograd.grad(k,subset,retain_graph=True)])
         for k in (primary,aux)]
    n1,n2=a.norm(),b.norm()
    return n1,n2,torch.dot(a,b)/(n1*n2).clamp_min(1e-20)


def fit(path,data,y,meta,order,held,seed,arm,identity,smoke):
    if not smoke and (path/"receipt.json").exists():
        assert verify(path)["definition"]==identity and verify(path)["mode"]==arm
        return
    torch.manual_seed(seed)
    model=ResponseReliability().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    anchor=data[0].anchor
    error=tiles(coarse(y-anchor))
    rows,valid,diagnostics=[],[],[]
    ts=perf_counter()
    effective=0
    for step,ids in enumerate(order,1):
        delta,z,_,_=forward(model,data,ids,arm)
        future=anchor[ids]+delta
        r=(future-y[ids]).square()
        objective=r.mean()/UNIT**2
        mask,rotate=controls(meta.iloc[ids],y.device)
        aux,paired=pair_objective(z,error[ids],mask,rotate,arm)
        extra=aux*(0 if arm=="pair_mse" else AUX)
        n=paired.item()
        effective+=n
        if step in (2,120,240,480,960) and n:
            diagnostics.append([step,*torch.stack(grad_relation(objective,AUX*aux,model)).cpu().tolist()])
        opt.zero_grad(set_to_none=True)
        (objective+extra).backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),.8)
        if step==1:
            assert torch.equal(future,anchor[ids]) and model.decode[-1].weight.grad.norm()>0
        if step==2:
            assert model.visible[0].weight.grad.norm()>0 and model.state[0].weight.grad.norm()>0
        opt.step()
        stats=(r.mean(),r[:,:,0].mean(),r[:,:,:5].mean(),r[:,:,-5:].mean(),
               delta.square().mean(),z.var(),objective,aux,extra,norm)
        rows.append([step,*torch.stack(stats).detach().cpu().tolist(),n])
        if step in STEPS and not smoke:
            path.mkdir(exist_ok=True,parents=True)
            torch.save(model.state_dict(),path/f"step{step}.pt")
            for p,x in held:
                d,_=predict(model,x,arm)
                e=(d+x[0].anchor.cpu()-p.data["y"].cpu()).square().mean((1,3,4)).numpy()
                s=pd.DataFrame(e).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                valid.append([step,p.scope,s.mean(),s.iloc[0],s.iloc[:5].mean(),s.iloc[-5:].mean()])
    assert effective>0, "Use batches with distinct originals and Reynolds groups."
    t=pd.DataFrame(rows,columns=("step","mse","first","early5","late5","energy","state_var","point_scaled",
                                 "pair_kl","pair_weighted","gradient","eligible_queries"))
    assert np.isfinite(t.to_numpy()).all()
    if not smoke:
        t.to_csv(path/"train.csv",index=False)
        fields=("step","mse_gradient","weighted_pair_gradient","cosine")
        pd.DataFrame(diagnostics,columns=fields).to_csv(path/"gradient_comparison.csv",index=False)
        cols=("step","scope","mse","first","early5","late5")
        pd.DataFrame(valid,columns=cols).to_csv(path/"validation.csv",index=False)
        save_receipt(path,"receipt.json",definition=identity,mode=arm,eligible_queries=effective,
                     updates=len(order),parameters=sum(p.numel() for p in model.parameters()),
                     seconds=perf_counter()-ts,new_native_denoises=0,new_confirmation_opened=0)


def load(path,step):
    weight=path/f"step{step}.pt"
    assert sha_file(weight)==read_json(path/"receipt.json")["products"][weight.name]
    model=ResponseReliability().cuda().eval()
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    return model


def run(seed,role,smoke):
    bank,archive=MatchedWindows(),HiddenArchive()
    out=ROOT/"fits"/f"{role}_{seed}"
    dependency=FITS/f"{role}_prefix_{seed}_480"
    ident=dict(code={k:sha_file(ROOT/k) for k in ("fit_pair_state.py","PAIR_TRAINING.md")},
               data=bank.provenance,archive=sha_file(RECORD/"receipt.json"),
               architecture=sha_file(Path(ResponseReliability.forward.__code__.co_filename)),
               source_order=sha_file(dependency/"receipt.json"),role=role,seed=seed,modes=list(MODES))
    note=out/"definition.json"
    if not smoke:
        out.mkdir(exist_ok=True,parents=True)
        if not note.exists():
            write(note,ident)
        assert read_json(note)==ident
    all_scores,terms,fits=[],[],{}
    for f in range(len(FOLDS)):
        a,b,targets,matches,_,cutoff,*_=bank.fold(f)
        n=len(a.data["rows"])
        take=matched_ids(matches,n)
        d=[(a,take["measured"])]
        if role=="mixed":
            d.append((b,[i-n for i in take["numerical"]]))
        anchor,proxy=strategy(role,f,seed,cutoff)
        sources=[assemble(p,ix,archive,anchor,proxy) for p,ix in d]
        alt=[observed_motion(p,ix,x) for (p,ix),x in zip(d,sources)]
        data=tuple(ResponseInputs.merge(*part) for part in (sources,alt))
        y=torch.cat([p.data["y"][ix] for p,ix in d])
        meta=pd.concat([p.data["rows"].iloc[ix] for p,ix in d],ignore_index=True)
        order=read_json(dependency/str(f)/"direct_moment"/"order.json")
        assert len(order)==480
        order=order+order
        if smoke:
            for arm in MODES:
                fit(out,data,y,meta,order[:10],[],seed,arm,None,True)
            print("Exact zero correction and live matched pair-state training.",flush=True)
            return
        seen={k for p,ix in d for k in tensor_keys(p.data["x"][ix])}
        held=[]
        for p in targets:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            x=assemble(p,slice(None),archive,anchor,proxy)
            held.append((p,(x,observed_motion(p,slice(None),x))))
            records(all_scores,p,f,"analogue_anchor",0,seed,x.anchor.cpu())
        for arm in MODES:
            folder=out/str(f)/arm
            fit(folder,data,y,meta,order,held,seed,arm,sha_file(note),False)
            fits[f"{f}/{arm}"]=sha_file(folder/"receipt.json")
            for step in STEPS:
                net=load(folder,step)
                for p,x in held:
                    delta,_=predict(net,x,arm)
                    point=x[0].anchor.cpu()+delta
                    records(all_scores,p,f,arm,step,seed,point)
                    signed_rows(terms,p,arm,role,f,seed,step,point,delta)
            print("Source-paired versus physical point supervision",role,seed,f,arm,flush=True)
    raw=with_columns(pd.DataFrame(all_scores))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not raw.duplicated(key+["lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(terms).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(note),fits=fits,updates=len(fits)*STEPS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",choices=(42,7,109),type=int,default=42)
    cli.add_argument("--role",choices=("measured","mixed"),default="measured")
    cli.add_argument("--smoke",action="store_true")
    a=cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run(a.seed,a.role,a.smoke)
