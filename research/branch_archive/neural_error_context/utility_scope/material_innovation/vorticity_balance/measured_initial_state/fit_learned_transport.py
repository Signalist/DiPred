"""Test whether a real learned initial residual adds value beyond first-frame repair."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire import CACHE
from acquire_poitiers import sha_file,write
from fit_measured_scope import STEPS,with_columns
from fit_signed_state import inputs,readouts
from initial_inputs import ROOT,KEYS,SEED,fields,fold,observed,sources
from issue_nested_seed import OUT as SEEDS
from learned_transport import MODES,Transport,make_features
from local_context_operator import SCALE
from physical_scores import fit_scores
from replicate_middle_direct import draws
from run_innovations import read_json
from score_external import GZIP

OUT=ROOT/"transport"


def train(directory,x,base,truth,order,mode,tag):
    directory.mkdir(parents=True,exist_ok=True)
    r=directory/"receipt.json"
    if r.exists():
        notes=read_json(r)
        assert notes["definition"]==tag and read_json(directory/"order.json")==order
        assert all(sha_file(directory/k)==v for k,v in notes["products"].items())
        return
    torch.manual_seed(SEED)
    net=Transport().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.001)
    track=[]
    for j,indices in enumerate(order,1):
        change,state=net(*(z[indices] for z in x),mode)
        if j<=2:
            assert not change[:,:,0].any()
        if j==1:
            assert not change.any() and state.var()>0
        err=((base[indices]+change-truth[indices])/SCALE).square()
        opt.zero_grad(set_to_none=True)
        err.mean().backward()
        g=nn.utils.clip_grad_norm_(net.parameters(),.8)
        sg=net.init[0].weight.grad.norm()
        edge=net.edge.weight.grad.norm()
        if j==2:
            assert edge>0 and (sg>0)==(mode!="transport_blank")
        opt.step()
        d=(err.mean(),err[:,:,0].mean(),err[:,:,:5].mean(),err[:,:,-5:].mean(),
           change.square().mean(),state.var(),g,sg,edge)
        track.append((j,*torch.stack(d).detach().cpu().tolist()))
        if j in STEPS:
            torch.save(net.state_dict(),directory/f"step{j}.pt")
    assert np.isfinite(track).all()
    names=("step","mse","first","early5","late5","energy","state_variance","grad","initial_grad","transport_grad")
    pd.DataFrame(track,columns=names).to_csv(directory/"train.csv",index=False)
    write(directory/"order.json",order)
    write(r,dict(definition=tag,parameters=sum(p.numel() for p in net.parameters()),updates=len(track),
          products={p.name:sha_file(p) for p in directory.iterdir() if p!=r}))


def restore(folder,step):
    path=folder/f"step{step}.pt"
    assert sha_file(path)==read_json(folder/"receipt.json")["products"][path.name]
    net=Transport().cuda().eval()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net


@torch.inference_mode()
def predict(net,data,arm,inspect=False):
    values,trace=[],[]
    for d in zip(*(v.split(8) for v in data)):
        change,state=net(*d,arm)
        assert not change[:,:,0].any()
        values.append(change.cpu())
        if inspect:
            alternate,other=net(*d,arm,reset=True)
            a=(change-alternate).square().mean(dim=(1,3,4)).sqrt()[:,1:]
            b=(state-other).square().mean(dim=(1,3,4)).sqrt()
            c=state.square().mean(dim=(1,3,4)).sqrt()
            trace.extend(torch.stack((a,b,c),dim=-1).cpu().tolist())
    return torch.cat(values),trace


def run():
    p,groups,extra,archive=sources()
    bank=fields((*p.values(),extra))
    note=read_json(SEEDS/"receipt.json")
    path=CACHE/note["cache"]
    assert sha_file(path)==note["cache_sha256"] and not note["future_targets_in_cache"]
    releases=torch.load(path,map_location="cpu",weights_only=True)
    OUT.mkdir(exist_ok=True)
    freeze=OUT/"definition.json"
    proof=dict(code=sha_file(__file__),model=sha_file(ROOT/"learned_transport.py"),
               protocol=sha_file(ROOT/"TRANSPORT_PROTOCOL.md"),nested=sha_file(SEEDS/"receipt.json"),data=archive,
               steps=list(STEPS),seed=SEED,modes=list(MODES))
    if not freeze.exists():
        write(freeze,proof)
    assert read_json(freeze)==proof
    rows,diagnostics,history=[],[],{}
    for f,h in enumerate(groups):
        a,b,ds,panel,test,ids,scope=fold(p,h,extra,f)
        frozen=releases["folds"][f]
        assert frozen["train_rows"]==ds["rows"][KEYS].to_dict("records")
        assert frozen["outer_rows"]==test["rows"][KEYS].to_dict("records") and frozen["scope"]==scope
        v,w,z,y=(frozen[k].cuda() for k in ("primary_train","primary_outer","seed_train","seed_outer"))
        p_train=make_features(ds,observed(ds,bank),z,v)
        p_eval=make_features(test,observed(test,bank),y,w)
        fixed,centre=v.clone(),w.clone()
        fixed[:,:,0]+=z
        centre[:,:,0]+=y
        observed_labels=inputs(panel,ids)
        order=draws(a,b,f,SEED)
        for name,point in (("fixed_motion",w),("seed_only",centre)):
            rows.extend(dict(r,scope=scope) for r in readouts(observed_labels,point,name,0,SEED,"measured",f))
        for arm in MODES:
            tag=f"{f}/{arm}"
            branch=OUT/tag
            train(branch,p_train,fixed,ds["y"],order,arm,sha_file(freeze))
            history[tag]=sha_file(branch/"receipt.json")
            for step in STEPS:
                delta,trace=predict(restore(branch,step),p_eval,arm,inspect=step==480)
                forecast=centre.cpu()+delta
                assert torch.equal(forecast[:,:,0],centre[:,:,0].cpu())
                rows.extend(dict(r,scope=scope) for r in readouts(observed_labels,forecast,arm,step,SEED,"measured",f))
                for r,seq in zip(observed_labels.rows,trace):
                    diagnostics.extend(dict(scope=scope,fold=f,arm=arm,file=r["file"],boundary=r["boundary"],
                                            rate=r["rate"],lead=i+2,prediction_rms=a,change_rms=b,state_rms=c)
                                       for i,(a,b,c) in enumerate(seq))
            print(f,arm,"matched learned transport evaluated",flush=True)
    data=with_columns(pd.DataFrame(rows))
    keys=["scope","file","boundary","rate","arm","checkpoint"]
    assert not data.duplicated(keys+["lead"]).any() and data.groupby(keys).lead.nunique().eq(20).all()
    pair=[(a,r) for a in MODES for r in ("fixed_motion","seed_only")]
    pair.extend(("transport_seed",b) for b in MODES[1:])
    result=fit_scores(data,pair,STEPS)
    files={"physical_leads.csv.gz":data,"paired.csv":result,"initial_sensitivity.csv.gz":pd.DataFrame(diagnostics)}
    for name,value in files.items():
        value.to_csv(OUT/name,index=False,compression=GZIP if name.endswith(".gz") else None)
    write(OUT/"receipt.json",dict(definition=sha_file(freeze),fits=history,updates=len(history)*STEPS[-1],
          new_native_denoises=0,new_confirmation_opened=0,products={k:sha_file(OUT/k) for k in files}))
    print(result.query("view=='full'&rate==0&metric=='mse'&checkpoint==480&arm=='transport_seed'")[
          ["scope","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
