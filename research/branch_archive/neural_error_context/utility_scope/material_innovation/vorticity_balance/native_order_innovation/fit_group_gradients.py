"""Compare a Reynolds-conditioned gradient projection with same-batch controls."""
import argparse
import itertools
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from coverage_directions import ROOT_OUT as DIRECTION,coverage_splits
from episode_data import Support
from fit_excitation_coverage import STEPS,extended,pick
from fit_signed_state import inputs,readouts
from fit_transition_correction import ROOT,TransitionCorrection,predict,train_tensors
from local_context_operator import SCALE
from native_contribution import OUT as NATIVE,positions
from probe_repeatability import PANEL_NAMES,load_panels
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from support_coordinate_operator import observed


OUT = ROOT/"group_gradient"
ARMS = ("average_gradient","reynolds_projection","mixed_projection")
HEAD = "direct_centered"


def schedule(rows,seed):
    by_group={}
    for g,p in rows.groupby("group"):
        by_group[g]=[]
        for _,v in p.groupby(["file","boundary"]):
            candidates=v.sort_values("rate")
            assert candidates.rate.tolist()==[1,2]
            by_group[g].append(candidates.index.to_list())
        assert len(by_group[g])>=2
    pairs=list(itertools.combinations(sorted(by_group),2))
    rng=np.random.default_rng(seed)
    draws=[]
    while len(draws)<STEPS[-1]:
        for j in rng.permutation(len(pairs)):
            a,b=pairs[int(j)]
            chosen=[by_group[g][i] for g in (a,b) for i in rng.choice(len(by_group[g]),2,replace=False)]
            draws.append([a,b,chosen])
    draws=draws[:STEPS[-1]]
    assert {k for a,b,c in draws for k in a_as_list(c)}==set(rows.index)
    return draws


def a_as_list(windows):
    return list(itertools.chain.from_iterable(windows))


def pack_gradient(net,loss):
    pieces=torch.autograd.grad(loss,tuple(net.parameters()))
    return torch.cat([a.reshape(-1) for a in pieces])


def direction(a,b,method):
    inner=a@b
    mean=(a+b)*.5
    norms=(a.norm(),b.norm())
    divisor=(norms[0]*norms[1]).clamp_min(1e-12)
    cosine=(inner/divisor).clamp(-1,1)
    proposed=mean
    if method!="average_gradient":
        cross=inner.clamp_max(0)
        proposal=mean-.5*cross*(b/norms[1].square().clamp_min(1e-12)+a/norms[0].square().clamp_min(1e-12))
        normalized=proposal*(mean.norm()/proposal.norm().clamp_min(1e-12))
        proposed=torch.where(proposal.norm()>1e-12,normalized,mean)
        assert (proposed.norm()-mean.norm()).abs().item()<2e-6
    return proposed,cosine,mean.norm()


def split(windows,method):
    if method=="mixed_projection":
        return (a_as_list(windows[:3:2]),a_as_list(windows[1::2]))
    return a_as_list(windows[:2]),a_as_list(windows[2:])


def train(raw,folder,draws,mode,seed,stamp):
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"receipt.json"
    if path.is_file():
        prior=read_json(path)
        assert prior["definition"]==stamp and read_json(folder/"draws.json")==draws
        assert all(sha_file(folder/k)==v for k,v in prior["products"].items())
        return
    torch.manual_seed(seed)
    net=TransitionCorrection().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.001)
    size=[v.numel() for v in net.parameters()]
    reshape=[v.shape for v in net.parameters()]
    log=[]
    torch.cuda.synchronize()
    begin=perf_counter()
    for step,(a,b,windows) in enumerate(draws,1):
        gradients,values=[],[]
        for j in split(windows,mode):
            delta,state=net(*(x[j] for x in raw["streams"]),HEAD)
            before=raw["c"][j]
            estimate=before+delta
            if step==1:
                assert torch.equal(estimate,before)
            loss=((estimate-raw["y"][j])/SCALE).square()
            gradients.append(pack_gradient(net,loss.mean()))
            if step%20==0 or step<=2:
                assert delta.mean(dim=2).abs().max().item()<6e-8
            values.append(torch.stack((loss.mean(),loss[:,:,0].mean(),loss[:,:,:5].mean(),loss[:,:,-5:].mean(),
                            delta.square().mean(),state.var(unbiased=False))).detach())
        d,cosine,raw_norm=direction(*gradients,mode)
        opt.zero_grad(set_to_none=True)
        for p,g,shape in zip(net.parameters(),d.split(size),reshape):
            p.grad=g.reshape(shape).contiguous()
        reduced=torch.nn.utils.clip_grad_norm_(net.parameters(),.25)
        old=torch.nn.utils.parameters_to_vector(net.parameters()).detach()
        opt.step()
        actual=(torch.nn.utils.parameters_to_vector(net.parameters()).detach()-old).norm()
        v=torch.cat((torch.stack(values).mean(0),torch.stack((cosine,raw_norm,d.norm(),reduced,actual))))
        log.append([step,a,b,*v.detach().cpu().tolist()])
        if step in STEPS:
            torch.save(net.state_dict(),folder/f"step{step}.pt")
    torch.cuda.synchronize()
    df=pd.DataFrame(log,columns=["step","group_a","group_b","mse","first","early5","late5","energy","state_var","cosine",
                                 "average_grad_norm","projected_grad_norm","before_clip","adam_step_norm"])
    assert np.isfinite(df.to_numpy()).all()
    df.to_csv(folder/"train.csv",index=False)
    write(folder/"draws.json",draws)
    write(path,dict(definition=stamp,updates=len(log),parameters=sum(size),halfbatch_gradients=2*len(log),
                    measured_seconds=perf_counter()-begin,products={p.name:sha_file(p) for p in folder.iterdir() if p!=path}))


def restore(folder,step):
    f=folder/f"step{step}.pt"
    assert sha_file(f)==read_json(folder/"receipt.json")["products"][f.name]
    n=TransitionCorrection().cuda().eval()
    n.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return n


def run(seed):
    cases,encoded,identity=load_panels()
    dst=OUT/str(seed)
    dst.mkdir(parents=True,exist_ok=True)
    native=NATIVE/str(seed)
    secondary=DIRECTION/str(seed)
    note=dst/"definition.json"
    cfg=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"GRADIENT_PROTOCOL.md"),data=identity,seed=seed,
             controls=sha_file(native/"receipt.json"),strong_secondary=sha_file(secondary/"receipt.json"),
             predictor=sha_file(ROOT/"fit_transition_correction.py"),head=HEAD,arms=list(ARMS),steps=list(STEPS))
    if note.is_file():
        assert read_json(note)==cfg
    else:
        write(note,cfg)
    stamp=sha_file(note)
    helper=Support()
    stream=tuple(train_tensors(p,q,observed(p,helper)) for p,q in zip(cases,encoded))
    source=extended(dict(encoded[1],streams=stream[1]),dict(encoded[2],streams=stream[2]),("c","y"),("streams",))
    weights,raw,monitors={},[],[]
    for fold,held in enumerate(FOLDS):
        _,(fold_scope,_)=coverage_splits(cases,encoded,held)
        table=fold_scope["rows"]
        train_set=pick(source,positions(source,table),table,("c","y"),("streams",))
        draws=schedule(table,seed+fold)
        tests=[]
        for scope,p,data in zip(PANEL_NAMES,cases,stream):
            _,j=fold_arrays(p["rows"].to_dict("records"),held)
            assert not set(table.actual_file)&set(p["rows"].iloc[j].file)
            tests.append((scope,inputs(p,j),tuple(s[j] for s in data),p["c"][j]))
        for mode in ARMS:
            current=dst/str(fold)/mode
            train(train_set,current,draws,mode,seed,stamp)
            weights[f"{fold}/{mode}"]=sha_file(current/"receipt.json")
            for step in STEPS:
                model=restore(current,step)
                for scope,meta,data,center in tests:
                    y=center+predict(data,HEAD,model)
                    raw.extend(dict(x,scope=scope) for x in readouts(meta,y,mode,step,seed,"numerical",fold))
            log=pd.read_csv(current/"train.csv")
            log=log.assign(fold=fold,mode=mode,negative=log.cosine.lt(0.),stage=np.where(log.step.le(STEPS[0]),"first","later"))
            monitors.append(log)
            print(seed,fold,mode,"complete",flush=True)
    p=pd.DataFrame(raw)
    p=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    old=checked(native,"physical_leads.csv.gz")
    e=checked(secondary,"physical_leads.csv.gz")
    p=pd.concat((p,old,e[e.arm.isin(("source_base","source_history"))].assign(checkpoint=0)),ignore_index=True)
    k=["scope","file","boundary","rate","arm","checkpoint"]
    assert p.groupby(k).lead.nunique().eq(20).all() and not p.duplicated(k+["lead"]).any()
    p.to_csv(dst/"physical_leads.csv.gz",index=False,compression=GZIP)
    cols=["cosine","negative","mse","energy","adam_step_norm"]
    pd.concat(monitors).groupby(["fold","mode","stage"],as_index=False)[cols].mean().to_csv(dst/"grad_summary.csv",index=False)
    write(dst/"receipt.json",dict(definition=stamp,fits=weights,updates=len(weights)*STEPS[-1],new_native_denoises=0,
                                  new_confirmation_opened=0,
                                  products={f.name:sha_file(f) for f in dst.iterdir() if f.is_file() and f.name!="receipt.json"}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    run(cli.parse_args().seed)
