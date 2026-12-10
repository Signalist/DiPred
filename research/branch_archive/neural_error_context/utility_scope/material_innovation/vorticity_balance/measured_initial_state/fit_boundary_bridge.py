"""Train a learned observed-boundary state against complete future velocity targets."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire import CACHE
from acquire_poitiers import sha_file,write
from boundary_state import BoundaryState,MODES,raw_features,select
from fit_measured_scope import STEPS,with_columns
from fit_signed_state import inputs,readouts
from initial_inputs import KEYS,ROOT,fields,fold,observed,sources
from issue_nested_motion import OUT as NESTED
from local_context_operator import SCALE
from physical_scores import fit_scores
from replicate_middle_direct import draws
from run_innovations import read_json
from score_external import GZIP

OUT=ROOT/"bridge"


def fit(report,x,base,truth,order,arm,seed,definition):
    report.mkdir(parents=True,exist_ok=True)
    proof=report/"receipt.json"
    if proof.exists():
        r=read_json(proof)
        assert r["definition"]==definition and read_json(report/"order.json")==order
        assert all(sha_file(report/k)==v for k,v in r["products"].items())
        return
    torch.manual_seed(seed)
    net=BoundaryState().cuda()
    optim=torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.001)
    buffer=[]
    for j,ix in enumerate(order,1):
        add,state=net(*(z[ix] for z in x),arm)
        loss=((base[ix]+add-truth[ix])/SCALE).square()
        if j==1:
            assert not add.any() and state.var()>0
        optim.zero_grad(set_to_none=True)
        loss.mean().backward()
        grad=nn.utils.clip_grad_norm_(net.parameters(),.8)
        z=net.seed[0].weight.grad.norm()
        w=net.gate.weight.grad.norm()
        if j==2:
            assert z>0 and w>0
        optim.step()
        metrics=(loss.mean(),loss[:,:,0].mean(),loss[:,:,:5].mean(),loss[:,:,-5:].mean(),
                 add.square().mean(),state.var(),grad,z,w)
        buffer.append((j,*torch.stack(metrics).detach().cpu().tolist()))
        if j in STEPS:
            torch.save(net.state_dict(),report/f"step{j}.pt")
    assert np.isfinite(buffer).all()
    pd.DataFrame(buffer,columns=("step","mse","first","early5","late5","increment_energy","state_variance",
                                "grad","initial_grad","transition_grad")).to_csv(report/"train.csv",index=False)
    write(report/"order.json",order)
    write(proof,dict(definition=definition,parameters=sum(p.numel() for p in net.parameters()),updates=len(buffer),
          products={p.name:sha_file(p) for p in report.iterdir() if p!=proof}))


def restore(folder,step):
    p=folder/f"step{step}.pt"
    assert read_json(folder/"receipt.json")["products"][p.name]==sha_file(p)
    net=BoundaryState().cuda().eval()
    net.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
    return net


@torch.inference_mode()
def predict(net,parts,arm,audit):
    leads,initial=[],[]
    for q in zip(*(v.split(8) for v in parts)):
        direct,state=net(*q,arm)
        leads.append(direct.cpu())
        if audit:
            r,reset=net(*q,arm,reset=True)
            before=(direct-r).square().mean(dim=(1,3,4)).sqrt()
            saved=state.square().mean(dim=(1,3,4)).sqrt()
            changed=(state-reset).square().mean(dim=(1,3,4)).sqrt()
            initial.extend(torch.stack((before,saved,changed),dim=-1).cpu().tolist())
    return torch.cat(leads),initial


def run(seeds):
    panels,groups,middle,archive=sources()
    bank=fields((*panels.values(),middle))
    direct=read_json(NESTED/"receipt.json")
    path=CACHE/direct["cache"]
    assert sha_file(path)==direct["cache_sha256"] and not direct["future_targets_in_cache"]
    locked=torch.load(path,map_location="cpu",weights_only=True)
    for seed in seeds:
        out=OUT/str(seed)
        out.mkdir(parents=True,exist_ok=True)
        definition=out/"definition.json"
        spec=dict(code=sha_file(__file__),model=sha_file(ROOT/"boundary_state.py"),
                  protocol=sha_file(ROOT/"BRIDGE_PROTOCOL.md"),data=archive,
                  nested=sha_file(NESTED/"receipt.json"),seed=seed,steps=list(STEPS),modes=list(MODES))
        if not definition.exists():
            write(definition,spec)
        assert read_json(definition)==spec
        rows,checks,fitted=[],[],{}
        for f,h in enumerate(groups):
            old,more,source,test,held,ids,scope=fold(panels,h,middle,f)
            note=locked["folds"][f]
            assert note["train_rows"]==source["rows"][KEYS].to_dict("records")
            assert note["outer_rows"]==held["rows"][KEYS].to_dict("records")
            D,V=note["train"].cuda(),note["outer"].cuda()
            donor=raw_features(source,observed(source,bank),D)
            eval_=raw_features(held,observed(held,bank),V)
            order=draws(old,more,f,seed)
            labels=inputs(test,ids)
            rows.extend(dict(x,scope=scope) for x in readouts(labels,V,"fixed_motion",0,seed,"measured",f))
            for mode in MODES:
                key=f"{f}/{mode}"
                report=out/key
                donor_mode=select(donor,mode)
                target=select(eval_,mode)
                fit(report,donor_mode,D,source["y"],order,mode,seed,sha_file(definition))
                fitted[key]=sha_file(report/"receipt.json")
                for step in STEPS:
                    net=restore(report,step)
                    delta,memory=predict(net,target,mode,audit=step==480)
                    rows.extend(dict(x,scope=scope) for x in readouts(labels,V.cpu()+delta,mode,step,seed,"measured",f))
                    for case,delta_trace in zip(labels.rows,memory):
                        checks.extend(dict(scope=scope,arm=mode,fold=f,seed=seed,rate=case["rate"],file=case["file"],
                                           boundary=case["boundary"],lead=i,forecast_movement=a,state_rms=b,changed_state_rms=c)
                                      for i,(a,b,c) in enumerate(delta_trace,1))
                print(seed,f,mode,"complete-window bridge trained",flush=True)
        q=with_columns(pd.DataFrame(rows))
        index=["scope","file","boundary","rate","arm","checkpoint"]
        assert not q.duplicated(index+["lead"]).any() and q.groupby(index).lead.nunique().eq(20).all()
        pairs=[(a,"fixed_motion") for a in MODES]
        pairs.extend(("bridge_aligned",r) for r in MODES[1:])
        summary=fit_scores(q,pairs,STEPS)
        files={"physical_leads.csv.gz":q,"paired.csv":summary,"initial_reset.csv.gz":pd.DataFrame(checks)}
        for name,fr in files.items():
            fr.to_csv(out/name,index=False,compression=GZIP if name.endswith(".gz") else None)
        write(out/"receipt.json",dict(definition=sha_file(definition),fits=fitted,updates=len(fitted)*STEPS[-1],
              new_native_denoises=0,new_confirmation_opened=0,products={x:sha_file(out/x) for x in files}))
        print(summary.query("view=='full'&rate==0&metric=='mse'&checkpoint==480&arm=='bridge_aligned'")[
              ["scope","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",choices=(42,7,109),default=[42])
    run(p.parse_args().seeds)
