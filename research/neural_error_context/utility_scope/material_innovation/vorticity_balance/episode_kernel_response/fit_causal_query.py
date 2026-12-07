"""Test query histories from the frozen forecast at the same physical lag as support."""
import argparse
from dataclasses import replace

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from data_band import MatchedWindows
from episode_model import basis_context,coarse,stack
from fit_episode import ROOT,assemble,fit,infer,load,observed_validation,strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from medium_matching import matched_ids,ordered_draws
from prepare_prefix_direction import BANK,common_observed
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"query_fit"
ARMS={"query_causal":("causal","ridge_signed"),"query_timestamp_only":("tag","ridge_signed"),
      "query_causal_moment":("causal","direct_moment"),"query_causal_mispaired":("causal","ridge_mispaired")}
STEPS=(240,480)


def query_reads(x,rates,v):
    path=coarse(torch.cat((x,v),dim=2)).transpose(1,2)
    n,t,h,w=v.shape[0],v.shape[2],path.shape[-2],path.shape[-1]
    query=torch.arange(t,device=x.device)+20
    frequency=(2//rates.long())[:,None,None]
    index=query[None,:,None]-frequency*torch.arange(10,0,-1,device=x.device)[None,None,:]
    assert index.min()>=0 and (index<query[None,:,None]).all()
    batch=torch.arange(n,device=x.device)[:,None,None]
    history=path[batch,index].permute(0,1,3,2,4,5).flatten(0,1)
    candidates=path[:,20:].reshape(n*t,2,1,h,w)
    time=x.new_full((n*t,1),.04)
    local=basis_context(history,candidates,time).reshape(n,t,12,h,w).transpose(1,2)
    tagged_past=coarse(common_observed(x,rates))
    tag=basis_context(tagged_past,coarse(v),x.new_full((n,t),.04))
    return local,tag


def make(panel,ids,archive,center,proxy):
    standard=assemble(panel,ids,archive,center,proxy,None)
    x=panel.data["x"][ids]
    rates=x.new_tensor(panel.data["rows"].rate.to_numpy())[ids]
    current,tag=query_reads(x,rates,standard.anchor)
    return dict(causal=replace(standard,current=current),tag=replace(standard,current=tag))


def run(role):
    torch.backends.cuda.matmul.allow_tf32=False
    data,archive=MatchedWindows(),HiddenArchive()
    out=OUT/f"{role}_42"
    out.mkdir(exist_ok=True,parents=True)
    note=out/"definition.json"
    identity=dict(code=sha_file(__file__),episode_optimizer=sha_file(ROOT/"fit_episode.py"),
                  native=sha_file(RECORD/"receipt.json"),source=data.provenance,anchor_policy=role,
                  observed_proxy=sha_file(BANK/"42/receipt.json"),fit_domain=role,leads_s=.04,span=10,
                  sources="same frozen point on train and held; query windows causal on its issued trajectory",
                  arms={k:list(v) for k,v in ARMS.items()})
    if not note.exists():
        write(note,identity)
    assert read_json(note)==identity
    results,utility,short,fits=[],[],[],{}
    for f,_ in enumerate(FOLDS):
        a,b,held,matches,_,cutoff,*_=data.fold(f)
        n=len(a.data["rows"])
        ids=matched_ids(matches,n)
        pair=((a,ids["measured"]),(b,[j-n for j in ids["numerical"]]))
        fitdata=pair if role=="mixed" else pair[:1]
        anchor,proxy=strategy(role,f,42,cutoff)
        variants=[make(p,k,archive,anchor,proxy) for p,k in fitdata]
        features={k:(stack(*(v[k] for v in variants)) if len(variants)==2 else variants[0][k])
                  for k in variants[0]}
        y=torch.cat([p.data["y"][k] for p,k in fitdata])
        seen={u for p,k in fitdata for u in tensor_keys(p.data["x"][k])}
        lookup={old:now for now,old in enumerate(ids[role])}
        order=[[lookup[v] for v in row] for row in ordered_draws(matches,n,480,42+f)[role]]
        validation=[]
        for p in held:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            u=make(p,slice(None),archive,anchor,proxy)
            validation.append((p,u))
            records(results,p,f,"query_anchor",0,42,u["causal"].anchor.cpu())
        for arm,(position,mode) in ARMS.items():
            node=out/f"{f}/{arm}"
            node.mkdir(exist_ok=True,parents=True)
            fit(node,features[position],y,order,[(p,x[position]) for p,x in validation],mode,42,sha_file(note),False)
            fits[f"{f}/{arm}"]=sha_file(node/"receipt.json")
            for step in STEPS:
                model=load(node,step)
                for p,variants in validation:
                    v=variants[position]
                    d=infer(model,v,mode).cpu()
                    final=v.anchor.cpu()+d
                    records(results,p,f,arm,step,42,final)
                    signed_rows(utility,p,arm,role,f,42,step,final,d)
                    if step==480:
                        m=p.data["rows"][["file","group","rate","boundary"]].to_dict("records")
                        short.extend(observed_validation(model,v,m,p.scope,f,42,arm))
            print("query past at a defined physical lag",role,f,arm,flush=True)
    output=with_columns(pd.DataFrame(results))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not output.duplicated(key+["lead"]).any() and output.groupby(key).lead.nunique().eq(20).all()
    output.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(short).to_csv(out/"observed_leaveout.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(note),fits=fits,updates=len(fits)*480,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role",choices=("mixed","measured"),default="mixed")
    args=parser.parse_args()
    configure()
    run(args.role)
