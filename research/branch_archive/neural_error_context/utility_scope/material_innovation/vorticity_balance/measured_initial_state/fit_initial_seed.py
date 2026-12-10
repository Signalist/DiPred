"""Fit matched physical first-frame initializers without moving the frozen direct reference."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire import CACHE
from acquire_poitiers import sha_file,write
from fit_measured_scope import STEPS,with_columns
from fit_middle_coverage import match_orders
from fit_signed_state import inputs,readouts
from initial_inputs import KEYS,ROOT,SEED,fields,fold,observed,sources
from initial_seed import MODES,SeedReadout,features
from issue_nested_motion import OUT as NESTED
from local_context_operator import SCALE
from physical_scores import fit_scores
from probe_first_frame import OUT as PROBE,utility
from replicate_middle_direct import draws as change_draws
from run_innovations import read_json
from score_components import checked
from score_external import GZIP

OUT=ROOT/"learned_seed"


def train(out,cues,d,y,order,mode,seed,binding):
    out.mkdir(parents=True,exist_ok=True)
    receipt=out/"receipt.json"
    if receipt.exists():
        prior=read_json(receipt)
        assert prior["definition"]==binding and read_json(out/"order.json")==order
        assert all(sha_file(out/k)==v for k,v in prior["products"].items())
        return
    torch.manual_seed(seed)
    net=SeedReadout().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.001)
    log=[]
    for j,ix in enumerate(order,1):
        delta,state=net(*(x[ix] for x in cues),mode)
        truth=y[ix]
        values=d[ix]+delta
        if j==1:
            assert torch.equal(values,d[ix])
        loss=((values-truth)/SCALE).square()
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),.8)
        direct=net.first[0].weight.grad.norm()
        support=net.values.weight.grad.norm()
        if j==2:
            assert direct>0 and (support>0)==(mode!="seed_blank")
        opt.step()
        run=torch.stack((loss.mean(),delta.square().mean(),state.var(),norm,direct,support)).detach().cpu().tolist()
        log.append((j,*run))
        if j in STEPS:
            torch.save(net.state_dict(),out/f"step{j}.pt")
    assert np.isfinite(log).all()
    cols=("step","mse_first","increment_energy","support_var","grad","spatial_grad","support_grad")
    pd.DataFrame(log,columns=cols).to_csv(out/"train.csv",index=False)
    write(out/"order.json",order)
    write(receipt,dict(definition=binding,parameters=sum(x.numel() for x in net.parameters()),updates=len(log),
          products={p.name:sha_file(p) for p in out.iterdir() if p!=receipt}))


def restore(directory,step):
    f=directory/f"step{step}.pt"
    assert sha_file(f)==read_json(directory/"receipt.json")["products"][f.name]
    model=SeedReadout().cuda().eval()
    model.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return model


@torch.inference_mode()
def prediction(net,parts,mode):
    return torch.cat([net(*items,mode)[0].cpu() for items in zip(*(v.split(8) for v in parts))])


def run(seeds):
    p,groups,middle,data=sources()
    archive=fields((*p.values(),middle))
    anchor=read_json(NESTED/"receipt.json")
    path=CACHE/anchor["cache"]
    assert sha_file(path)==anchor["cache_sha256"] and not anchor["future_targets_in_cache"]
    d=torch.load(path,map_location="cpu",weights_only=True)
    for seed in seeds:
        dest=OUT/str(seed)
        dest.mkdir(parents=True,exist_ok=True)
        cfg=dest/"definition.json"
        spec=dict(code=sha_file(__file__),model=sha_file(ROOT/"initial_seed.py"),inputs=sha_file(ROOT/"initial_inputs.py"),
                  exploratory_probe=sha_file(PROBE/"receipt.json"),protocol=sha_file(ROOT/"LEARNED_SEED_PROTOCOL.md"),
                  data=data,nested=sha_file(NESTED/"receipt.json"),seed=seed,steps=list(STEPS),modes=list(MODES))
        if not cfg.exists():
            write(cfg,spec)
        assert read_json(cfg)==spec
        raw,diag,fits=[],[],{}
        for f,h in enumerate(groups):
            a,b,source,test,legal,ids,scope=fold(p,h,middle,f)
            past=d["folds"][f]
            assert past["train_rows"]==source["rows"][KEYS].to_dict("records")
            assert past["outer_rows"]==legal["rows"][KEYS].to_dict("records")
            v,w=past["train"],past["outer"]
            src=features(source,observed(source,archive),v.cuda(),48200+f)
            held=features(legal,observed(legal,archive),w.cuda(),27890+f)
            order=match_orders(a,b,f)["mixed"] if seed==SEED else change_draws(a,b,f,seed)
            y=inputs(test,ids)
            for mode in MODES:
                label=f"{f}/{mode}"
                loc=dest/label
                train(loc,src,v[:,:,0].cuda(),source["y"][:,:,0],order,mode,seed,sha_file(cfg))
                fits[label]=sha_file(loc/"receipt.json")
                for step in STEPS:
                    net=restore(loc,step)
                    delta=prediction(net,held,mode)
                    field=w.clone()
                    field[:,:,0]+=delta
                    raw.extend(dict(x,scope=scope) for x in readouts(y,field,mode,step,seed,"measured",f))
                    diag.extend(utility(legal["y"][:,:,0].cpu()-w[:,:,0],delta,y.rows,mode,f,scope,f"outer_{step}"))
                print(seed,f,mode,"seed training verified",flush=True)
        frame=with_columns(pd.DataFrame(raw))
        references=checked(PROBE,"physical_leads.csv.gz")
        references=references[references.arm.isin(("fixed_motion","source_axes","source_boundary","source_axes_no_explicit_native","ridge_motion"))].assign(checkpoint=0)
        paired=[(a,b) for a in MODES for b in ("fixed_motion","source_axes","source_boundary","ridge_motion")]
        paired.extend(("seed_signed",c) for c in MODES[1:])
        pairs=fit_scores(pd.concat((frame,references),ignore_index=True),paired,STEPS)
        datafiles={"physical_leads.csv.gz":frame,"paired.csv":pairs,"utility.csv":pd.DataFrame(diag)}
        for k,x in datafiles.items():
            x.to_csv(dest/k,index=False,compression=GZIP if k.endswith(".gz") else None)
        write(dest/"receipt.json",dict(definition=sha_file(cfg),fits=fits,updates=len(fits)*STEPS[-1],
              new_native_denoises=0,new_confirmation_opened=0,products={k:sha_file(dest/k) for k in datafiles}))
        print(pairs.query("view=='full'&rate==0&metric=='first'&checkpoint==480&arm=='seed_signed'")[
              ["scope","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,choices=(42,7,109),nargs="+",default=[42])
    run(p.parse_args().seeds)
