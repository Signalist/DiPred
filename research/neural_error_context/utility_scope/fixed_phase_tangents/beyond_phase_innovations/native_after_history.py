"""Test the orthogonal Native addition to an already learned history correction."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from calibration_data import held_archive, source
from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from phase_basis import fit, infer, limit, rms, weights
from run_phase import SEEDS, locked
from stage_refinement_fields import filestamp, trusted_bank

from innovation_assay import HERE, OUT as ASSAY, evaluate, exact_pairs, features, issue_points
from innovation_packets import measured, numeric_inputs, numeric_targets, observed_error, training
from fit_mixed_piv import base_meta
from piv_bridge import SPLITS, loaded_bridge
from phase_removed_geometry import coefficient_terms, field, normalize, omit

OUT=HERE/"after_history"
PEERS={
    "native_after_history":("native_orthogonal","aligned"),
    "native_after_h_clock":("native_orthogonal",None),
    "native_after_h_shifted_support":("native_orthogonal","shifted"),
    "displaced_after_history":("shifted_orthogonal","aligned"),
}


def complement(p,z,corrected,hval):
    """Orthogonal columns and residual budget on the actual history-centered point."""
    H=z["bands"]["history_innovation"].double()/z["bands"]["history_innovation"].shape[2]**.5
    candidates={"native_orthogonal":"native_innovation","shifted_orthogonal":"shifted_innovation"}
    fields={}
    c=[]
    for k,src in candidates.items():
        a,ok=normalize(omit(H,z["bands"][src].double()))
        test=(H.transpose(2,3)@a)/a.shape[2]**.5
        assert (test.abs()*ok[:,:,None,None]).max()<1e-6
        fields[k]=a.float()
        c.append(ok)
    rank=torch.stack(c).all(0)&z["rank"]
    fields={k:v*rank[:,:,None,None] for k,v in fields.items()}
    previous=rms(hval)
    radius=(z["budget"].square()-previous.square()).clamp_min(0).sqrt()*rank
    return dict(base=corrected,bands=fields,budget=radius,rank=rank,
                lead=p["lead"],scale=p["scale"],original_cap=z["budget"],consumed=hval)


def describe(q,past_error):
    slide=past_error.roll((past_error.shape[-2]//4,past_error.shape[-1]//2),dims=(-2,-1))
    result={}
    for k,way in q["bands"].items():
        t=past_error.expand(-1,-1,q["base"].shape[2],-1,-1)
        s=slide.expand_as(t)
        result[k]={"aligned":coefficient_terms(way,t)/q["scale"],"shifted":coefficient_terms(way,s)/q["scale"]}
    return result


def source_targets(p,m,y):
    """Out-of-group H increments preserve independence of the conditional labels."""
    D=p["bands"]["history_innovation"]
    truth=coefficient_terms(D,y-p["base"])/p["scale"]
    x=features(p,"history_innovation","aligned")
    w=weights(m,y.device)*p["scale"].flatten().square()
    w=w/w.mean()
    c=torch.empty_like(truth)
    for g,z in m.groupby("group"):
        idx=z.index.to_numpy()
        other=np.flatnonzero(m.group.ne(g).to_numpy())
        model=fit(x[other],truth[other],w[other],.3)
        c[idx]=infer(x[idx],model)
    d=field(D,limit(c*p["scale"],p["budget"]),p["base"])
    return p["base"]+d,d


def table(q,case,style):
    return q["lead"] if style is None else torch.cat((q["lead"],q["context"][case][style]),dim=-1)


def calibrate(q,y,rows):
    w=weights(rows,y.device)*q["scale"].flatten().square()
    w=w/w.mean()
    result={}
    for k,(a,b) in PEERS.items():
        z=coefficient_terms(q["bands"][a],y-q["base"])/q["scale"]
        result[k]={k:v.cpu() for k,v in fit(table(q,a,b),z,w,.3).items()}
    return result


def predict(q,models):
    b=q["base"]
    data={"frozen":b.cpu()}
    terms={}
    for k,(a,v) in PEERS.items():
        x=table(q,a,v)
        z=torch.stack([infer(x,{a:t.to(x.device) for a,t in m[k].items()}) for m in models]).mean(0)
        d=field(q["bands"][a],limit(z*q["scale"],q["budget"]),b)
        assert (rms(d+q["consumed"])<=q["original_cap"]+4e-8).all()
        data[k]=(b+d).cpu()
        terms[k]=d.cpu()
    return dict(point=data,actions=terms,bands={k:v.cpu() for k,v in q["bands"].items()},
                budget=q["budget"].cpu(),rank=q["rank"].cpu())


def state_from_observed(x,rate,helper):
    e=observed_error(x,rate,helper)
    torch.backends.cuda.matmul.allow_tf32=False
    return e


def source_x(source_bank,r):
    m=pd.DataFrame(source_bank["rows"]).reset_index().rename(columns={"index":"raw_index"})
    keys=["file","group","origin","rate"]
    merged=r.merge(m[keys+["raw_index"]],on=keys,validate="one_to_one")
    assert merged.file.tolist()==r.file.tolist() and merged.origin.tolist()==r.origin.tolist()
    return source_bank["raw"]["x"][merged.raw_index.to_numpy()].cuda()


def added_context(p,x,rate,helper,base,action):
    u=complement(p,p,base,action)
    u["context"]=describe(u,state_from_observed(x,rate,helper))
    return u


@torch.inference_mode()
def on_held():
    setup()
    torch.set_num_threads(4)
    helper=Support()
    seed_sources,_,_=source()
    archive=held_archive()
    meta,*_=loaded_bridge(0)
    for s in SEEDS:
        for j in range(4):
            d=OUT/str(s)/str(j)
            d.mkdir(exist_ok=True,parents=True)
            _,fac,scalar,_=locked(s,j)
            rows,y,p=training(s,j,seed_sources,fac,scalar,helper)
            x=source_x(seed_sources,rows)
            rate=torch.as_tensor(rows.rate.to_numpy(),device=x.device)
            bar,u=source_targets(p,rows,y)
            ctx=added_context(p,x,rate,helper,bar,u)
            models=calibrate(ctx,y,rows)
            torch.save(models,d/"fit.pt")
            scope,reg,target,q,_=measured(s,j,archive,helper)
            i=np.flatnonzero(meta.panel.eq(scope)&meta.group.isin(SPLITS[j]))
            x=archive[2]["x"][i].cuda()
            assert len(x)==len(reg) and base_meta(meta.iloc[i]).input_sha256.tolist()==reg.input_sha256.tolist()
            actual=ASSAY/str(s)/str(j)
            trusted(actual,"fit.pt")
            h=torch.load(actual/"fit.pt",map_location="cpu",weights_only=True)
            seen=issue_points(q,[h])
            q0=added_context(q,x,torch.as_tensor(reg.rate.to_numpy(),device=x.device),helper,
                            seen["point"]["history_support"].cuda(),seen["actions"]["history_support"].cuda())
            result=predict(q0,[models])
            r,z=evaluate(result,target.cpu(),reg[["file","group","origin","boundary","rate","input_sha256"]],s,scope)
            old=pd.read_csv(actual/"leads.csv.gz").query('arm=="history_support"')
            aa=r[r.arm.eq("frozen")].merge(old,on=["file","input_sha256","lead"],validate="one_to_one")
            assert len(aa)==len(old)
            np.testing.assert_allclose(aa.mse_x,aa.mse_y,rtol=7e-6,atol=4e-9)
            r.to_csv(d/"leads.csv.gz",index=False,compression=GZIP)
            z.to_csv(d/"oracle.csv.gz",index=False,compression=GZIP)
            save(d,scope=scope,seed=s,fold=j,windows=len(reg),source_windows=len(rows),source_oof_history=True,
                 reference=filestamp(actual/"receipt.json"),code=filestamp(__file__),
                 new_native_denoises=0,new_confirmation_opened=0)
            print(s,j,scope,"native after history scored",flush=True)


@torch.inference_mode()
def issue_old():
    from dataset_v5 import LOCAL

    setup()
    torch.set_num_threads(4)
    helper=Support()
    num,registry,_=numeric_inputs()
    old,old_receipt=trusted_bank("poitiers_inputs")
    s=old["raw"]["x"].cuda()
    rate_p=torch.full((len(s),),2,device=s.device)
    rate_n=torch.as_tensor(registry.rate.to_numpy(),device=s.device)
    for scope,x,rate in (("poitiers",s,rate_p),("numeric",num["x"].cuda(),rate_n)):
        loc=ASSAY/scope
        note=json.loads((loc/"receipt.json").read_text())
        p=LOCAL/"fixed_blend_residual"/note["bank"]
        assert not note["targets_opened"] and filestamp(p)==note["bank_sha"]
        payload=torch.load(p,map_location="cpu",weights_only=True)
        doc={}
        for tag,v in payload.items():
            center=v["point"]["history_support"].cuda()
            old_=v["actions"]["history_support"].cuda()
            b=dict(bands={a:x_.cuda() for a,x_ in v["bands"].items()},budget=v["budget"].cuda(),rank=v["rank"].cuda())
            scale=x.square().mean((1,2,3,4)).sqrt().clamp_min(1e-4)
            t=torch.arange(1,21,device=x.device,dtype=x.dtype)[None,:,None].expand(len(x),-1,-1)
            basic=dict(scale=scale[:,None,None],lead=torch.cat((t/20,(rate.float()/2)[:,None,None].expand_as(t)),dim=-1))
            q=complement(basic,b,center,old_)
            q["context"]=describe(q,state_from_observed(x,rate,helper))
            models=[]
            for j in (range(4) if scope=="numeric" else (3,)):
                stored=OUT/tag/str(j)
                trusted(stored,"fit.pt")
                models.append(torch.load(stored/"fit.pt",map_location="cpu",weights_only=True))
            doc[tag]=predict(q,models)
        path=LOCAL/"fixed_blend_residual"/f"innovation_after_history_{scope}.pt"
        tmp=path.with_suffix(".part")
        torch.save(doc,tmp)
        tmp.replace(path)
        d=OUT/scope
        d.mkdir(exist_ok=True)
        save(d,bank=path.name,bank_sha=filestamp(path),targets_opened=False,based_on=filestamp(loc/"receipt.json"),
             old_input=filestamp(ASSAY/"poitiers"/"receipt.json") if scope=="poitiers" else None,
             new_native_denoises=0,new_confirmation_opened=0)
        print(scope,"Native additions locked",flush=True)


def score_test():
    from dataset_v5 import LOCAL
    from poitiers_refinement import old_data

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    for scope in ("poitiers","numeric"):
        loc=OUT/scope
        q=json.loads((loc/"receipt.json").read_text())
        root=LOCAL/"fixed_blend_residual"/q["bank"]
        assert not q["targets_opened"] and filestamp(root)==q["bank_sha"]
        saved=torch.load(root,map_location="cpu",weights_only=True)
        if scope=="numeric":
            raw,m,_=numeric_inputs()
            targets,stamp=numeric_targets()
            y=targets["y"]
            assert pd.DataFrame(targets["rows"])[["file","boundary","rate","origin"]].equals(m[["file","boundary","rate","origin"]])
            exact_pairs(m,raw["x"],y,26)
            mask=None
            m=m[["file","group","origin","rate","boundary"]]
        else:
            prior,stamp,targets=old_data(True)
            y,mask=targets["y"],targets["mask"]
            m=pd.DataFrame(prior["rows"])[["file","group","origin"]].assign(rate=2,boundary=-1)
        rows,upper=[],[]
        for s,v in saved.items():
            a,b=evaluate(v,y,m,int(s),scope,mask)
            rows.append(a)
            upper.append(b)
        result=pd.concat(rows,ignore_index=True)
        former=pd.read_csv(ASSAY/scope/"score"/"leads.csv.gz").query('arm=="history_support"')
        same=result.query('arm=="frozen"').merge(former,on=["file","origin","rate","seed","lead"],validate="one_to_one")
        assert len(same)==len(former)
        np.testing.assert_allclose(same.mse_x,same.mse_y,rtol=6e-6,atol=3e-9)
        path=loc/"score"
        path.mkdir(exist_ok=True)
        result.to_csv(path/"leads.csv.gz",index=False,compression=GZIP)
        pd.concat(upper,ignore_index=True).to_csv(path/"oracle.csv.gz",index=False,compression=GZIP)
        save(path,issued=filestamp(loc/"receipt.json"),target=stamp,new_native_denoises=0,new_confirmation_opened=0)
        print(scope,"bound and actual residual fit assessed",flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("phase",choices=("measured","old_issue","old_score"))
    {"measured":on_held,"old_issue":issue_old,"old_score":score_test}[a.parse_args().phase]()
